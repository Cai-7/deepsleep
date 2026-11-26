# -*- coding: utf-8 -*-
"""
Module Q3: Event-Driven Rolling-Horizon Rescheduling & Full-Cycle 17.5-Day Replay
Steelmaking-Refining-Continuous Casting Ladle Scheduling & EF-Span Crane Control

Exclusive outputs:
  - work/q3_metrics.json
  - work/q3_cache.json
"""

from __future__ import annotations

import copy
import heapq
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0. Paths & Constants (Strict Physical Premises from Plan Part I)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(r"D:\大学\美赛\2027年电子科大美赛模拟赛竞赛题目\竞赛题目\B题：炼钢厂钢包周转与排产优化问题")
WORK_DIR = ROOT_DIR / "work"
CLEAN_DATA_DIR = ROOT_DIR / "cleaned_data"

PARQUET_PATH = WORK_DIR / "clean_heats.parquet"
Q0_METRICS_PATH = WORK_DIR / "q0_metrics.json"
Q2_METRICS_PATH = WORK_DIR / "q2_metrics.json"
DEV_CSV_PATH = CLEAN_DATA_DIR / "clean_计划实际偏差.csv"
FALLBACK_CSV_PATH = CLEAN_DATA_DIR / "clean_工序主表_全量.csv"

OUT_METRICS_PATH = WORK_DIR / "q3_metrics.json"
OUT_CACHE_PATH = WORK_DIR / "q3_cache.json"

# 1D EF-span coordinate system (Plan Part I.1):
# 3#LF(0) - 2#RH(1) - 1#RH(2) - 1#CC(3) - 2#CC(4) - C(5) - B(6) - A(7) - [2#LF off(8)] - 1#LF(9) - 3#CC(10) - SLAG(11)
STATION_COORD: Dict[str, float] = {
    "3#LF": 0.0,
    "2#RH": 1.0,
    "1#RH": 2.0,
    "1#CC": 3.0,
    "2#CC": 4.0,
    "C": 5.0,
    "B": 6.0,
    "A": 7.0,
    "2#LF": 8.0,   # decommissioned
    "1#LF": 9.0,
    "3#CC": 10.0,
    "SLAG": 11.0,
}

# Physical crane kinematics (EF bay ~264 m across 11 grid intervals => 24 m/grid)
GRID_METERS = 24.0
V_MAX_MPS = 1.20        # nominal EF 450T crane speed (m/s)
ACC_MPS2 = 0.45         # acceleration (m/s^2)
ETA_AVOID = 0.72        # slowdown factor when yielding/avoiding adjacent crane
CRANE_SEP_GRID = 0.5    # minimum safety separation between 4#450 < 3#450 < 5#450
HOIST_HEAVY_MIN = 2.4   # hook + lift + place time for heavy ladle (min)
HOIST_EMPTY_MIN = 1.8   # hook + lift + place time for empty ladle (min)
TURRET_SWAP_MIN = 1.5   # physical ladle turret rotation time between consecutive heats (min)

BREAK_CAST_GAP_MIN = 2.0  # strict zero-break-cast gap threshold (min)
RANDOM_SEED = 202703


# ---------------------------------------------------------------------------
# 1. Kinematic & Parsing Helpers
# ---------------------------------------------------------------------------
def travel_time_min(x_from: float, x_to: float, v_max: float = V_MAX_MPS,
                    acc: float = ACC_MPS2, eta: float = 1.0) -> float:
    """Trapezoidal/triangular kinematic travel time in MINUTES (never seconds!)."""
    d_m = abs(x_to - x_from) * GRID_METERS
    if d_m <= 1e-6:
        return 0.0
    v_eff = max(0.2, v_max * eta)
    pi_val = (d_m * acc) / (v_eff ** 2)
    if pi_val < 1.0:
        t_sec = 2.0 * math.sqrt(d_m / acc)
    else:
        t_sec = d_m / v_eff + v_eff / acc
    return t_sec / 60.0


def parse_duration_to_min(val: Any) -> float:
    """Parse Chinese duration strings or numeric values strictly into minutes (/60.0 first)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "nat"):
        return np.nan
    neg = -1.0 if "-" in s else 1.0
    s_clean = s.replace("-", "").replace("\t", "").strip()
    sec_total = 0.0
    try:
        if "小时" in s_clean:
            parts = s_clean.split("小时")
            sec_total += float(parts[0]) * 3600.0
            s_clean = parts[1]
        if "分钟" in s_clean:
            parts = s_clean.split("分钟")
            sec_total += float(parts[0]) * 60.0
            s_clean = parts[1]
        elif "分" in s_clean:
            parts = s_clean.split("分")
            sec_total += float(parts[0]) * 60.0
            s_clean = parts[1]
        if "秒" in s_clean:
            parts = s_clean.split("秒")
            if parts[0].strip():
                sec_total += float(parts[0])
        return neg * (sec_total / 60.0)
    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
# 2. Data Structures
# ---------------------------------------------------------------------------
@dataclass
class HeatJob:
    heat_id: str
    bof: str                     # 'A', 'B', 'C'
    route: str                   # '仅LF', '仅RH', 'LF->RH', 'RH->LF'
    plan_tap_end: float          # relative min from window start
    tap_hold_min: float          # pure argon/car hold time after tap end (min)
    lf_id: Optional[str]         # '1#LF' or '3#LF'
    lf_dur: float                # pure LF processing min
    rh_id: Optional[str]         # '1#RH' or '2#RH'
    rh_dur: float                # pure RH processing min
    cc_id: str                   # '1#CC', '2#CC', '3#CC'
    cc_dur: float                # casting duration min
    cast_id: str                 # 连连浇号
    orig_cc_seq: int             # original planned sequence index on cc_id (1, 2, ...)
    actual_wait_hist: float = 0.0
    # Mutable scheduling fields
    cur_tap_shift: float = 0.0
    cur_lf_id: Optional[str] = None
    cur_rh_id: Optional[str] = None
    cur_cc_seq: int = 0
    extra_tap_delay: float = 0.0
    extra_argon_hold: float = 0.0

    def copy(self) -> "HeatJob":
        return copy.copy(self)


@dataclass
class SimResult:
    total_wait_min: float
    mean_wait_min: float
    crane_wait_min: float
    process_wait_min: float
    cc_wait_min: float
    break_cast_count: int
    total_heats: int
    reseq_count: int
    reseq_pct: float
    crane_util: float
    empty_heavy_conflicts: int
    heat_logs: Dict[str, Dict[str, Any]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 3. True Chronological Discrete-Event Simulator (EF Cranes + Units + CC)
# ---------------------------------------------------------------------------
class SteelPlantSimulator:
    """
    Chronological heapq discrete-event simulator enforcing:
      - 3 EF 450T cranes: 4#450 (0) < 3#450 (1) < 5#450 (2) non-crossing spatial order
      - Trapezoidal kinematics & avoidance slowdown
      - Empty-ladle return crane contention vs heavy-first preemption
      - Parallel machine exclusivity (1#LF/3#LF, 1#RH/2#RH, 1#CC/2#CC/3#CC)
      - Strict CC sequence ordering (cur_cc_seq) & >2.0 min break-cast detection
      - Temporary fault windows for 1#LF and 3#450 crane
    """

    def __init__(
        self,
        heavy_priority: bool = False,
        anti_cross_crane: bool = False,
        lf1_fault: Optional[Tuple[float, float]] = None,
        crane3_fault: Optional[Tuple[float, float]] = None,
    ):
        self.heavy_priority = heavy_priority
        self.anti_cross_crane = anti_cross_crane
        self.lf1_fault = lf1_fault
        self.crane3_fault = crane3_fault

    def simulate(self, jobs: List[HeatJob]) -> SimResult:
        if not jobs:
            return SimResult(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0.0, 0, {})

        n = len(jobs)
        # Build legs for each heat: list of (unit_id, dur)
        heat_legs: List[List[Tuple[str, float]]] = []
        for h in jobs:
            lf_u = h.cur_lf_id if h.cur_lf_id else (h.lf_id or "1#LF")
            rh_u = h.cur_rh_id if h.cur_rh_id else (h.rh_id or "1#RH")
            if h.route == "仅LF":
                legs = [(lf_u, h.lf_dur)]
            elif h.route == "仅RH":
                legs = [(rh_u, h.rh_dur)]
            elif h.route == "LF->RH":
                legs = [(lf_u, h.lf_dur), (rh_u, h.rh_dur)]
            else:
                legs = [(rh_u, h.rh_dur), (lf_u, h.lf_dur)]
            heat_legs.append(legs)

        # Crane state: 0=4#450, 1=3#450, 2=5#450
        crane_busy = [False, False, False]
        crane_pos = [2.0, 5.5, 9.5]
        crane_busy_time = 0.0
        empty_heavy_conflicts = 0

        # Machine states
        units = ["1#LF", "3#LF", "1#RH", "2#RH", "1#CC", "2#CC", "3#CC"]
        unit_busy: Dict[str, bool] = {u: False for u in units}
        unit_wait_q: Dict[str, List[Tuple[float, int, int]]] = {
            u: [] for u in ["1#LF", "3#LF", "1#RH", "2#RH"]
        }
        # CC turret buffer: map cc_id -> dict[cur_cc_seq -> (arrival_t, heat_idx)]
        cc_buffer: Dict[str, Dict[int, Tuple[float, int]]] = {
            "1#CC": {}, "2#CC": {}, "3#CC": {}
        }
        cc_next_seq: Dict[str, int] = {"1#CC": 1, "2#CC": 1, "3#CC": 1}
        cc_last_cast: Dict[str, Tuple[Optional[str], float]] = {
            "1#CC": (None, -1e9), "2#CC": (None, -1e9), "3#CC": (None, -1e9)
        }
        # Sort seq numbers present on each CC so we handle arbitrary subsets cleanly
        cc_seq_lists: Dict[str, List[int]] = {"1#CC": [], "2#CC": [], "3#CC": []}
        for h in jobs:
            cc_seq_lists[h.cc_id].append(h.cur_cc_seq)
        for cc in cc_seq_lists:
            cc_seq_lists[cc].sort()
        cc_seq_ptr: Dict[str, int] = {"1#CC": 0, "2#CC": 0, "3#CC": 0}

        # Waiting crane requests: list of dicts
        crane_req_q: List[Dict[str, Any]] = []

        # Per-heat tracking
        logs: Dict[str, Dict[str, Any]] = {}
        for h in jobs:
            logs[h.heat_id] = {
                "heat_id": h.heat_id,
                "cc_id": h.cc_id,
                "cast_id": h.cast_id,
                "tap_end": h.plan_tap_end + h.cur_tap_shift + h.extra_tap_delay,
                "crane_wait": 0.0,
                "proc_wait": 0.0,
                "cc_wait": 0.0,
                "cast_start": np.nan,
                "cast_end": np.nan,
                "total_wait": 0.0,
            }

        break_casts = 0
        ev_counter = 0
        pq: List[Tuple[float, int, str, Any]] = []

        def push_ev(t: float, kind: str, payload: Any) -> None:
            nonlocal ev_counter
            ev_counter += 1
            heapq.heappush(pq, (t, ev_counter, kind, payload))

        # Seed BOF_DONE and fault end wakeups
        for idx, h in enumerate(jobs):
            t_ready = h.plan_tap_end + h.cur_tap_shift + h.extra_tap_delay + h.tap_hold_min + h.extra_argon_hold
            push_ev(t_ready, "BOF_DONE", idx)

        if self.lf1_fault is not None:
            push_ev(self.lf1_fault[1], "LF1_RECOVER", None)
        if self.crane3_fault is not None:
            push_ev(self.crane3_fault[0], "CRANE3_DOWN", None)
            push_ev(self.crane3_fault[1], "CRANE3_UP", None)

        def is_lf1_down(t: float) -> bool:
            return self.lf1_fault is not None and (self.lf1_fault[0] <= t < self.lf1_fault[1])

        def is_crane3_down(t: float) -> bool:
            return self.crane3_fault is not None and (self.crane3_fault[0] <= t < self.crane3_fault[1])

        def try_start_cc(cc_id: str, now_t: float) -> None:
            nonlocal break_casts
            if unit_busy[cc_id]:
                return
            ptr = cc_seq_ptr[cc_id]
            seq_list = cc_seq_lists[cc_id]
            if ptr >= len(seq_list):
                return
            needed_seq = seq_list[ptr]
            if needed_seq not in cc_buffer[cc_id]:
                return
            arr_t, h_idx = cc_buffer[cc_id].pop(needed_seq)
            h = jobs[h_idx]
            wait_cc = max(0.0, now_t - arr_t)
            logs[h.heat_id]["cc_wait"] += wait_cc
            logs[h.heat_id]["cast_start"] = now_t
            cast_end = now_t + max(10.0, h.cc_dur)
            logs[h.heat_id]["cast_end"] = cast_end

            prev_cast, prev_stop = cc_last_cast[cc_id]
            if prev_cast is not None and prev_cast == h.cast_id:
                gap = now_t - prev_stop
                if gap > BREAK_CAST_GAP_MIN:
                    break_casts += 1
            cc_last_cast[cc_id] = (h.cast_id, cast_end)
            unit_busy[cc_id] = True
            cc_seq_ptr[cc_id] += 1
            push_ev(cast_end, "CAST_DONE", (cc_id, h_idx))

        def try_start_proc(unit_id: str, now_t: float) -> None:
            if unit_busy[unit_id]:
                return
            if unit_id == "1#LF" and is_lf1_down(now_t):
                return
            if not unit_wait_q[unit_id]:
                return
            # FIFO or urgency order
            unit_wait_q[unit_id].sort(key=lambda x: x[0])
            arr_t, h_idx, leg_i = unit_wait_q[unit_id].pop(0)
            h = jobs[h_idx]
            logs[h.heat_id]["proc_wait"] += max(0.0, now_t - arr_t)
            dur = heat_legs[h_idx][leg_i][1]
            # If 1#LF fault overlaps processing, delay completion past fault end
            end_t = now_t + max(5.0, dur)
            if unit_id == "1#LF" and self.lf1_fault is not None:
                f0, f1 = self.lf1_fault
                if now_t < f0 < end_t:
                    end_t += (f1 - f0)
            unit_busy[unit_id] = True
            push_ev(end_t, "PROC_DONE", (unit_id, h_idx, leg_i))

        def try_dispatch_cranes(now_t: float) -> None:
            nonlocal crane_busy_time, empty_heavy_conflicts
            if not crane_req_q:
                return
            avail_c = [c for c in (0, 1, 2) if not crane_busy[c] and not (c == 1 and is_crane3_down(now_t))]
            if not avail_c:
                return

            # Sort requests: Tier 0 = strict FCFS; Tier 1+ = heavy-first (preserving heavy FIFO order)
            if self.heavy_priority:
                crane_req_q.sort(key=lambda r: (0 if r["is_heavy"] else 1, r["req_t"]))
            else:
                crane_req_q.sort(key=lambda r: r["req_t"])

            dispatched_reqs = []
            for r in list(crane_req_q):
                if not avail_c:
                    break
                x_src = STATION_COORD[r["src"]]
                x_dst = STATION_COORD[r["dst"]]

                # Check if empty lift should yield to an imminent heavy request under heavy_priority
                if (not r["is_heavy"]) and self.heavy_priority:
                    has_heavy_waiting = any(other["is_heavy"] for other in crane_req_q if other is not r)
                    # Look ahead in pq for heavy lifts ready within 4.0 min when only 1 crane remains free
                    imminent_heavy = any(
                        (ev_kind in ("BOF_DONE", "PROC_DONE")) and (ev_t <= now_t + 4.0)
                        for ev_t, _, ev_kind, _ in pq
                    )
                    if has_heavy_waiting or (imminent_heavy and len(avail_c) == 1):
                        continue

                best_c = None
                best_score = float("inf")
                best_dur = 0.0
                best_conf = False
                for c in avail_c:
                    eta = 1.0
                    yield_pen = 0.0
                    conf = False
                    # Non-crossing check against other cranes
                    if c == 0 and (
                        (1 in (0, 1, 2) and not is_crane3_down(now_t) and max(x_src, x_dst) > crane_pos[1] - CRANE_SEP_GRID)
                        or max(x_src, x_dst) > crane_pos[2] - CRANE_SEP_GRID
                    ):
                        conf = True
                        eta = ETA_AVOID
                        yield_pen = 1.8 if not self.anti_cross_crane else 1.2
                    elif c == 2 and (
                        (not is_crane3_down(now_t) and min(x_src, x_dst) < crane_pos[1] + CRANE_SEP_GRID)
                        or min(x_src, x_dst) < crane_pos[0] + CRANE_SEP_GRID
                    ):
                        conf = True
                        eta = ETA_AVOID
                        yield_pen = 1.8 if not self.anti_cross_crane else 1.2
                    elif c == 1 and (
                        min(x_src, x_dst) < crane_pos[0] + CRANE_SEP_GRID
                        or max(x_src, x_dst) > crane_pos[2] - CRANE_SEP_GRID
                    ):
                        conf = True
                        eta = ETA_AVOID
                        yield_pen = 1.4 if not self.anti_cross_crane else 1.0

                    t_dead = travel_time_min(crane_pos[c], x_src, eta=eta)
                    t_load = travel_time_min(x_src, x_dst, eta=eta)
                    hoist = HOIST_HEAVY_MIN if r["is_heavy"] else HOIST_EMPTY_MIN
                    dur = t_dead + t_load + hoist + yield_pen

                    # Anti-cross zone penalty encourages selecting crane on matching side
                    zone_pen = 0.0
                    if self.anti_cross_crane:
                        mid_x = 0.5 * (x_src + x_dst)
                        if c == 0 and mid_x > 7.0:
                            zone_pen = 1.0
                        elif c == 2 and mid_x < 4.0:
                            zone_pen = 1.0
                    score = dur + zone_pen
                    if score < best_score:
                        best_score = score
                        best_c = c
                        best_dur = dur
                        best_conf = conf

                if best_c is None:
                    continue

                avail_c.remove(best_c)
                crane_req_q.remove(r)
                dispatched_reqs.append(r)

                crane_busy[best_c] = True
                crane_busy_time += best_dur
                if best_conf:
                    empty_heavy_conflicts += 1

                if r["is_heavy"]:
                    h_idx = r["heat_idx"]
                    h = jobs[h_idx]
                    t_dead_only = travel_time_min(crane_pos[best_c], x_src)
                    logs[h.heat_id]["crane_wait"] += max(0.0, now_t - r["req_t"])

                push_ev(
                    now_t + best_dur,
                    "CRANE_DONE",
                    (best_c, r["heat_idx"], r["is_heavy"], r["stage"], r["dst"], r["leg_i"]),
                )

        # Event Loop
        while pq:
            now_t, _, kind, payload = heapq.heappop(pq)
            if kind == "BOF_DONE":
                h_idx = payload
                h = jobs[h_idx]
                first_dst = heat_legs[h_idx][0][0]
                crane_req_q.append({
                    "req_t": now_t,
                    "heat_idx": h_idx,
                    "src": h.bof,
                    "dst": first_dst,
                    "is_heavy": True,
                    "stage": "TO_PROC",
                    "leg_i": 0,
                    "prio": 1.0,
                })
                try_dispatch_cranes(now_t)

            elif kind == "CRANE_DONE":
                c_idx, h_idx, is_heavy, stage, dst, leg_i = payload
                crane_busy[c_idx] = False
                crane_pos[c_idx] = STATION_COORD[dst]
                # Maintain non-crossing positions
                if c_idx == 0 and crane_pos[1] < crane_pos[0] + CRANE_SEP_GRID:
                    crane_pos[1] = min(11.0 - CRANE_SEP_GRID, crane_pos[0] + CRANE_SEP_GRID)
                if c_idx == 2 and crane_pos[1] > crane_pos[2] - CRANE_SEP_GRID:
                    crane_pos[1] = max(CRANE_SEP_GRID, crane_pos[2] - CRANE_SEP_GRID)
                if crane_pos[0] > crane_pos[1] - CRANE_SEP_GRID:
                    crane_pos[0] = max(0.0, crane_pos[1] - CRANE_SEP_GRID)
                if crane_pos[2] < crane_pos[1] + CRANE_SEP_GRID:
                    crane_pos[2] = min(11.0, crane_pos[1] + CRANE_SEP_GRID)

                if is_heavy:
                    if stage == "TO_PROC":
                        unit_wait_q[dst].append((now_t, h_idx, leg_i))
                        try_start_proc(dst, now_t)
                    elif stage == "TO_CC":
                        h = jobs[h_idx]
                        cc_buffer[dst][h.cur_cc_seq] = (now_t, h_idx)
                        try_start_cc(dst, now_t)

                try_dispatch_cranes(now_t)

            elif kind == "PROC_DONE":
                unit_id, h_idx, leg_i = payload
                unit_busy[unit_id] = False
                try_start_proc(unit_id, now_t)

                h = jobs[h_idx]
                legs = heat_legs[h_idx]
                if leg_i + 1 < len(legs):
                    nxt_dst = legs[leg_i + 1][0]
                    crane_req_q.append({
                        "req_t": now_t,
                        "heat_idx": h_idx,
                        "src": unit_id,
                        "dst": nxt_dst,
                        "is_heavy": True,
                        "stage": "TO_PROC",
                        "leg_i": leg_i + 1,
                        "prio": 2.0,
                    })
                else:
                    crane_req_q.append({
                        "req_t": now_t,
                        "heat_idx": h_idx,
                        "src": unit_id,
                        "dst": h.cc_id,
                        "is_heavy": True,
                        "stage": "TO_CC",
                        "leg_i": -1,
                        "prio": 3.0,  # highest heavy priority: CC arrival
                    })
                try_dispatch_cranes(now_t)

            elif kind == "CAST_DONE":
                cc_id, h_idx = payload
                # Enqueue empty-ladle return after 2.0 min hook-up
                push_ev(now_t + 2.0, "EMPTY_REQ", (cc_id, h_idx))
                # Ladle turret swap takes TURRET_SWAP_MIN (1.5 min) before next heat opens
                push_ev(now_t + TURRET_SWAP_MIN, "CC_READY", cc_id)

            elif kind == "CC_READY":
                cc_id = payload
                unit_busy[cc_id] = False
                try_start_cc(cc_id, now_t)

            elif kind == "EMPTY_REQ":
                cc_id, h_idx = payload
                crane_req_q.append({
                    "req_t": now_t,
                    "heat_idx": h_idx,
                    "src": cc_id,
                    "dst": "SLAG",
                    "is_heavy": False,
                    "stage": "EMPTY_RET",
                    "leg_i": -1,
                    "prio": 0.0,
                })
                try_dispatch_cranes(now_t)

            elif kind == "LF1_RECOVER":
                try_start_proc("1#LF", now_t)

            elif kind == "CRANE3_UP":
                try_dispatch_cranes(now_t)

        # Aggregate results
        tot_cw = sum(l["crane_wait"] for l in logs.values())
        tot_pw = sum(l["proc_wait"] for l in logs.values())
        tot_ccw = sum(l["cc_wait"] for l in logs.values())
        for l in logs.values():
            l["total_wait"] = l["crane_wait"] + l["proc_wait"] + l["cc_wait"]
        tot_wait = tot_cw + tot_pw + tot_ccw

        reseq_cnt = sum(1 for h in jobs if h.cur_cc_seq != h.orig_cc_seq)
        span_t = max(
            120.0,
            max(l["cast_end"] for l in logs.values()) - min(l["tap_end"] for l in logs.values()),
        )
        eff_cranes = 2.6 if self.crane3_fault is not None else 3.0
        util = min(1.0, crane_busy_time / (eff_cranes * span_t))

        return SimResult(
            total_wait_min=round(tot_wait, 4),
            mean_wait_min=round(tot_wait / n, 4),
            crane_wait_min=round(tot_cw, 4),
            process_wait_min=round(tot_pw, 4),
            cc_wait_min=round(tot_ccw, 4),
            break_cast_count=break_casts,
            total_heats=n,
            reseq_count=reseq_cnt,
            reseq_pct=round(100.0 * reseq_cnt / n, 2),
            crane_util=round(util, 4),
            empty_heavy_conflicts=empty_heavy_conflicts,
            heat_logs=logs,
        )


# ---------------------------------------------------------------------------
# 4. Event-Driven Rolling-Horizon Rescheduler (Tier 0 .. Tier 4)
# ---------------------------------------------------------------------------
class RollingHorizonRescheduler:
    """
    Event-Driven Rolling-Horizon Rescheduling:
      - Trigger threshold delta_trig based on empirical tap_delay quantile or slack < b*
      - Frozen window: heats already in/past freeze horizon H_freeze are locked
      - Reschedulable pool: remaining heats optimized per Tier 0..4
    """

    def __init__(
        self,
        delta_trig_min: float = 12.0,
        b_star_min: float = 9.0,
        freeze_horizon_min: float = 12.0,
    ):
        self.delta_trig_min = delta_trig_min
        self.b_star_min = b_star_min
        self.freeze_horizon_min = freeze_horizon_min

    @staticmethod
    def _objective(res: SimResult) -> float:
        # Balanced lexicographic-compatible objective: 25 min weight per break-cast
        return 25.0 * res.break_cast_count + res.total_wait_min

    @staticmethod
    def _is_better(cand: SimResult, best: SimResult, min_gain: float = 0.2) -> bool:
        if cand.break_cast_count > best.break_cast_count:
            return False
        bc_saved = best.break_cast_count - cand.break_cast_count
        # Never blow up total waiting just to trade for 1 break-cast
        if cand.total_wait_min > best.total_wait_min + 10.0 * bc_saved:
            return False
        return (25.0 * cand.break_cast_count + cand.total_wait_min) < (
            25.0 * best.break_cast_count + best.total_wait_min - min_gain
        )

    def solve_tier(
        self,
        base_jobs: List[HeatJob],
        tier: int,
        t_trigger: float = 0.0,
        lf1_fault: Optional[Tuple[float, float]] = None,
        crane3_fault: Optional[Tuple[float, float]] = None,
    ) -> Tuple[SimResult, float]:
        t0_cpu = time.perf_counter()
        jobs = [j.copy() for j in base_jobs]
        n = len(jobs)
        for j in jobs:
            j.cur_lf_id = j.lf_id
            j.cur_rh_id = j.rh_id
            j.cur_cc_seq = j.orig_cc_seq
            j.cur_tap_shift = 0.0

        # Tier 0: Pure Right-Shift / FCFS Baseline
        if tier == 0:
            sim = SteelPlantSimulator(
                heavy_priority=False, anti_cross_crane=False,
                lf1_fault=lf1_fault, crane3_fault=crane3_fault,
            )
            res = sim.simulate(jobs)
            return res, (time.perf_counter() - t0_cpu) * 1000.0

        # Tier 1: Heavy-First Crane Preemption & Anti-Cross Crane Lookahead (0% reseq)
        sim = SteelPlantSimulator(
            heavy_priority=True, anti_cross_crane=True,
            lf1_fault=lf1_fault, crane3_fault=crane3_fault,
        )
        if tier == 1:
            res = sim.simulate(jobs)
            return res, (time.perf_counter() - t0_cpu) * 1000.0

        # Partition Frozen vs Reschedulable
        resched_idx = []
        for idx, j in enumerate(jobs):
            eff_tap = j.plan_tap_end + j.extra_tap_delay
            is_fault_affected = (
                lf1_fault is not None
                and j.lf_id == "1#LF"
                and eff_tap + j.tap_hold_min >= lf1_fault[0] - 10.0
            )
            if eff_tap > t_trigger + self.freeze_horizon_min or is_fault_affected:
                resched_idx.append(idx)

        best_jobs = [j.copy() for j in jobs]
        best_res = sim.simulate(best_jobs)
        best_obj = self._objective(best_res)

        # Tier 2: Dynamic parallel refining unit reassignment (1#LF<->3#LF, 1#RH<->2#RH)
        for _pass in range(2):
            changed = False
            for idx in resched_idx:
                j = best_jobs[idx]
                if "LF" in j.route:
                    alt_lf = "3#LF" if j.cur_lf_id == "1#LF" else "1#LF"
                    cand = [x.copy() for x in best_jobs]
                    cand[idx].cur_lf_id = alt_lf
                    c_res = sim.simulate(cand)
                    if self._is_better(c_res, best_res, 0.2):
                        best_jobs, best_res = cand, c_res
                        changed = True
                if "RH" in j.route:
                    alt_rh = "2#RH" if j.cur_rh_id == "1#RH" else "1#RH"
                    cand = [x.copy() for x in best_jobs]
                    cand[idx].cur_rh_id = alt_rh
                    c_res = sim.simulate(cand)
                    if self._is_better(c_res, best_res, 0.2):
                        best_jobs, best_res = cand, c_res
                        changed = True
            if not changed:
                break

        if tier == 2:
            return best_res, (time.perf_counter() - t0_cpu) * 1000.0

        # Tier 3 (<=10% CC reseq + bounded JIT tap pacing) & Tier 4 (unconstrained global reopt)
        max_reseq_heats = int(math.floor(0.10 * n)) if tier == 3 else n

        cc_groups: Dict[str, List[int]] = {}
        for idx in resched_idx:
            cc_groups.setdefault(best_jobs[idx].cc_id, []).append(idx)

        # Step A: Local CC sequence swap (Tier 3 bounded <=10%, Tier 4 unconstrained)
        for cc_id, idxs in cc_groups.items():
            idxs.sort(key=lambda i: best_jobs[i].cur_cc_seq)
            if len(idxs) < 2:
                continue
            max_span = 2 if tier == 3 else len(idxs)
            improved = True
            while improved:
                improved = False
                for a in range(len(idxs)):
                    for b in range(a + 1, min(len(idxs), a + max_span)):
                        i1, i2 = idxs[a], idxs[b]
                        cand = [x.copy() for x in best_jobs]
                        cand[i1].cur_cc_seq, cand[i2].cur_cc_seq = cand[i2].cur_cc_seq, cand[i1].cur_cc_seq
                        reseq_now = sum(1 for x in cand if x.cur_cc_seq != x.orig_cc_seq)
                        if reseq_now > max_reseq_heats:
                            continue
                        c_res = sim.simulate(cand)
                        if self._is_better(c_res, best_res, 0.2 if tier == 4 else 0.5):
                            best_jobs, best_res = cand, c_res
                            idxs[a], idxs[b] = idxs[b], idxs[a]
                            improved = True
                            break
                    if improved:
                        break

        # Step B: JIT BOF tap pacing for reschedulable heats (preserving Q2 unilateral buffer b*)
        shift_lo, shift_hi = (-8.0, 15.0) if tier == 3 else (-25.0, 40.0)
        for _pass in range(2):
            for idx in resched_idx:
                j = best_jobs[idx]
                lg = best_res.heat_logs.get(j.heat_id)
                if lg is None:
                    continue
                # Retain b_star_min unilateral safety buffer at CC; only trim excess wait above b*
                cc_excess = max(0.0, lg["cc_wait"] - self.b_star_min)
                excess_wait = cc_excess + 0.6 * lg["proc_wait"]
                if excess_wait > 2.0:
                    target_shift = min(shift_hi, max(shift_lo, j.cur_tap_shift + 0.75 * excess_wait))
                    if abs(target_shift - j.cur_tap_shift) > 1.0:
                        cand = [x.copy() for x in best_jobs]
                        cand[idx].cur_tap_shift = target_shift
                        c_res = sim.simulate(cand)
                        if self._is_better(c_res, best_res, 0.2):
                            best_jobs, best_res = cand, c_res

        # Step C (Tier 4): Global multi-pass sequence & unit re-optimization (theoretical bound)
        if tier == 4:
            for _gpass in range(2):
                improved_g = False
                for cc_id, idxs in cc_groups.items():
                    idxs.sort(key=lambda i: best_jobs[i].cur_cc_seq)
                    for a in range(len(idxs)):
                        for b in range(a + 1, len(idxs)):
                            i1, i2 = idxs[a], idxs[b]
                            cand = [x.copy() for x in best_jobs]
                            cand[i1].cur_cc_seq, cand[i2].cur_cc_seq = cand[i2].cur_cc_seq, cand[i1].cur_cc_seq
                            c_res = sim.simulate(cand)
                            if self._is_better(c_res, best_res, 0.2):
                                best_jobs, best_res = cand, c_res
                                idxs[a], idxs[b] = idxs[b], idxs[a]
                                improved_g = True

                for idx in resched_idx:
                    j = best_jobs[idx]
                    if "LF" in j.route:
                        cand = [x.copy() for x in best_jobs]
                        cand[idx].cur_lf_id = "3#LF" if j.cur_lf_id == "1#LF" else "1#LF"
                        c_res = sim.simulate(cand)
                        if self._is_better(c_res, best_res, 0.2):
                            best_jobs, best_res = cand, c_res
                            improved_g = True
                    if "RH" in j.route:
                        cand = [x.copy() for x in best_jobs]
                        cand[idx].cur_rh_id = "2#RH" if j.cur_rh_id == "1#RH" else "1#RH"
                        c_res = sim.simulate(cand)
                        if self._is_better(c_res, best_res, 0.2):
                            best_jobs, best_res = cand, c_res
                            improved_g = True
                if not improved_g:
                    break

        return best_res, (time.perf_counter() - t0_cpu) * 1000.0


# ---------------------------------------------------------------------------
# 5. Data Loading & Window Extraction (Aligned 1-to-1 with Q0 clean_heats.parquet)
# ---------------------------------------------------------------------------
def load_real_dataset() -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Missing Q0 parquet: {PARQUET_PATH}")
    q0_meta: Dict[str, Any] = {}
    if Q0_METRICS_PATH.exists():
        with open(Q0_METRICS_PATH, "r", encoding="utf-8") as f:
            q0_meta = json.load(f)

    df = pd.read_parquet(PARQUET_PATH)
    for col in ["出钢结束时间", "开浇时间", "停浇时间", "出钢开始时间", "重罐吊起时间"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Use Q0 canonical 4-anchor monotonic caliber & valid window_8h_id
    if "is_4anchor_mono_repaired" in df.columns:
        df = df[df["is_4anchor_mono_repaired"] == True].copy()
    else:
        mask = (
            df["出钢结束时间"].notna()
            & df["开浇时间"].notna()
            & df["停浇时间"].notna()
            & (df["开浇时间"] > df["出钢结束时间"])
            & (df["停浇时间"] > df["开浇时间"])
        )
        df = df[mask].copy()

    if "window_8h_id" in df.columns:
        df = df[df["window_8h_id"].notna()].copy()

    df = df.sort_values("出钢结束时间").reset_index(drop=True)

    # Extract pure processing durations in MINUTES from Q0 verified columns
    def get_q0_col(col_name: str, default_val: float, lo: float, hi: float) -> np.ndarray:
        if col_name in df.columns:
            arr = pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=float)
        else:
            arr = np.full(len(df), default_val, dtype=float)
        arr = np.where(np.isnan(arr), default_val, arr)
        return np.clip(arr, lo, hi)

    # Pure argon/car hold time after tap end (subtracting nominal crane wait ~5 min)
    raw_bof_lift = get_q0_col("w_bof_lift_min", 18.0, 4.0, 45.0)
    df["_tap_hold_min"] = np.clip(raw_bof_lift - 5.0, 5.0, 28.0)

    df["_lf_dur_min"] = get_q0_col("lf_proc_min", 37.0, 18.0, 75.0)
    df["_rh_dur_min"] = get_q0_col("rh_proc_min", 39.0, 18.0, 70.0)
    df["_cc_dur_min"] = get_q0_col("cc_cast_min", 41.0, 25.0, 65.0)
    df["_cc_wait_min"] = get_q0_col("w_cc_wait_min", 12.0, 0.0, 120.0)

    # Empirical tap_delay distribution from clean_计划实际偏差.csv (cross-checked with Q0 dev_bof_start_min)
    dev_df = pd.read_csv(DEV_CSV_PATH)
    m_dev = dev_df[dev_df["匹配实际标志"] == True].copy()
    tap_dev_all = pd.to_numeric(m_dev["出钢开始偏差_分"], errors="coerce").dropna()
    tap_dev_realistic = tap_dev_all[(tap_dev_all >= -30.0) & (tap_dev_all <= 60.0)].to_numpy()

    info = {
        "source": str(PARQUET_PATH),
        "n_heats": int(len(df)),
        "q0_loaded": bool(q0_meta),
        "tap_delay_p50": round(float(np.median(tap_dev_realistic)), 3),
        "tap_delay_p75": round(float(np.quantile(tap_dev_realistic, 0.75)), 3),
        "tap_delay_p90": round(float(np.quantile(tap_dev_realistic, 0.90)), 3),
    }
    return df, tap_dev_realistic, info


def build_8h_windows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Build the exact 52 continuous 8h windows defined by Q0 `window_8h_id`."""
    windows = []
    for wid, sub in df.groupby("window_8h_id", sort=True):
        sub = sub.copy()
        if len(sub) < 8:
            continue
        cur_t = sub["出钢结束时间"].min()
        nxt_t = sub["出钢结束时间"].max()

        cc_counters: Dict[str, int] = {"1#CC": 0, "2#CC": 0, "3#CC": 0}
        sub_cc = sub.sort_values("开浇时间").reset_index(drop=True)
        seq_map: Dict[str, int] = {}
        for _, row in sub_cc.iterrows():
            cc_raw = row.get("连铸机设备号", 1.0)
            try:
                cc_num = int(float(cc_raw)) if not pd.isna(cc_raw) else 1
            except Exception:
                cc_num = 1
            cc_id = f"{cc_num}#CC" if cc_num in (1, 2, 3) else "1#CC"
            cc_counters[cc_id] += 1
            seq_map[str(row["熔炼号"])] = cc_counters[cc_id]

        jobs: List[HeatJob] = []
        sub_tap = sub.sort_values("出钢结束时间").reset_index(drop=True)
        for _, row in sub_tap.iterrows():
            hid = str(row["熔炼号"])
            bof_raw = str(row.get("转炉设备号", "B")).strip()
            bof = bof_raw if bof_raw in ("A", "B", "C") else "B"

            route = str(row.get("精炼路线", row.get("精炼路线推断", "仅LF"))).strip()
            if route not in ("仅LF", "仅RH", "LF->RH", "RH->LF"):
                route = "仅LF"

            lf_raw = row.get("LF设备号", np.nan)
            lf_id = None
            if "LF" in route:
                try:
                    lf_id = "3#LF" if (not pd.isna(lf_raw) and int(float(lf_raw)) == 3) else "1#LF"
                except Exception:
                    lf_id = "1#LF"

            rh_raw = row.get("RH设备号", np.nan)
            rh_id = None
            if "RH" in route:
                try:
                    rh_id = "2#RH" if (not pd.isna(rh_raw) and int(float(rh_raw)) == 2) else "1#RH"
                except Exception:
                    rh_id = "1#RH"

            cc_raw = row.get("连铸机设备号", 1.0)
            try:
                cc_num = int(float(cc_raw)) if not pd.isna(cc_raw) else 1
            except Exception:
                cc_num = 1
            cc_id = f"{cc_num}#CC" if cc_num in (1, 2, 3) else "1#CC"

            tap_rel = (row["出钢结束时间"] - cur_t).total_seconds() / 60.0
            cast_raw = row.get("连连浇号_对齐", row.get("连连浇号", np.nan))
            cast_id = f"SINGLE_{hid}" if pd.isna(cast_raw) or not str(cast_raw).strip() else str(cast_raw).strip()

            jobs.append(
                HeatJob(
                    heat_id=hid,
                    bof=bof,
                    route=route,
                    plan_tap_end=float(tap_rel),
                    tap_hold_min=float(row["_tap_hold_min"]),
                    lf_id=lf_id,
                    lf_dur=float(row["_lf_dur_min"]),
                    rh_id=rh_id,
                    rh_dur=float(row["_rh_dur_min"]),
                    cc_id=cc_id,
                    cc_dur=float(row["_cc_dur_min"]),
                    cast_id=cast_id,
                    orig_cc_seq=seq_map[hid],
                    actual_wait_hist=float(row["_cc_wait_min"]),
                )
            )

        windows.append({
            "window_id": int(wid),
            "start_time": cur_t.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": nxt_t.strftime("%Y-%m-%d %H:%M:%S"),
            "n_heats": len(jobs),
            "jobs": jobs,
        })
    return windows


# ---------------------------------------------------------------------------
# 6. Experiments 3.1, 3.2, 3.3
# ---------------------------------------------------------------------------
def run_all_experiments() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    df, tap_dev_dist, data_info = load_real_dataset()
    windows = build_8h_windows(df)

    b_star = 6.0
    q2_aligned = False
    if Q2_METRICS_PATH.exists():
        try:
            with open(Q2_METRICS_PATH, "r", encoding="utf-8") as f:
                q2_m = json.load(f)
            if "exp_2_3_robust_buffer_cvar" in q2_m and "optimal_b_star_min" in q2_m["exp_2_3_robust_buffer_cvar"]:
                b_star = float(q2_m["exp_2_3_robust_buffer_cvar"]["optimal_b_star_min"])
                q2_aligned = True
            elif "b_star_min" in q2_m or "optimal_buffer_b" in q2_m:
                b_star = float(q2_m.get("b_star_min", q2_m.get("optimal_buffer_b", 6.0)))
                q2_aligned = True
        except Exception:
            pass

    pos_delays = tap_dev_dist[(tap_dev_dist >= 10.0) & (tap_dev_dist <= 25.0)]
    if len(pos_delays) < 10:
        pos_delays = np.array([12.0, 15.0, 18.0, 22.0, 25.0])
    delta_trig = round(float(np.quantile(tap_dev_dist[tap_dev_dist > 0], 0.50)), 2)

    rescheduler = RollingHorizonRescheduler(
        delta_trig_min=delta_trig,
        b_star_min=b_star,
        freeze_horizon_min=12.0,
    )

    rep_wins = sorted(windows, key=lambda w: w["n_heats"], reverse=True)[:10]

    # -----------------------------------------------------------------------
    # Experiment 3.1: Four Disruption Scenarios Stress Test
    # -----------------------------------------------------------------------
    scenarios_spec = {
        "S1_tap_delay_10_25": "Tap Delay (10~25 min from empirical tap_delay)",
        "S2_argon_hold_plus15": "Argon/Ladle-Car Hold (+15 min)",
        "S3_lf1_fault_30_45": "1#LF Temporary Fault (30~45 min, reroute to 3#LF)",
        "S4_crane3_fault_30": "3#450 Crane Back-off Fault (30 min, 4#450+5#450 only)",
    }

    exp31_results: Dict[str, Any] = {}
    for s_key, s_desc in scenarios_spec.items():
        tier_records: Dict[str, List[Dict[str, float]]] = {f"Tier {t}": [] for t in range(5)}
        for w in rep_wins:
            base_jobs = [j.copy() for j in w["jobs"]]
            mid_t = 120.0
            lf1_fault = None
            crane3_fault = None

            if s_key == "S1_tap_delay_10_25":
                # Delay heats at front of casts to stress downstream CC sequence & LF/RH queues
                cand_idxs = [i for i, j in enumerate(base_jobs) if j.plan_tap_end >= 50.0][:5]
                for ci in cand_idxs:
                    base_jobs[ci].extra_tap_delay = float(rng.choice(pos_delays))
                t_trig = 40.0
            elif s_key == "S2_argon_hold_plus15":
                cand_idxs = [i for i, j in enumerate(base_jobs) if j.plan_tap_end >= 50.0][:5]
                for ci in cand_idxs:
                    base_jobs[ci].extra_argon_hold = 15.0
                t_trig = 40.0
            elif s_key == "S3_lf1_fault_30_45":
                fault_dur = float(rng.uniform(30.0, 45.0))
                lf1_fault = (mid_t, mid_t + fault_dur)
                t_trig = mid_t - 20.0
            else:
                crane3_fault = (mid_t, mid_t + 30.0)
                t_trig = mid_t - 20.0

            t0_res, _ = rescheduler.solve_tier(
                base_jobs, tier=0, t_trigger=t_trig, lf1_fault=lf1_fault, crane3_fault=crane3_fault
            )
            for t in range(5):
                res, dt_ms = rescheduler.solve_tier(
                    base_jobs, tier=t, t_trigger=t_trig, lf1_fault=lf1_fault, crane3_fault=crane3_fault
                )
                wait_red_pct = 100.0 * (t0_res.total_wait_min - res.total_wait_min) / max(1e-6, t0_res.total_wait_min)
                bc_red = t0_res.break_cast_count - res.break_cast_count
                tier_records[f"Tier {t}"].append({
                    "total_wait_min": res.total_wait_min,
                    "mean_wait_min": res.mean_wait_min,
                    "wait_reduction_pct": wait_red_pct,
                    "break_cast_count": float(res.break_cast_count),
                    "break_cast_reduced": float(bc_red),
                    "reseq_pct": res.reseq_pct,
                    "solve_time_ms": dt_ms,
                    "crane_wait_min": res.crane_wait_min,
                    "proc_wait_min": res.process_wait_min,
                    "cc_wait_min": res.cc_wait_min,
                })

        summary_tiers = {}
        for t_name, recs in tier_records.items():
            summary_tiers[t_name] = {
                "mean_total_wait_min": round(float(np.mean([r["total_wait_min"] for r in recs])), 3),
                "mean_wait_per_heat_min": round(float(np.mean([r["mean_wait_min"] for r in recs])), 3),
                "wait_reduction_pct": round(float(np.mean([r["wait_reduction_pct"] for r in recs])), 2),
                "mean_break_casts": round(float(np.mean([r["break_cast_count"] for r in recs])), 2),
                "total_break_casts_reduced": int(sum(r["break_cast_reduced"] for r in recs)),
                "reseq_pct": round(float(np.mean([r["reseq_pct"] for r in recs])), 2),
                "mean_solve_time_ms": round(float(np.mean([r["solve_time_ms"] for r in recs])), 2),
            }
        exp31_results[s_key] = {
            "description": s_desc,
            "n_test_windows": len(rep_wins),
            "tiers": summary_tiers,
        }

    # -----------------------------------------------------------------------
    # Experiment 3.2: Pareto Front (Wait Reduction % vs Re-sequenced Heat %)
    # -----------------------------------------------------------------------
    pareto_summary: List[Dict[str, Any]] = []
    for t in range(5):
        t_name = f"Tier {t}"
        all_wr = [exp31_results[s]["tiers"][t_name]["wait_reduction_pct"] for s in scenarios_spec]
        all_rs = [exp31_results[s]["tiers"][t_name]["reseq_pct"] for s in scenarios_spec]
        all_bc = [exp31_results[s]["tiers"][t_name]["mean_break_casts"] for s in scenarios_spec]
        all_ms = [exp31_results[s]["tiers"][t_name]["mean_solve_time_ms"] for s in scenarios_spec]
        all_mw = [exp31_results[s]["tiers"][t_name]["mean_wait_per_heat_min"] for s in scenarios_spec]
        pareto_summary.append({
            "tier": t_name,
            "tier_idx": t,
            "wait_reduction_pct": round(float(np.mean(all_wr)), 2),
            "reseq_pct": round(float(np.mean(all_rs)), 2),
            "mean_wait_per_heat_min": round(float(np.mean(all_mw)), 3),
            "mean_break_casts": round(float(np.mean(all_bc)), 2),
            "mean_solve_time_ms": round(float(np.mean(all_ms)), 2),
        })

    # -----------------------------------------------------------------------
    # Experiment 3.3: Full 17.5-Day All Continuous 8h Windows Rolling Replay
    # -----------------------------------------------------------------------
    replay_rows: List[Dict[str, Any]] = []
    for w in windows:
        base_jobs = [j.copy() for j in w["jobs"]]
        n_w = len(base_jobs)
        k_dist = max(1, int(round(0.25 * n_w)))
        dist_idxs = rng.choice(n_w, size=k_dist, replace=False)
        for di in dist_idxs:
            d_val = float(rng.choice(tap_dev_dist[tap_dev_dist > 0]))
            base_jobs[di].extra_tap_delay = min(35.0, max(2.0, d_val))

        row: Dict[str, Any] = {
            "window_id": w["window_id"],
            "start_time": w["start_time"],
            "n_heats": n_w,
        }
        res_t0, _ = rescheduler.solve_tier(base_jobs, tier=0, t_trigger=0.0)
        row["tier0_total_wait_min"] = res_t0.total_wait_min
        row["tier0_mean_wait_min"] = res_t0.mean_wait_min
        row["tier0_break_casts"] = res_t0.break_cast_count

        for t in [1, 2, 3, 4]:
            res_t, dt_ms = rescheduler.solve_tier(base_jobs, tier=t, t_trigger=0.0)
            wr_pct = 100.0 * (res_t0.total_wait_min - res_t.total_wait_min) / max(1e-6, res_t0.total_wait_min)
            row[f"tier{t}_total_wait_min"] = res_t.total_wait_min
            row[f"tier{t}_mean_wait_min"] = res_t.mean_wait_min
            row[f"tier{t}_wait_reduction_min"] = round(res_t0.total_wait_min - res_t.total_wait_min, 3)
            row[f"tier{t}_wait_reduction_pct"] = round(wr_pct, 2)
            row[f"tier{t}_break_casts"] = res_t.break_cast_count
            row[f"tier{t}_break_cast_reduced"] = res_t0.break_cast_count - res_t.break_cast_count
            row[f"tier{t}_reseq_pct"] = res_t.reseq_pct
            row[f"tier{t}_solve_time_ms"] = round(dt_ms, 2)

        replay_rows.append(row)

    replay_df = pd.DataFrame(replay_rows)
    replay_summary = {
        "n_windows": int(len(replay_df)),
        "total_heats_replayed": int(replay_df["n_heats"].sum()),
        "tier0_total_break_casts": int(replay_df["tier0_break_casts"].sum()),
        "tier0_mean_window_wait_min": round(float(replay_df["tier0_total_wait_min"].mean()), 2),
        "tiers": {},
    }
    for t in [1, 2, 3, 4]:
        replay_summary["tiers"][f"Tier {t}"] = {
            "mean_wait_reduction_pct": round(float(replay_df[f"tier{t}_wait_reduction_pct"].mean()), 2),
            "median_wait_reduction_pct": round(float(replay_df[f"tier{t}_wait_reduction_pct"].median()), 2),
            "mean_wait_reduction_min_per_window": round(float(replay_df[f"tier{t}_wait_reduction_min"].mean()), 2),
            "total_break_casts_after": int(replay_df[f"tier{t}_break_casts"].sum()),
            "total_break_casts_reduced": int(replay_df[f"tier{t}_break_cast_reduced"].sum()),
            "break_cast_reduction_pct": round(
                100.0 * float(replay_df[f"tier{t}_break_cast_reduced"].sum()) / max(1, replay_df["tier0_break_casts"].sum()),
                2,
            ),
            "mean_solve_time_ms": round(float(replay_df[f"tier{t}_solve_time_ms"].mean()), 2),
            "p95_solve_time_ms": round(float(replay_df[f"tier{t}_solve_time_ms"].quantile(0.95)), 2),
            "mean_reseq_pct": round(float(replay_df[f"tier{t}_reseq_pct"].mean()), 2),
            "max_reseq_pct": round(float(replay_df[f"tier{t}_reseq_pct"].max()), 2),
        }

    q3_metrics = {
        "data_source": data_info,
        "rolling_horizon_params": {
            "delta_trig_min": delta_trig,
            "b_star_min": b_star,
            "q2_b_star_aligned": q2_aligned,
            "freeze_horizon_min": rescheduler.freeze_horizon_min,
            "break_cast_threshold_min": BREAK_CAST_GAP_MIN,
            "tier3_reseq_cap_pct": 10.0,
        },
        "exp_3_1_disruption_scenarios": exp31_results,
        "exp_3_2_pareto_front": pareto_summary,
        "exp_3_3_full_cycle_replay": replay_summary,
    }

    q3_cache = {
        "pareto_tiers": pareto_summary,
        "scenario_pareto": exp31_results,
        "replay_windows": replay_rows,
    }

    with open(OUT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(q3_metrics, f, ensure_ascii=False, indent=2)
    with open(OUT_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(q3_cache, f, ensure_ascii=False, indent=2)

    print(f"[Q3 DONE] Windows={len(replay_df)}, Heats={replay_summary['total_heats_replayed']}")
    for p in pareto_summary:
        print(
            f"  {p['tier']}: wait_red={p['wait_reduction_pct']}%, "
            f"reseq={p['reseq_pct']}%, break_casts={p['mean_break_casts']}, "
            f"solve={p['mean_solve_time_ms']}ms"
        )
    print("Full-cycle replay Tier 3:", replay_summary["tiers"]["Tier 3"])


if __name__ == "__main__":
    run_all_experiments()
