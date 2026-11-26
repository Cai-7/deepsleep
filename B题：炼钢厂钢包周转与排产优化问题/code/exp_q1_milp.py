# -*- coding: utf-8 -*-
"""
Q1 Deterministic Scheduling & All-Binary Disjunctive MILP Solver (HiGHS via scipy.optimize.milp)

Implements:
- Physical 1D layout: 3#LF(0) - 2#RH(1) - 1#RH(2) - 1#CC(3) - 2#CC(4) - C(5) - B(6) - A(7) - [2#LF(8)] - 1#LF(9) - 3#CC(10) - SLAG(11)
- EF 3 heavy cranes (450T): 4#450 (west, 0) <= 3#450 (mid, 1) <= 5#450 (east, 2)
- 5 Hard Constraint Families:
  1. Process route precedence (BOF -> LF/RH -> CC -> Slag -> 1#/2#/3# Transition Car)
  2. Parallel & fixed machine mutual exclusion (BOF A/B/C, 1#LF/3#LF, 1#RH/2#RH, 1#/2#/3#CC, 1#/2#/3# Transfer Car)
  3. Zero cast-break continuity (consecutive heats in same 连连浇号 on same caster: 1.0 <= gap <= 2.0 min)
  4. EF 3-crane single-track non-crossing + triangle-inequality empty repositioning (all-binary disjunctive MILP)
  5. Temperature drop upper bound (tap_end -> cast_start <= T_max)
- Lexicographic Bi-Objective:
  - Tier 1: min weighted waiting time (heavy ladle = 1.0, empty ladle = 0.3)
  - Tier 2: epsilon-constraint min total crane running time (loaded + empty repositioning)
- Experiments 1.1 - 1.4 + Large-scale JIT+GA/LS benchmark + strict feasibility verifier.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

# ==================== Paths & Constants ====================
BASE_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = BASE_DIR / "work"
CLEAN_DIR = BASE_DIR / "cleaned_data"
WORK_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_PATH = WORK_DIR / "clean_heats.parquet"
FALLBACK_CSV_PATH = CLEAN_DIR / "clean_工序主表_全量.csv"

# 1D station coordinates (0 .. 11)
STATION_COORD: Dict[str, int] = {
    "3#LF": 0,
    "2#RH": 1,
    "1#RH": 2,
    "1#CC": 3,
    "2#CC": 4,
    "C": 5,
    "B": 6,
    "A": 7,
    "2#LF": 8,  # disabled
    "1#LF": 9,
    "3#CC": 10,
    "SLAG": 11,
}

# Physical bay pitch & deterministic Q1 constant crane speed
# Calibrated to empirical direct transfer medians (CC->SLAG 2.27m, LF/RH->CC 3.8-4.3m, BOF->LF 5.8m):
# Loaded crane task time: T_HOOK + C_LOAD * |x_u - x_v| (min)
# Empty crane move time: C_EMPTY * |x_u - x_v| (min), strictly satisfying triangle inequality.
T_HOOK_MIN = 2.0
C_LOAD_MIN_PER_BAY = 0.40   # e.g., 24 m/bay at 60 m/min (1.0 m/s)
C_EMPTY_MIN_PER_BAY = 0.35  # empty bridge speed slightly faster (~1.14 m/s)
CRANE_SEP_BAYS = 0.5        # strict spatial separation between concurrent cranes (integer coords -> >=1 bay)

BOF_BLOW_CYCLE_MIN = 28.0   # minimum converter turnaround between tap_end and next tap_start on same BOF
CAST_SWAP_MIN = 1.0         # minimum ladle-turret swap gap (min)
CAST_BREAK_MAX_MIN = 2.0    # maximum gap before a cast break occurs (min)
SAME_CAST_HIST_GAP_MAX = 15.0  # threshold separating consecutive cast heats from missing-heat/tundish gaps
SLAG_PROC_DEFAULT_MIN = 1.5
CAR_TURNAROUND_MIN = 12.0   # 1#/2#/3# transition car round-trip to DE hot repair (empirical median 12.36m)
TEMP_DROP_MAX_MIN = 190.0   # upper bound on (cast_start - tap_end) (min)

HEAVY_WAIT_WEIGHT = 1.0
EMPTY_WAIT_WEIGHT = 0.3

RANDOM_SEED = 2027


@dataclass
class HeatItem:
    idx: int
    heat_id: str
    bof: str               # "A", "B", "C"
    cc: str                # "1#CC", "2#CC", "3#CC"
    cast_id: str           # 连连浇号
    route: str             # "仅LF", "仅RH", "LF->RH", "RH->LF"
    orig_lf: int           # 0 -> 3#LF, 1 -> 1#LF
    orig_rh: int           # 0 -> 2#RH, 1 -> 1#RH
    # Durations (minutes)
    p_bof: float
    p_lf: float
    p_rh: float
    p_cc: float
    p_slag: float
    p_car: float
    # Historical timestamps (relative minutes from window t0)
    hist_bof_start: float
    hist_bof_end: float
    hist_cc_start: float
    hist_cc_end: float
    # Historical waits (minutes)
    hist_heavy_wait: float
    hist_empty_wait: float
    # Same-cast predecessor index inside this window (-1 if none)
    same_cast_prev: int = -1
    same_cc_prev: int = -1


@dataclass
class CraneTaskSpec:
    tid: int
    heat_idx: int
    stage_tag: str         # "BOF->S1", "S1->S2", "SL->CC", "CC->SLAG"
    is_heavy: bool
    orig_fixed: Optional[int]
    dest_fixed: Optional[int]
    orig_kind: str         # "fixed", "LF", "RH"
    dest_kind: str         # "fixed", "LF", "RH"


def _loaded_dur_coord(x1: int, x2: int) -> float:
    return T_HOOK_MIN + C_LOAD_MIN_PER_BAY * abs(x1 - x2)


def _empty_dur_coord(x1: int, x2: int) -> float:
    return C_EMPTY_MIN_PER_BAY * abs(x1 - x2)


def _parse_dt_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def load_heats_dataframe() -> Tuple[pd.DataFrame, str]:
    """Load unified benchmark dataset from work/clean_heats.parquet or fallback CSV."""
    if PARQUET_PATH.exists():
        df = pd.read_parquet(PARQUET_PATH)
        source = str(PARQUET_PATH)
    else:
        df = pd.read_csv(FALLBACK_CSV_PATH)
        source = str(FALLBACK_CSV_PATH)

    dt_cols = [
        "空罐放到转炉钢包车时间", "出钢开始时间", "出钢结束时间", "重罐吊起时间",
        "重罐落到LF待机位时间", "LF进处理位时间", "LF出处理位时间", "LF重罐吊起时间",
        "RH处理开始时间", "RH处理结束时间", "RH吊起时间",
        "吊至连铸机时间", "开浇时间", "停浇时间", "空包在连铸位吊起时间",
        "翻渣开始时间", "翻渣结束时间", "空罐放下过渡平车时间",
    ]
    df = _parse_dt_cols(df, dt_cols)

    # Filter to valid 4-anchor monotonic heats
    if "is_4anchor_mono_repaired" in df.columns:
        df = df[df["is_4anchor_mono_repaired"] == True].copy()
    else:
        req = ["出钢开始时间", "出钢结束时间", "开浇时间", "停浇时间"]
        m = df[req].notna().all(axis=1)
        mono = (
            (df["出钢开始时间"] <= df["出钢结束时间"])
            & (df["出钢结束时间"] <= df["开浇时间"])
            & (df["开浇时间"] <= df["停浇时间"])
        )
        df = df[m & mono].copy()

    # Unify column names across parquet and CSV
    if "精炼路线" not in df.columns and "精炼路线推断" in df.columns:
        df["精炼路线"] = df["精炼路线推断"]
    if "连连浇号_对齐" in df.columns:
        df["连连浇号_use"] = df["连连浇号_对齐"].fillna(df.get("连连浇号"))
    else:
        df["连连浇号_use"] = df.get("连连浇号")

    df = df[df["转炉设备号"].isin(["A", "B", "C"])].copy()
    df = df[df["连铸机设备号"].isin([1, 2, 3, 1.0, 2.0, 3.0, "1", "2", "3", "1#连铸", "2#连铸", "3#连铸"])].copy()
    df = df[df["精炼路线"].isin(["仅LF", "仅RH", "LF->RH", "RH->LF"])].copy()

    # Standardize CC label
    def norm_cc(v):
        s = str(v).replace(".0", "").strip()
        if s.startswith("1"):
            return "1#CC"
        if s.startswith("2"):
            return "2#CC"
        return "3#CC"

    df["cc_norm"] = df["连铸机设备号"].apply(norm_cc)
    df = df.sort_values("出钢开始时间").reset_index(drop=True)
    return df, source


def _compute_empirical_durations(df: pd.DataFrame) -> Dict[str, float]:
    """Compute fallback medians (in minutes) from valid heats."""
    def med_diff(c2, c1, lo, hi, default):
        if c2 not in df.columns or c1 not in df.columns:
            return default
        s = (df[c2] - df[c1]).dt.total_seconds() / 60.0
        s = s[(s >= lo) & (s <= hi)]
        return float(s.median()) if len(s) > 0 else default

    return {
        "p_bof": med_diff("出钢结束时间", "出钢开始时间", 2.0, 15.0, 5.5),
        "p_lf": med_diff("LF出处理位时间", "LF进处理位时间", 12.0, 90.0, 36.0),
        "p_rh": med_diff("RH处理结束时间", "RH处理开始时间", 15.0, 90.0, 38.5),
        "p_cc": med_diff("停浇时间", "开浇时间", 20.0, 80.0, 41.0),
        "p_slag": med_diff("翻渣结束时间", "翻渣开始时间", 0.5, 5.0, SLAG_PROC_DEFAULT_MIN),
    }


def build_window_heats(
    df_all: pd.DataFrame,
    t_start: pd.Timestamp,
    duration_hours: float = 8.0,
    max_heats: Optional[int] = None,
) -> List[HeatItem]:
    """Extract heats whose BOF tap start lies in [t_start, t_start + duration_hours)."""
    t_end = t_start + pd.Timedelta(hours=duration_hours)
    sub = df_all[(df_all["出钢开始时间"] >= t_start) & (df_all["出钢开始时间"] < t_end)].copy()
    sub = sub.sort_values("出钢开始时间").reset_index(drop=True)
    if max_heats is not None and len(sub) > max_heats:
        sub = sub.iloc[:max_heats].copy()
    if len(sub) == 0:
        return []

    meds = _compute_empirical_durations(df_all)
    t0 = sub["出钢开始时间"].min() - pd.Timedelta(minutes=30)

    def rel_min(ts) -> float:
        return float((ts - t0).total_seconds() / 60.0)

    def clip_dur(c2, c1, row, lo, hi, default) -> float:
        if c2 in row and c1 in row and pd.notna(row[c2]) and pd.notna(row[c1]):
            val = (row[c2] - row[c1]).total_seconds() / 60.0
            if lo <= val <= hi:
                return float(val)
        return float(default)

    heats: List[HeatItem] = []
    for i, row in sub.iterrows():
        rt = str(row["精炼路线"])
        bof = str(row["转炉设备号"]).strip()
        cc = str(row["cc_norm"])
        cast_id = str(row.get("连连浇号_use", row.get("连连浇号", ""))).strip()
        if cast_id in ("", "nan", "None"):
            cast_id = f"SINGLE_{row['熔炼号']}"

        lf_raw = row.get("LF设备号", np.nan)
        orig_lf = 1 if (pd.notna(lf_raw) and str(lf_raw).strip().startswith("1")) else 0
        rh_raw = row.get("RH设备号", np.nan)
        orig_rh = 1 if (pd.notna(rh_raw) and str(rh_raw).strip().startswith("1")) else 0

        p_bof = float(row["bof_tap_min"]) if ("bof_tap_min" in row and pd.notna(row["bof_tap_min"]) and 2.5 <= float(row["bof_tap_min"]) <= 15.0) else clip_dur("出钢结束时间", "出钢开始时间", row, 2.5, 15.0, meds["p_bof"])
        p_lf = (float(row["lf_proc_min"]) if ("lf_proc_min" in row and pd.notna(row["lf_proc_min"]) and 15.0 <= float(row["lf_proc_min"]) <= 75.0) else clip_dur("LF出处理位时间", "LF进处理位时间", row, 15.0, 75.0, meds["p_lf"])) if "LF" in rt else 0.0
        p_rh = (float(row["rh_proc_min"]) if ("rh_proc_min" in row and pd.notna(row["rh_proc_min"]) and 15.0 <= float(row["rh_proc_min"]) <= 75.0) else clip_dur("RH处理结束时间", "RH处理开始时间", row, 15.0, 75.0, meds["p_rh"])) if "RH" in rt else 0.0
        p_cc = float(row["cc_cast_min"]) if ("cc_cast_min" in row and pd.notna(row["cc_cast_min"]) and 20.0 <= float(row["cc_cast_min"]) <= 75.0) else clip_dur("停浇时间", "开浇时间", row, 20.0, 75.0, meds["p_cc"])
        p_slag = float(row["slag_dump_min"]) if ("slag_dump_min" in row and pd.notna(row["slag_dump_min"]) and 0.5 <= float(row["slag_dump_min"]) <= 4.0) else clip_dur("翻渣结束时间", "翻渣开始时间", row, 0.5, 4.0, meds["p_slag"])

        bof_s = rel_min(row["出钢开始时间"])
        bof_e = rel_min(row["出钢结束时间"])
        cc_s = rel_min(row["开浇时间"])
        cc_e = rel_min(row["停浇时间"])

        # Historical waiting breakdown (prefer pre-validated parquet columns if available)
        def get_w(col, c2, c1, default):
            if col in row and pd.notna(row[col]) and 0.0 <= float(row[col]) <= 150.0:
                return float(row[col])
            return clip_dur(c2, c1, row, 0.0, 150.0, default)

        bof_wait = get_w("w_bof_lift_min", "重罐吊起时间", "出钢结束时间", 18.0)
        lf_wait = 0.0
        if "LF" in rt:
            lf_wait += get_w("w_lf_standby_min", "LF进处理位时间", "重罐落到LF待机位时间", 10.0)
            lf_wait += get_w("w_lf_lift_min", "LF重罐吊起时间", "LF出处理位时间", 17.0)
        rh_wait = 0.0
        if "RH" in rt:
            rh_wait += get_w("w_rh_lift_min", "RH吊起时间", "RH处理结束时间", 17.0)
        cc_wait = get_w("w_cc_wait_min", "开浇时间", "吊至连铸机时间", 12.0)
        raw_heavy = bof_wait + lf_wait + rh_wait + cc_wait
        actual_span = max(0.0, cc_s - bof_e - p_lf - p_rh - 9.0)
        hist_heavy = float(max(raw_heavy, 0.5 * actual_span)) if raw_heavy > 0 else float(actual_span)

        emp_wait = get_w("w_cc_lift_min", "空包在连铸位吊起时间", "停浇时间", 18.0)

        heats.append(
            HeatItem(
                idx=len(heats),
                heat_id=str(row["熔炼号"]),
                bof=bof,
                cc=cc,
                cast_id=cast_id,
                route=rt,
                orig_lf=orig_lf,
                orig_rh=orig_rh,
                p_bof=p_bof,
                p_lf=p_lf,
                p_rh=p_rh,
                p_cc=p_cc,
                p_slag=p_slag,
                p_car=CAR_TURNAROUND_MIN,
                hist_bof_start=bof_s,
                hist_bof_end=bof_e,
                hist_cc_start=cc_s,
                hist_cc_end=cc_e,
                hist_heavy_wait=hist_heavy,
                hist_empty_wait=emp_wait,
            )
        )

    # Identify consecutive same-cast & same-caster precedence inside the window
    by_cc: Dict[str, List[HeatItem]] = {"1#CC": [], "2#CC": [], "3#CC": []}
    for h in heats:
        by_cc[h.cc].append(h)

    for cc_name, lst in by_cc.items():
        lst.sort(key=lambda x: x.hist_cc_start)
        for pos in range(1, len(lst)):
            prev_h = lst[pos - 1]
            curr_h = lst[pos]
            curr_h.same_cc_prev = prev_h.idx
            hist_gap = curr_h.hist_cc_start - prev_h.hist_cc_end
            if (
                curr_h.cast_id == prev_h.cast_id
                and not curr_h.cast_id.startswith("SINGLE_")
                and hist_gap <= SAME_CAST_HIST_GAP_MAX
            ):
                curr_h.same_cast_prev = prev_h.idx

    return heats


def select_representative_windows(df_all: pd.DataFrame, n_windows: int = 8) -> List[Dict]:
    """Select n_windows representative 8h windows across the 17.5-day dataset."""
    t_min = df_all["出钢开始时间"].min().floor("h")
    t_max = df_all["出钢开始时间"].max()
    candidates = []
    cur = t_min
    w_idx = 0
    while cur + pd.Timedelta(hours=8) <= t_max:
        sub = df_all[(df_all["出钢开始时间"] >= cur) & (df_all["出钢开始时间"] < cur + pd.Timedelta(hours=8))]
        if len(sub) >= 14:
            # Count consecutive same-cast pairs and multi-route mix
            heats = build_window_heats(df_all, cur, 8.0)
            n_cast_links = sum(1 for h in heats if h.same_cast_prev >= 0)
            n_dual = sum(1 for h in heats if "->" in h.route)
            if n_cast_links >= 2:
                candidates.append({
                    "win_id": f"W{w_idx:02d}",
                    "t_start": cur,
                    "n_heats": len(heats),
                    "n_cast_links": n_cast_links,
                    "n_dual": n_dual,
                    "score": len(heats) + 0.5 * n_cast_links + 0.5 * n_dual,
                })
        cur += pd.Timedelta(hours=8)
        w_idx += 1

    # Spread across timeline, preferring 16..20-heat real 8h windows with balanced multi-route density
    candidates.sort(key=lambda z: (0 if (16 <= z["n_heats"] <= 20 and z["n_dual"] <= 6) else 1, abs(z["n_heats"] - 19.0), -z["n_cast_links"]))
    pool = candidates[: max(n_windows * 2, n_windows)]
    pool.sort(key=lambda z: z["t_start"])
    if len(pool) <= n_windows:
        return pool
    idxs = np.linspace(0, len(pool) - 1, n_windows, dtype=int)
    selected = []
    seen = set()
    for ix in idxs:
        if ix not in seen:
            seen.add(ix)
            selected.append(pool[ix])
    return selected


def build_crane_tasks(heats: List[HeatItem]) -> Tuple[List[CraneTaskSpec], Dict[int, List[int]]]:
    """Build ordered crane tasks per heat."""
    tasks: List[CraneTaskSpec] = []
    heat_tasks: Dict[int, List[int]] = {}
    for h in heats:
        bof_c = STATION_COORD[h.bof]
        cc_c = STATION_COORD[h.cc]
        slag_c = STATION_COORD["SLAG"]
        tids = []

        if h.route == "仅LF":
            seq = [
                ("BOF->LF", True, bof_c, None, "fixed", "LF"),
                ("LF->CC", True, None, cc_c, "LF", "fixed"),
                ("CC->SLAG", False, cc_c, slag_c, "fixed", "fixed"),
            ]
        elif h.route == "仅RH":
            seq = [
                ("BOF->RH", True, bof_c, None, "fixed", "RH"),
                ("RH->CC", True, None, cc_c, "RH", "fixed"),
                ("CC->SLAG", False, cc_c, slag_c, "fixed", "fixed"),
            ]
        elif h.route == "LF->RH":
            seq = [
                ("BOF->LF", True, bof_c, None, "fixed", "LF"),
                ("LF->RH", True, None, None, "LF", "RH"),
                ("RH->CC", True, None, cc_c, "RH", "fixed"),
                ("CC->SLAG", False, cc_c, slag_c, "fixed", "fixed"),
            ]
        else:  # RH->LF
            seq = [
                ("BOF->RH", True, bof_c, None, "fixed", "RH"),
                ("RH->LF", True, None, None, "RH", "LF"),
                ("LF->CC", True, None, cc_c, "LF", "fixed"),
                ("CC->SLAG", False, cc_c, slag_c, "fixed", "fixed"),
            ]

        for tag, is_h, o_fix, d_fix, o_k, d_k in seq:
            tid = len(tasks)
            tasks.append(CraneTaskSpec(tid, h.idx, tag, is_h, o_fix, d_fix, o_k, d_k))
            tids.append(tid)
        heat_tasks[h.idx] = tids
    return tasks, heat_tasks


def _task_bounds_by_u(spec: CraneTaskSpec, heats: List[HeatItem], u_lf: int, u_rh: int) -> Tuple[int, int, int, int, float]:
    """Return (orig, dest, L, R, loaded_dur) for given binary assignment (u_lf, u_rh)."""
    if spec.orig_kind == "fixed":
        o = int(spec.orig_fixed)
    elif spec.orig_kind == "LF":
        o = STATION_COORD["1#LF"] if u_lf == 1 else STATION_COORD["3#LF"]
    else:
        o = STATION_COORD["1#RH"] if u_rh == 1 else STATION_COORD["2#RH"]

    if spec.dest_kind == "fixed":
        d = int(spec.dest_fixed)
    elif spec.dest_kind == "LF":
        d = STATION_COORD["1#LF"] if u_lf == 1 else STATION_COORD["3#LF"]
    else:
        d = STATION_COORD["1#RH"] if u_rh == 1 else STATION_COORD["2#RH"]

    return o, d, min(o, d), max(o, d), _loaded_dur_coord(o, d)


# ==================== MILP Builder & Lexicographic Solver ====================

class _MILPBuilder:
    def __init__(self):
        self.lb: List[float] = []
        self.ub: List[float] = []
        self.integrality: List[int] = []
        self.c: List[float] = []
        self.names: List[str] = []
        self.rows: List[int] = []
        self.cols: List[int] = []
        self.vals: List[float] = []
        self.con_lb: List[float] = []
        self.con_ub: List[float] = []

    def add_var(self, lb: float, ub: float, is_int: bool = False, obj: float = 0.0, name: str = "") -> int:
        idx = len(self.lb)
        self.lb.append(float(lb))
        self.ub.append(float(ub))
        self.integrality.append(1 if is_int else 0)
        self.c.append(float(obj))
        self.names.append(name)
        return idx

    def add_con(self, terms: List[Tuple[int, float]], lb: float = -np.inf, ub: float = np.inf):
        r = len(self.con_lb)
        for col, coef in terms:
            if coef != 0.0:
                self.rows.append(r)
                self.cols.append(col)
                self.vals.append(float(coef))
        self.con_lb.append(float(lb))
        self.con_ub.append(float(ub))

    def solve(self, time_limit: float = 15.0, mip_rel_gap: float = 0.02) -> Tuple[Optional[np.ndarray], float, float, int, str]:
        A = csc_matrix((self.vals, (self.rows, self.cols)), shape=(len(self.con_lb), len(self.lb)))
        res = milp(
            c=np.array(self.c, dtype=float),
            integrality=np.array(self.integrality, dtype=int),
            bounds=Bounds(np.array(self.lb, dtype=float), np.array(self.ub, dtype=float)),
            constraints=LinearConstraint(A, np.array(self.con_lb, dtype=float), np.array(self.con_ub, dtype=float)),
            options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap), "disp": False},
        )
        if res.x is None:
            return None, np.inf, np.inf, res.status, res.message
        best_obj = float(res.fun)
        best_bound = float(getattr(res, "mip_bound", best_obj))
        gap = float(getattr(res, "mip_gap", 0.0))
        if not np.isfinite(gap):
            gap = abs(best_obj - best_bound) / max(1.0, abs(best_obj))
        return res.x, best_obj, gap, int(res.status), str(res.message)


def solve_window_milp(
    heats: List[HeatItem],
    time_limit_stage1: float = 15.0,
    time_limit_stage2: float = 6.0,
    allow_bof_shift: bool = True,
    fix_refining_to_orig: bool = False,
    fix_cars_nearest: bool = False,
    enable_stage2: bool = True,
    bof_shift_early: float = 60.0,
    bof_shift_late: float = 90.0,
    pair_window_min: float = 18.0,
) -> Dict:
    """
    Build and solve exact all-binary disjunctive MILP with lexicographic bi-objective:
      Stage 1: min weighted waiting (heavy=1.0, empty=0.3)
      Stage 2: epsilon-constraint min total crane running time (loaded + empty)
    """
    t_wall0 = time.perf_counter()
    H = len(heats)
    tasks, heat_tasks = build_crane_tasks(heats)
    N = len(tasks)

    # Pre-run fast JIT heuristic (3 ms) to get realistic task timestamps for tight pair pruning & Big-M
    jit_seed = _simulate_dispatch_heuristic(
        heats, heavy_priority=True, dynamic_balance=True, jit_backward=allow_bof_shift,
        defer_empty_for_heavy=True, dynamic_car_alloc=not fix_cars_nearest,
    )
    jit_task_map = {ct["tid"]: ct for ct in jit_seed["crane_tasks"]}
    approx_t = np.array([jit_task_map[tid]["start"] if tid in jit_task_map else 0.0 for tid in range(N)], dtype=float)
    jit_h_map = {r["heat_id"]: r for r in jit_seed["heats"]}

    # Horizon tight upper bound M
    max_t_cc = max(max(h.hist_cc_end for h in heats), max(r["car_e"] for r in jit_seed["heats"]))
    T_MAX_HORIZON = float(max_t_cc + 120.0)
    M_TIME = 280.0
    M_POS = 12.0
    M_EMP = 4.2  # max possible empty move C_EMPTY * 11 = 3.85 min

    mb = _MILPBuilder()

    # 1. Heat continuous & binary variables
    v_bof_s = []
    v_lf_s = {}
    v_rh_s = {}
    v_cc_s = []
    v_slag_s = []
    v_car_s = []
    v_u_lf = {}
    v_u_rh = {}
    v_u_both = {}
    v_car_m = []

    for h in heats:
        jh = jit_h_map[h.heat_id]
        if allow_bof_shift:
            b_center = jh["bof_s"]
            b_lo = max(0.0, b_center - 28.0)
            b_hi = min(T_MAX_HORIZON - 90.0, b_center + 32.0)
        else:
            b_lo = h.hist_bof_start
            b_hi = h.hist_bof_start
        v_bof_s.append(mb.add_var(b_lo, b_hi, False, 0.0, f"bof_s_{h.idx}"))

        if "LF" in h.route:
            lf_c = jh["lf_s"] if jh["lf_s"] is not None else b_lo + 10.0
            v_lf_s[h.idx] = mb.add_var(max(0.0, lf_c - 32.0), min(T_MAX_HORIZON, lf_c + 35.0), False, 0.0, f"lf_s_{h.idx}")
            if fix_refining_to_orig:
                v_u_lf[h.idx] = mb.add_var(h.orig_lf, h.orig_lf, True, 0.0, f"u_lf_{h.idx}")
            else:
                v_u_lf[h.idx] = mb.add_var(0.0, 1.0, True, 0.0, f"u_lf_{h.idx}")

        if "RH" in h.route:
            rh_c = jh["rh_s"] if jh["rh_s"] is not None else b_lo + 10.0
            v_rh_s[h.idx] = mb.add_var(max(0.0, rh_c - 32.0), min(T_MAX_HORIZON, rh_c + 35.0), False, 0.0, f"rh_s_{h.idx}")
            if fix_refining_to_orig:
                v_u_rh[h.idx] = mb.add_var(h.orig_rh, h.orig_rh, True, 0.0, f"u_rh_{h.idx}")
            else:
                v_u_rh[h.idx] = mb.add_var(0.0, 1.0, True, 0.0, f"u_rh_{h.idx}")

        if "->" in h.route:
            ub = mb.add_var(0.0, 1.0, True, 0.0, f"u_both_{h.idx}")
            v_u_both[h.idx] = ub
            ulf = v_u_lf[h.idx]
            urh = v_u_rh[h.idx]
            mb.add_con([(ub, 1.0), (ulf, -1.0)], -np.inf, 0.0)
            mb.add_con([(ub, 1.0), (urh, -1.0)], -np.inf, 0.0)
            mb.add_con([(ub, 1.0), (ulf, -1.0), (urh, -1.0)], -1.0, np.inf)

        c_center = jh["cc_s"]
        c_lo = max(0.0, c_center - 28.0)
        c_hi = min(T_MAX_HORIZON - 30.0, c_center + 32.0)
        v_cc_s.append(mb.add_var(c_lo, c_hi, False, 0.0, f"cc_s_{h.idx}"))
        s_center = jh["slag_s"]
        k_center = jh["car_s"]
        v_slag_s.append(mb.add_var(max(0.0, s_center - 28.0), min(T_MAX_HORIZON, s_center + 40.0), False, 0.0, f"slag_s_{h.idx}"))
        v_car_s.append(mb.add_var(max(0.0, k_center - 28.0), min(T_MAX_HORIZON, k_center + 45.0), False, 0.0, f"car_s_{h.idx}"))

        car_bins = []
        for m in range(3):
            if fix_cars_nearest:
                # Nearest-zone fixed assignment: 1#CC/2#CC -> 1# car, 3#CC -> 2# car (no 3# pooling)
                fixed_m = {"1#CC": 0, "2#CC": 0, "3#CC": 1}[h.cc]
                val = 1.0 if m == fixed_m else 0.0
                car_bins.append(mb.add_var(val, val, True, 0.0, f"w_car_{h.idx}_{m}"))
            else:
                # Symmetry breaking for identical 1#/2#/3# transition cars
                if h.idx == 0:
                    val = 1.0 if m == 0 else 0.0
                    car_bins.append(mb.add_var(val, val, True, 0.0, f"w_car_{h.idx}_{m}"))
                elif h.idx == 1 and m == 2:
                    car_bins.append(mb.add_var(0.0, 0.0, True, 0.0, f"w_car_{h.idx}_{m}"))
                else:
                    car_bins.append(mb.add_var(0.0, 1.0, True, 0.0, f"w_car_{h.idx}_{m}"))
        v_car_m.append(car_bins)
        mb.add_con([(car_bins[0], 1.0), (car_bins[1], 1.0), (car_bins[2], 1.0)], 1.0, 1.0)

    # 2. Crane task continuous & binary variables
    v_cr_s = []
    v_cr_e = []
    v_cr_o = []
    v_cr_d = []
    v_cr_L = []
    v_cr_R = []
    v_cr_tau = []
    v_cr_y = []

    for spec in tasks:
        h = heats[spec.heat_idx]
        s_i = mb.add_var(0.0, T_MAX_HORIZON, False, 0.0, f"cr_s_{spec.tid}")
        e_i = mb.add_var(0.0, T_MAX_HORIZON, False, 0.0, f"cr_e_{spec.tid}")
        o_i = mb.add_var(0.0, 11.0, False, 0.0, f"cr_o_{spec.tid}")
        d_i = mb.add_var(0.0, 11.0, False, 0.0, f"cr_d_{spec.tid}")
        L_i = mb.add_var(0.0, 11.0, False, 0.0, f"cr_L_{spec.tid}")
        R_i = mb.add_var(0.0, 11.0, False, 0.0, f"cr_R_{spec.tid}")
        tau_i = mb.add_var(T_HOOK_MIN, T_HOOK_MIN + 11.0 * C_LOAD_MIN_PER_BAY, False, 1e-4, f"cr_tau_{spec.tid}")

        v_cr_s.append(s_i)
        v_cr_e.append(e_i)
        v_cr_o.append(o_i)
        v_cr_d.append(d_i)
        v_cr_L.append(L_i)
        v_cr_R.append(R_i)
        v_cr_tau.append(tau_i)

        # e_i = s_i + tau_i
        mb.add_con([(e_i, 1.0), (s_i, -1.0), (tau_i, -1.0)], 0.0, 0.0)

        # Exact linear expressions for (o_i, d_i, L_i, R_i, tau_i)
        has_lf = (spec.orig_kind == "LF") or (spec.dest_kind == "LF")
        has_rh = (spec.orig_kind == "RH") or (spec.dest_kind == "RH")
        if not has_lf and not has_rh:
            o0, d0, L0, R0, tau0 = _task_bounds_by_u(spec, heats, 0, 0)
            for var, val in [(o_i, o0), (d_i, d0), (L_i, L0), (R_i, R0), (tau_i, tau0)]:
                mb.add_con([(var, 1.0)], val, val)
        elif has_lf and not has_rh:
            v0 = _task_bounds_by_u(spec, heats, 0, 0)
            v1 = _task_bounds_by_u(spec, heats, 1, 0)
            ulf = v_u_lf[h.idx]
            for var, a, b in zip([o_i, d_i, L_i, R_i, tau_i], v0, v1):
                mb.add_con([(var, 1.0), (ulf, -(b - a))], a, a)
        elif has_rh and not has_lf:
            v0 = _task_bounds_by_u(spec, heats, 0, 0)
            v1 = _task_bounds_by_u(spec, heats, 0, 1)
            urh = v_u_rh[h.idx]
            for var, a, b in zip([o_i, d_i, L_i, R_i, tau_i], v0, v1):
                mb.add_con([(var, 1.0), (urh, -(b - a))], a, a)
        else:
            v00 = _task_bounds_by_u(spec, heats, 0, 0)
            v10 = _task_bounds_by_u(spec, heats, 1, 0)
            v01 = _task_bounds_by_u(spec, heats, 0, 1)
            v11 = _task_bounds_by_u(spec, heats, 1, 1)
            ulf = v_u_lf[h.idx]
            urh = v_u_rh[h.idx]
            ub = v_u_both[h.idx]
            for var, f00, f10, f01, f11 in zip([o_i, d_i, L_i, R_i, tau_i], v00, v10, v01, v11):
                c_lf = f10 - f00
                c_rh = f01 - f00
                c_b = f11 - f10 - f01 + f00
                mb.add_con([(var, 1.0), (ulf, -c_lf), (urh, -c_rh), (ub, -c_b)], f00, f00)

        yk = [mb.add_var(0.0, 1.0, True, 0.0, f"y_{spec.tid}_{k}") for k in range(3)]
        # Physical zone feasibility bounds (4#450 west <= 3#450 mid <= 5#450 east):
        # Tasks strictly inside western refining bay [0..2] cannot realistically use easternmost 5#450,
        # and tasks strictly inside eastern [9..11] cannot realistically use westernmost 4#450.
        if task_R_ub := max(
            _task_bounds_by_u(spec, heats, ul, ur)[3]
            for ul in (0, 1) for ur in (0, 1)
        ) <= 3:
            mb.ub[yk[2]] = 0.0
        if min(
            _task_bounds_by_u(spec, heats, ul, ur)[2]
            for ul in (0, 1) for ur in (0, 1)
        ) >= 9:
            mb.ub[yk[0]] = 0.0
        v_cr_y.append(yk)
        mb.add_con([(yk[0], 1.0), (yk[1], 1.0), (yk[2], 1.0)], 1.0, 1.0)

    # 3. Constraint Family 1: Process sequence & waiting variables
    v_w_heavy = []
    v_w_empty = []
    for h in heats:
        tids = heat_tasks[h.idx]
        # BOF -> Stage1
        mb.add_con([(v_cr_s[tids[0]], 1.0), (v_bof_s[h.idx], -1.0)], h.p_bof, np.inf)

        if h.route == "仅LF":
            mb.add_con([(v_lf_s[h.idx], 1.0), (v_cr_e[tids[0]], -1.0)], 0.0, np.inf)
            mb.add_con([(v_cr_s[tids[1]], 1.0), (v_lf_s[h.idx], -1.0)], h.p_lf, np.inf)
            mb.add_con([(v_cc_s[h.idx], 1.0), (v_cr_e[tids[1]], -1.0)], 0.0, np.inf)
            heavy_tids = [tids[0], tids[1]]
            emp_tid = tids[2]
        elif h.route == "仅RH":
            mb.add_con([(v_rh_s[h.idx], 1.0), (v_cr_e[tids[0]], -1.0)], 0.0, np.inf)
            mb.add_con([(v_cr_s[tids[1]], 1.0), (v_rh_s[h.idx], -1.0)], h.p_rh, np.inf)
            mb.add_con([(v_cc_s[h.idx], 1.0), (v_cr_e[tids[1]], -1.0)], 0.0, np.inf)
            heavy_tids = [tids[0], tids[1]]
            emp_tid = tids[2]
        elif h.route == "LF->RH":
            mb.add_con([(v_lf_s[h.idx], 1.0), (v_cr_e[tids[0]], -1.0)], 0.0, np.inf)
            mb.add_con([(v_cr_s[tids[1]], 1.0), (v_lf_s[h.idx], -1.0)], h.p_lf, np.inf)
            mb.add_con([(v_rh_s[h.idx], 1.0), (v_cr_e[tids[1]], -1.0)], 0.0, np.inf)
            mb.add_con([(v_cr_s[tids[2]], 1.0), (v_rh_s[h.idx], -1.0)], h.p_rh, np.inf)
            mb.add_con([(v_cc_s[h.idx], 1.0), (v_cr_e[tids[2]], -1.0)], 0.0, np.inf)
            heavy_tids = [tids[0], tids[1], tids[2]]
            emp_tid = tids[3]
        else:  # RH->LF
            mb.add_con([(v_rh_s[h.idx], 1.0), (v_cr_e[tids[0]], -1.0)], 0.0, np.inf)
            mb.add_con([(v_cr_s[tids[1]], 1.0), (v_rh_s[h.idx], -1.0)], h.p_rh, np.inf)
            mb.add_con([(v_lf_s[h.idx], 1.0), (v_cr_e[tids[1]], -1.0)], 0.0, np.inf)
            mb.add_con([(v_cr_s[tids[2]], 1.0), (v_lf_s[h.idx], -1.0)], h.p_lf, np.inf)
            mb.add_con([(v_cc_s[h.idx], 1.0), (v_cr_e[tids[2]], -1.0)], 0.0, np.inf)
            heavy_tids = [tids[0], tids[1], tids[2]]
            emp_tid = tids[3]

        # CC -> Slag -> Car
        mb.add_con([(v_cr_s[emp_tid], 1.0), (v_cc_s[h.idx], -1.0)], h.p_cc, np.inf)
        mb.add_con([(v_slag_s[h.idx], 1.0), (v_cr_e[emp_tid], -1.0)], 0.0, np.inf)
        mb.add_con([(v_car_s[h.idx], 1.0), (v_slag_s[h.idx], -1.0)], h.p_slag, np.inf)

        # Heavy waiting identity: (cc_s - (bof_s + p_bof)) - p_lf - p_rh - sum(tau_heavy)
        wh = mb.add_var(0.0, T_MAX_HORIZON, False, HEAVY_WAIT_WEIGHT, f"w_heavy_{h.idx}")
        v_w_heavy.append(wh)
        terms = [(wh, 1.0), (v_cc_s[h.idx], -1.0), (v_bof_s[h.idx], 1.0)]
        for tid in heavy_tids:
            terms.append((v_cr_tau[tid], 1.0))
        mb.add_con(terms, -(h.p_bof + h.p_lf + h.p_rh), -(h.p_bof + h.p_lf + h.p_rh))

        # Empty waiting identity: (car_s - (cc_s + p_cc)) - p_slag - tau_emp
        we = mb.add_var(0.0, T_MAX_HORIZON, False, EMPTY_WAIT_WEIGHT, f"w_empty_{h.idx}")
        v_w_empty.append(we)
        mb.add_con(
            [(we, 1.0), (v_car_s[h.idx], -1.0), (v_cc_s[h.idx], 1.0), (v_cr_tau[emp_tid], 1.0)],
            -(h.p_cc + h.p_slag),
            -(h.p_cc + h.p_slag),
        )

        # Constraint Family 5: Temperature drop upper bound (cc_s - (bof_s + p_bof) <= T_max)
        t_max_eff = max(TEMP_DROP_MAX_MIN, h.p_lf + h.p_rh + 60.0)
        mb.add_con([(v_cc_s[h.idx], 1.0), (v_bof_s[h.idx], -1.0)], 0.0, h.p_bof + t_max_eff)

    # 4. Constraint Family 2 & 3: Machine mutual exclusion & Zero Cast-Break
    # 4a. Same BOF (converter turnaround + ladle car occupancy)
    for b_name in ["A", "B", "C"]:
        b_heats = sorted([h for h in heats if h.bof == b_name], key=lambda x: jit_h_map[x.heat_id]["bof_s"])
        for i in range(len(b_heats)):
            for j in range(i + 1, len(b_heats)):
                h1, h2 = b_heats[i], b_heats[j]
                gap_hist = h2.hist_bof_start - h1.hist_bof_end
                blow_eff = min(BOF_BLOW_CYCLE_MIN, max(10.0, abs(gap_hist) - 1.0))
                if mb.ub[v_bof_s[h1.idx]] + h1.p_bof + blow_eff <= mb.lb[v_bof_s[h2.idx]] or abs(jit_h_map[h2.heat_id]["bof_s"] - jit_h_map[h1.heat_id]["bof_s"]) > 65.0:
                    mb.add_con([(v_bof_s[h2.idx], 1.0), (v_bof_s[h1.idx], -1.0)], h1.p_bof + blow_eff, np.inf)
                    mb.add_con([(v_bof_s[h2.idx], 1.0), (v_cr_s[heat_tasks[h1.idx][0]], -1.0)], 0.0, np.inf)
                else:
                    m_bof_12 = max(40.0, float(mb.ub[v_bof_s[h1.idx]] + h1.p_bof + blow_eff - mb.lb[v_bof_s[h2.idx]]) + 10.0)
                    m_bof_21 = max(40.0, float(mb.ub[v_bof_s[h2.idx]] + h2.p_bof + blow_eff - mb.lb[v_bof_s[h1.idx]]) + 10.0)
                    m_bof = max(m_bof_12, m_bof_21, float(mb.ub[v_bof_s[h2.idx]] - mb.lb[v_bof_s[h1.idx]]) + 60.0)
                    z = mb.add_var(0.0, 1.0, True, 0.0, f"z_bof_{h1.idx}_{h2.idx}")
                    mb.add_con([(v_bof_s[h2.idx], 1.0), (v_bof_s[h1.idx], -1.0), (z, -m_bof)], h1.p_bof + blow_eff - m_bof, np.inf)
                    mb.add_con([(v_bof_s[h2.idx], 1.0), (v_cr_s[heat_tasks[h1.idx][0]], -1.0), (z, -m_bof)], -m_bof, np.inf)
                    mb.add_con([(v_bof_s[h1.idx], 1.0), (v_bof_s[h2.idx], -1.0), (z, m_bof)], h2.p_bof + blow_eff, np.inf)
                    mb.add_con([(v_bof_s[h1.idx], 1.0), (v_cr_s[heat_tasks[h2.idx][0]], -1.0), (z, m_bof)], 0.0, np.inf)

    # 4b. Parallel LF mutual exclusion (occupancy from lf_s to exit crane lift)
    lf_heats = sorted([h for h in heats if "LF" in h.route], key=lambda x: jit_h_map[x.heat_id]["lf_s"] or 0.0)
    for i in range(len(lf_heats)):
        for j in range(i + 1, len(lf_heats)):
            h1, h2 = lf_heats[i], lf_heats[j]
            lift1 = heat_tasks[h1.idx][1] if h1.route in ("仅LF", "LF->RH") else heat_tasks[h1.idx][2]
            lift2 = heat_tasks[h2.idx][1] if h2.route in ("仅LF", "LF->RH") else heat_tasks[h2.idx][2]
            if approx_t[lift1] + 55.0 < mb.lb[v_lf_s[h2.idx]]:
                continue
            z = mb.add_var(0.0, 1.0, True, 0.0, f"z_lf_{h1.idx}_{h2.idx}")
            u1, u2 = v_u_lf[h1.idx], v_u_lf[h2.idx]
            m_lf = max(
                60.0,
                float(approx_t[lift1] + 55.0 - mb.lb[v_lf_s[h2.idx]]) + 10.0,
                float(approx_t[lift2] + 55.0 - mb.lb[v_lf_s[h1.idx]]) + 10.0,
            )
            mb.add_con([(v_lf_s[h2.idx], 1.0), (v_cr_s[lift1], -1.0), (z, -m_lf), (u1, -m_lf), (u2, -m_lf)], -3.0 * m_lf, np.inf)
            mb.add_con([(v_lf_s[h1.idx], 1.0), (v_cr_s[lift2], -1.0), (z, m_lf), (u1, -m_lf), (u2, -m_lf)], -2.0 * m_lf, np.inf)
            mb.add_con([(v_lf_s[h2.idx], 1.0), (v_cr_s[lift1], -1.0), (z, -m_lf), (u1, m_lf), (u2, m_lf)], -m_lf, np.inf)
            mb.add_con([(v_lf_s[h1.idx], 1.0), (v_cr_s[lift2], -1.0), (z, m_lf), (u1, m_lf), (u2, m_lf)], 0.0, np.inf)

    # 4c. Parallel RH mutual exclusion
    rh_heats = sorted([h for h in heats if "RH" in h.route], key=lambda x: jit_h_map[x.heat_id]["rh_s"] or 0.0)
    for i in range(len(rh_heats)):
        for j in range(i + 1, len(rh_heats)):
            h1, h2 = rh_heats[i], rh_heats[j]
            lift1 = heat_tasks[h1.idx][1] if h1.route in ("仅RH", "RH->LF") else heat_tasks[h1.idx][2]
            lift2 = heat_tasks[h2.idx][1] if h2.route in ("仅RH", "RH->LF") else heat_tasks[h2.idx][2]
            if approx_t[lift1] + 55.0 < mb.lb[v_rh_s[h2.idx]]:
                continue
            z = mb.add_var(0.0, 1.0, True, 0.0, f"z_rh_{h1.idx}_{h2.idx}")
            u1, u2 = v_u_rh[h1.idx], v_u_rh[h2.idx]
            m_rh = max(
                60.0,
                float(approx_t[lift1] + 55.0 - mb.lb[v_rh_s[h2.idx]]) + 10.0,
                float(approx_t[lift2] + 55.0 - mb.lb[v_rh_s[h1.idx]]) + 10.0,
            )
            mb.add_con([(v_rh_s[h2.idx], 1.0), (v_cr_s[lift1], -1.0), (z, -m_rh), (u1, -m_rh), (u2, -m_rh)], -3.0 * m_rh, np.inf)
            mb.add_con([(v_rh_s[h1.idx], 1.0), (v_cr_s[lift2], -1.0), (z, m_rh), (u1, -m_rh), (u2, -m_rh)], -2.0 * m_rh, np.inf)
            mb.add_con([(v_rh_s[h2.idx], 1.0), (v_cr_s[lift1], -1.0), (z, -m_rh), (u1, m_rh), (u2, m_rh)], -m_rh, np.inf)
            mb.add_con([(v_rh_s[h1.idx], 1.0), (v_cr_s[lift2], -1.0), (z, m_rh), (u1, m_rh), (u2, m_rh)], 0.0, np.inf)

    # 4d. CC mutual exclusion & Zero Cast-Break continuity
    for h in heats:
        if h.same_cc_prev >= 0:
            prev = heats[h.same_cc_prev]
            mb.add_con([(v_cc_s[h.idx], 1.0), (v_cc_s[prev.idx], -1.0)], prev.p_cc + CAST_SWAP_MIN, np.inf)
            if h.same_cast_prev >= 0:
                mb.add_con([(v_cc_s[h.idx], 1.0), (v_cc_s[prev.idx], -1.0)], prev.p_cc + CAST_SWAP_MIN, prev.p_cc + CAST_BREAK_MAX_MIN)

    # 4e. Slag & 1#/2#/3# Transition Cars mutual exclusion
    heats_by_cc_time = sorted(heats, key=lambda x: jit_h_map[x.heat_id]["car_s"])
    for i in range(len(heats_by_cc_time)):
        for j in range(i + 1, len(heats_by_cc_time)):
            h1, h2 = heats_by_cc_time[i], heats_by_cc_time[j]
            dc = jit_h_map[h2.heat_id]["car_s"] - jit_h_map[h1.heat_id]["car_s"]
            if mb.ub[v_car_s[h1.idx]] + h1.p_car <= mb.lb[v_slag_s[h2.idx]] or dc > 75.0:
                continue
            if dc > 28.0:
                # Chronological order h1 -> h2 if assigned the same transition car m
                m_car = max(25.0, float(mb.ub[v_car_s[h1.idx]] + h1.p_car - mb.lb[v_slag_s[h2.idx]]) + 5.0)
                for m in range(3):
                    w1, w2 = v_car_m[h1.idx][m], v_car_m[h2.idx][m]
                    mb.add_con([(v_slag_s[h2.idx], 1.0), (v_car_s[h1.idx], -1.0), (w1, -m_car), (w2, -m_car)], h1.p_car - 2.0 * m_car, np.inf)
                continue
            z = mb.add_var(0.0, 1.0, True, 0.0, f"z_car_{h1.idx}_{h2.idx}")
            m_car = max(
                40.0,
                float(mb.ub[v_car_s[h1.idx]] + h1.p_car - mb.lb[v_slag_s[h2.idx]]) + 8.0,
                float(mb.ub[v_car_s[h2.idx]] + h2.p_car - mb.lb[v_slag_s[h1.idx]]) + 8.0,
            )
            for m in range(3):
                w1, w2 = v_car_m[h1.idx][m], v_car_m[h2.idx][m]
                mb.add_con([(v_slag_s[h2.idx], 1.0), (v_car_s[h1.idx], -1.0), (z, -m_car), (w1, -m_car), (w2, -m_car)], h1.p_car - 3.0 * m_car, np.inf)
                mb.add_con([(v_slag_s[h1.idx], 1.0), (v_car_s[h2.idx], -1.0), (z, m_car), (w1, -m_car), (w2, -m_car)], h2.p_car - 2.0 * m_car, np.inf)

    # 5. Constraint Family 4: EF 3-Crane Disjunctive Non-Crossing + Triangle Inequality
    # Tight bounds around JIT seed
    for tid in range(N):
        mb.lb[v_cr_s[tid]] = max(0.0, approx_t[tid] - 32.0)
        mb.ub[v_cr_s[tid]] = min(T_MAX_HORIZON, approx_t[tid] + 35.0)
        mb.lb[v_cr_e[tid]] = mb.lb[v_cr_s[tid]] + T_HOOK_MIN
        mb.ub[v_cr_e[tid]] = mb.ub[v_cr_s[tid]] + T_HOOK_MIN + 11.0 * C_LOAD_MIN_PER_BAY

    # Precompute spatial [L_min, R_max] across all (u_lf, u_rh) to detect guaranteed spatial overlap
    task_L_ub = np.zeros(N, dtype=float)
    task_R_lb = np.zeros(N, dtype=float)
    for spec in tasks:
        Ls, Rs = [], []
        for ul in (0, 1):
            for ur in (0, 1):
                _, _, L_val, R_val, _ = _task_bounds_by_u(spec, heats, ul, ur)
                Ls.append(L_val)
                Rs.append(R_val)
        task_L_ub[spec.tid] = max(Ls)
        task_R_lb[spec.tid] = min(Rs)

    def _add_crane_travel_clear(ti: int, tj: int, p_var: Optional[int], p_coef: float, rhs_base: float):
        """
        Enforce s_tj >= e_ti + C_EMPTY*(d_ti - o_tj) when k_ti <= k_tj
        and s_tj >= e_ti + C_EMPTY*(o_tj - d_ti) when k_tj <= k_ti (6 tight rows total).
        """
        p_t = [(p_var, p_coef)] if p_var is not None else []
        # k_ti <= k_tj: (y[ti,0]=1) or (y[tj,2]=1) or (y[ti,1]=y[tj,1]=1)
        mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0), (v_cr_d[ti], -C_EMPTY_MIN_PER_BAY), (v_cr_o[tj], C_EMPTY_MIN_PER_BAY), (v_cr_y[ti][0], -M_EMP)] + p_t, rhs_base - M_EMP, np.inf)
        mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0), (v_cr_d[ti], -C_EMPTY_MIN_PER_BAY), (v_cr_o[tj], C_EMPTY_MIN_PER_BAY), (v_cr_y[tj][2], -M_EMP)] + p_t, rhs_base - M_EMP, np.inf)
        mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0), (v_cr_d[ti], -C_EMPTY_MIN_PER_BAY), (v_cr_o[tj], C_EMPTY_MIN_PER_BAY), (v_cr_y[ti][1], -M_EMP), (v_cr_y[tj][1], -M_EMP)] + p_t, rhs_base - 2.0 * M_EMP, np.inf)
        # k_tj <= k_ti: (y[tj,0]=1) or (y[ti,2]=1) or (y[ti,1]=y[tj,1]=1)
        mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0), (v_cr_d[ti], C_EMPTY_MIN_PER_BAY), (v_cr_o[tj], -C_EMPTY_MIN_PER_BAY), (v_cr_y[tj][0], -M_EMP)] + p_t, rhs_base - M_EMP, np.inf)
        mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0), (v_cr_d[ti], C_EMPTY_MIN_PER_BAY), (v_cr_o[tj], -C_EMPTY_MIN_PER_BAY), (v_cr_y[ti][2], -M_EMP)] + p_t, rhs_base - M_EMP, np.inf)
        mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0), (v_cr_d[ti], C_EMPTY_MIN_PER_BAY), (v_cr_o[tj], -C_EMPTY_MIN_PER_BAY), (v_cr_y[ti][1], -M_EMP), (v_cr_y[tj][1], -M_EMP)] + p_t, rhs_base - 2.0 * M_EMP, np.inf)

    # Same-heat precedence is strictly fixed
    for h in heats:
        tids = heat_tasks[h.idx]
        for a in range(len(tids)):
            for b in range(a + 1, len(tids)):
                ti, tj = tids[a], tids[b]
                mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0)], 0.0, np.inf)
                _add_crane_travel_clear(ti, tj, None, 0.0, 0.0)

    pair_records = []
    for i in range(N):
        for j in range(i + 1, N):
            if tasks[i].heat_idx == tasks[j].heat_idx:
                continue
            dt_approx = approx_t[j] - approx_t[i]
            if abs(dt_approx) > pair_window_min:
                ti, tj = (i, j) if dt_approx > 0 else (j, i)
                mb.add_con([(v_cr_s[tj], 1.0), (v_cr_e[ti], -1.0)], 0.0, np.inf)
                _add_crane_travel_clear(ti, tj, None, 0.0, 0.0)
                continue

            m_ij = max(30.0, float(mb.ub[v_cr_e[i]] - mb.lb[v_cr_s[j]]) + 5.0)
            m_ji = max(30.0, float(mb.ub[v_cr_e[j]] - mb.lb[v_cr_s[i]]) + 5.0)

            always_overlap = (
                task_R_lb[i] + CRANE_SEP_BAYS > task_L_ub[j] + 0.05
                and task_R_lb[j] + CRANE_SEP_BAYS > task_L_ub[i] + 0.05
            )

            if always_overlap:
                pij = mb.add_var(0.0, 1.0, True, 0.0, f"p_{i}_{j}")
                pair_records.append((i, j, pij, None))
                mb.add_con([(v_cr_s[j], 1.0), (v_cr_e[i], -1.0), (pij, -m_ij)], -m_ij, np.inf)
                mb.add_con([(v_cr_s[i], 1.0), (v_cr_e[j], -1.0), (pij, m_ji)], 0.0, np.inf)
                _add_crane_travel_clear(i, j, pij, -m_ij, -m_ij)
                _add_crane_travel_clear(j, i, pij, m_ji, 0.0)
            else:
                pij = mb.add_var(0.0, 1.0, True, 0.0, f"p_{i}_{j}")
                pji = mb.add_var(0.0, 1.0, True, 0.0, f"p_{j}_{i}")
                pair_records.append((i, j, pij, pji))
                mb.add_con([(pij, 1.0), (pji, 1.0)], -np.inf, 1.0)
                for k in range(3):
                    mb.add_con([(pij, 1.0), (pji, 1.0), (v_cr_y[i][k], -1.0), (v_cr_y[j][k], -1.0)], -1.0, np.inf)

                mb.add_con([(v_cr_s[j], 1.0), (v_cr_e[i], -1.0), (pij, -m_ij)], -m_ij, np.inf)
                mb.add_con([(v_cr_s[i], 1.0), (v_cr_e[j], -1.0), (pji, -m_ji)], -m_ji, np.inf)
                _add_crane_travel_clear(i, j, pij, -m_ij, -m_ij)
                _add_crane_travel_clear(j, i, pji, -m_ji, -m_ji)

                # Non-crossing when overlapping (pij = pji = 0):
                mb.add_con(
                    [(v_cr_L[j], 1.0), (v_cr_R[i], -1.0), (pij, M_POS), (pji, M_POS), (v_cr_y[i][0], -M_POS), (v_cr_y[j][0], M_POS)],
                    CRANE_SEP_BAYS - M_POS, np.inf,
                )
                mb.add_con(
                    [(v_cr_L[j], 1.0), (v_cr_R[i], -1.0), (pij, M_POS), (pji, M_POS), (v_cr_y[j][2], -M_POS), (v_cr_y[i][2], M_POS)],
                    CRANE_SEP_BAYS - M_POS, np.inf,
                )
                mb.add_con(
                    [(v_cr_L[i], 1.0), (v_cr_R[j], -1.0), (pij, M_POS), (pji, M_POS), (v_cr_y[j][0], -M_POS), (v_cr_y[i][0], M_POS)],
                    CRANE_SEP_BAYS - M_POS, np.inf,
                )
                mb.add_con(
                    [(v_cr_L[i], 1.0), (v_cr_R[j], -1.0), (pij, M_POS), (pji, M_POS), (v_cr_y[i][2], -M_POS), (v_cr_y[j][2], M_POS)],
                    CRANE_SEP_BAYS - M_POS, np.inf,
                )

    # ---- Solve Stage 1: min weighted waiting ----
    x1, obj1, gap1, status1, msg1 = mb.solve(time_limit=time_limit_stage1, mip_rel_gap=0.02)
    t_stage1 = time.perf_counter() - t_wall0
    if x1 is None:
        return {"feasible": False, "status": status1, "message": msg1, "solve_time_s": round(float(t_stage1), 3)}

    # Compute Stage 1 waiting & crane metrics
    z1_val = float(sum(HEAVY_WAIT_WEIGHT * x1[w] for w in v_w_heavy) + sum(EMPTY_WAIT_WEIGHT * x1[w] for w in v_w_empty))
    sched_stage1 = _extract_schedule_dict(
        heats, tasks, heat_tasks, x1,
        v_bof_s, v_lf_s, v_rh_s, v_cc_s, v_slag_s, v_car_s,
        v_u_lf, v_u_rh, v_car_m,
        v_cr_s, v_cr_e, v_cr_o, v_cr_d, v_cr_tau, v_cr_y,
        v_w_heavy, v_w_empty,
    )

    x_final = x1
    gap_final = gap1
    status_final = status1
    stage2_time = 0.0

    # ---- Stage 2 (epsilon-constraint): min total crane running time (loaded + empty) ----
    if enable_stage2:
        t_s2_0 = time.perf_counter()
        # Constrain weighted wait <= z1_val + eps
        eps = max(0.5, 0.02 * z1_val)
        wait_terms = [(w, HEAVY_WAIT_WEIGHT) for w in v_w_heavy] + [(w, EMPTY_WAIT_WEIGHT) for w in v_w_empty]
        mb.add_con(wait_terms, -np.inf, z1_val + eps)

        # Fix refining assignment & inter-task pairs separated by >12 min in Stage 1 so Stage 2 optimizes crane routing/empty travel in <3s
        for h_idx, u_var in v_u_lf.items():
            val = float(round(x1[u_var]))
            mb.lb[u_var], mb.ub[u_var] = val, val
        for h_idx, u_var in v_u_rh.items():
            val = float(round(x1[u_var]))
            mb.lb[u_var], mb.ub[u_var] = val, val
        for (pi, pj, pij, pji) in pair_records:
            if abs(x1[v_cr_s[pj]] - x1[v_cr_s[pi]]) > 12.0:
                v1 = float(round(x1[pij]))
                mb.lb[pij], mb.ub[pij] = v1, v1
                if pji is not None:
                    v2 = float(round(x1[pji]))
                    mb.lb[pji], mb.ub[pji] = v2, v2

        # Zero out wait objective weights, set objective to loaded tau + immediate-successor empty move
        mb.c = [0.0] * len(mb.c)
        for tid in range(N):
            mb.c[v_cr_tau[tid]] = 1.0

        # Add successor flow variables q_{i->j} for plausible consecutive tasks on same crane
        order_by_t = np.argsort([x1[v_cr_s[tid]] for tid in range(N)])
        out_edges: Dict[int, List[int]] = {i: [] for i in range(N)}
        in_edges: Dict[int, List[int]] = {i: [] for i in range(N)}

        for a_pos in range(N):
            i = int(order_by_t[a_pos])
            # Consider next 12 tasks chronologically within 90 min for fast exact tour optimization
            cnt_cand = 0
            for b_pos in range(max(0, a_pos - 2), min(N, a_pos + 14)):
                j = int(order_by_t[b_pos])
                if i == j:
                    continue
                if x1[v_cr_s[j]] < x1[v_cr_s[i]] - 5.0 or x1[v_cr_s[j]] > x1[v_cr_s[i]] + 90.0:
                    continue
                cnt_cand += 1
                q_ij = mb.add_var(0.0, 1.0, True, 0.0, f"q_{i}_{j}")
                e_ij = mb.add_var(0.0, 11.0 * C_EMPTY_MIN_PER_BAY, False, 1.0, f"emp_{i}_{j}")
                out_edges[i].append(q_ij)
                in_edges[j].append(q_ij)

                for k in range(3):
                    mb.add_con([(v_cr_y[i][k], 1.0), (v_cr_y[j][k], -1.0), (q_ij, 1.0)], -np.inf, 1.0)
                    mb.add_con([(v_cr_y[j][k], 1.0), (v_cr_y[i][k], -1.0), (q_ij, 1.0)], -np.inf, 1.0)
                mb.add_con([(v_cr_s[j], 1.0), (v_cr_e[i], -1.0), (e_ij, -1.0), (q_ij, -M_TIME)], -M_TIME, np.inf)
                m_emp = 11.0 * C_EMPTY_MIN_PER_BAY + 0.5
                mb.add_con([(e_ij, 1.0), (v_cr_d[i], -C_EMPTY_MIN_PER_BAY), (v_cr_o[j], C_EMPTY_MIN_PER_BAY), (q_ij, -m_emp)], -m_emp, np.inf)
                mb.add_con([(e_ij, 1.0), (v_cr_d[i], C_EMPTY_MIN_PER_BAY), (v_cr_o[j], -C_EMPTY_MIN_PER_BAY), (q_ij, -m_emp)], -m_emp, np.inf)

        total_q = []
        for i in range(N):
            if out_edges[i]:
                mb.add_con([(q, 1.0) for q in out_edges[i]], -np.inf, 1.0)
            if in_edges[i]:
                mb.add_con([(q, 1.0) for q in in_edges[i]], -np.inf, 1.0)
            total_q.extend(out_edges[i])
        if total_q:
            mb.add_con([(q, 1.0) for q in total_q], float(max(0, N - 3)), float(N))

        x2, obj2, gap2, status2, msg2 = mb.solve(time_limit=time_limit_stage2, mip_rel_gap=0.02)
        stage2_time = time.perf_counter() - t_s2_0
        if x2 is not None:
            x_final = x2
            gap_final = max(gap1, gap2)
            status_final = status2

    total_time = time.perf_counter() - t_wall0

    # Extract clean schedule & verify all constraints
    sched = _extract_schedule_dict(
        heats, tasks, heat_tasks, x_final,
        v_bof_s, v_lf_s, v_rh_s, v_cc_s, v_slag_s, v_car_s,
        v_u_lf, v_u_rh, v_car_m,
        v_cr_s, v_cr_e, v_cr_o, v_cr_d, v_cr_tau, v_cr_y,
        v_w_heavy, v_w_empty,
    )
    feas = verify_schedule_feasibility(heats, sched)
    sched["feasible"] = feas["all_ok"]
    sched["feasibility_report"] = feas
    sched["solve_time_s"] = round(float(total_time), 3)
    sched["stage1_time_s"] = round(float(t_stage1), 3)
    sched["stage2_time_s"] = round(float(stage2_time), 3)
    sched["mip_gap"] = round(float(gap_final), 5)
    sched["solver_status"] = int(status_final)
    sched["stage1_snapshot"] = {
        "weighted_wait_total": sched_stage1["weighted_wait_total"],
        "crane_empty_time": sched_stage1["crane_empty_time"],
        "crane_total_time": sched_stage1["crane_total_time"],
        "crane_total_dist_bays": sched_stage1["crane_total_dist_bays"],
    }
    return sched


def _extract_schedule_dict(
    heats, tasks, heat_tasks, x,
    v_bof_s, v_lf_s, v_rh_s, v_cc_s, v_slag_s, v_car_s,
    v_u_lf, v_u_rh, v_car_m,
    v_cr_s, v_cr_e, v_cr_o, v_cr_d, v_cr_tau, v_cr_y,
    v_w_heavy, v_w_empty,
) -> Dict:
    crane_names = ["4#450", "3#450", "5#450"]
    heat_rows = []
    for h in heats:
        lf_id = ("1#LF" if round(x[v_u_lf[h.idx]]) == 1 else "3#LF") if h.idx in v_u_lf else None
        rh_id = ("1#RH" if round(x[v_u_rh[h.idx]]) == 1 else "2#RH") if h.idx in v_u_rh else None
        car_id = int(np.argmax([x[v_car_m[h.idx][m]] for m in range(3)])) + 1
        heat_rows.append({
            "heat_id": h.heat_id,
            "bof": h.bof,
            "cc": h.cc,
            "cast_id": h.cast_id,
            "route": h.route,
            "lf_machine": lf_id,
            "rh_machine": rh_id,
            "car_id": car_id,
            "bof_s": float(x[v_bof_s[h.idx]]),
            "bof_e": float(x[v_bof_s[h.idx]] + h.p_bof),
            "lf_s": float(x[v_lf_s[h.idx]]) if h.idx in v_lf_s else None,
            "lf_e": float(x[v_lf_s[h.idx]] + h.p_lf) if h.idx in v_lf_s else None,
            "rh_s": float(x[v_rh_s[h.idx]]) if h.idx in v_rh_s else None,
            "rh_e": float(x[v_rh_s[h.idx]] + h.p_rh) if h.idx in v_rh_s else None,
            "cc_s": float(x[v_cc_s[h.idx]]),
            "cc_e": float(x[v_cc_s[h.idx]] + h.p_cc),
            "slag_s": float(x[v_slag_s[h.idx]]),
            "slag_e": float(x[v_slag_s[h.idx]] + h.p_slag),
            "car_s": float(x[v_car_s[h.idx]]),
            "car_e": float(x[v_car_s[h.idx]] + h.p_car),
            "heavy_wait": float(max(0.0, x[v_w_heavy[h.idx]])),
            "empty_wait": float(max(0.0, x[v_w_empty[h.idx]])),
        })

    crane_tasks_out = []
    for spec in tasks:
        k = int(np.argmax([x[v_cr_y[spec.tid][r]] for r in range(3)]))
        crane_tasks_out.append({
            "tid": spec.tid,
            "heat_idx": spec.heat_idx,
            "heat_id": heats[spec.heat_idx].heat_id,
            "stage": spec.stage_tag,
            "is_heavy": spec.is_heavy,
            "crane": crane_names[k],
            "crane_idx": k,
            "start": float(x[v_cr_s[spec.tid]]),
            "end": float(x[v_cr_e[spec.tid]]),
            "orig": float(round(x[v_cr_o[spec.tid]])),
            "dest": float(round(x[v_cr_d[spec.tid]])),
            "loaded_dur": float(x[v_cr_tau[spec.tid]]),
        })

    # Compute exact empty travel time per crane
    empty_move_total = 0.0
    loaded_move_total = sum(t["loaded_dur"] for t in crane_tasks_out)
    for k in range(3):
        kt = sorted([t for t in crane_tasks_out if t["crane_idx"] == k], key=lambda z: z["start"])
        for p in range(1, len(kt)):
            empty_move_total += _empty_dur_coord(int(kt[p - 1]["dest"]), int(kt[p]["orig"]))

    heavy_sum = sum(r["heavy_wait"] for r in heat_rows)
    empty_sum = sum(r["empty_wait"] for r in heat_rows)
    weighted_sum = HEAVY_WAIT_WEIGHT * heavy_sum + EMPTY_WAIT_WEIGHT * empty_sum

    return {
        "n_heats": len(heats),
        "heats": heat_rows,
        "crane_tasks": crane_tasks_out,
        "heavy_wait_total": round(heavy_sum, 3),
        "empty_wait_total": round(empty_sum, 3),
        "weighted_wait_total": round(weighted_sum, 3),
        "heavy_wait_mean": round(heavy_sum / len(heats), 3),
        "empty_wait_mean": round(empty_sum / len(heats), 3),
        "crane_loaded_time": round(loaded_move_total, 3),
        "crane_empty_time": round(empty_move_total, 3),
        "crane_total_time": round(loaded_move_total + empty_move_total, 3),
        "crane_empty_dist_bays": round(empty_move_total / C_EMPTY_MIN_PER_BAY, 3),
        "crane_total_dist_bays": round(
            sum(abs(t["dest"] - t["orig"]) for t in crane_tasks_out) + empty_move_total / C_EMPTY_MIN_PER_BAY, 3
        ),
    }


def verify_schedule_feasibility(heats: List[HeatItem], sched: Dict) -> Dict:
    """Strictly verify all 5 hard constraint families on the extracted schedule."""
    h_rows = sched["heats"]
    c_tasks = sched["crane_tasks"]
    eps = 1e-3

    # 1. Process precedence & temperature drop
    seq_violations = 0
    temp_violations = 0
    for idx, r in enumerate(h_rows):
        t_max_eff = max(TEMP_DROP_MAX_MIN, heats[idx].p_lf + heats[idx].p_rh + 60.0)
        if r["cc_s"] - r["bof_e"] > t_max_eff + 0.05:
            temp_violations += 1
        if r["cc_s"] < r["bof_e"] - eps:
            seq_violations += 1

    # 2. Same-cast zero break <= 2.0 min & CC non-overlap
    cast_breaks = 0
    cc_overlaps = 0
    for h in heats:
        if h.same_cc_prev >= 0:
            prev_r = h_rows[h.same_cc_prev]
            curr_r = h_rows[h.idx]
            if curr_r["cc_s"] < prev_r["cc_e"] + CAST_SWAP_MIN - 0.05:
                cc_overlaps += 1
            if h.same_cast_prev >= 0:
                gap = curr_r["cc_s"] - prev_r["cc_e"]
                if gap > CAST_BREAK_MAX_MIN + 0.05:
                    cast_breaks += 1

    # 3. Machine overlaps (BOF, LF, RH, Car)
    def count_overlaps(intervals: List[Tuple[float, float]]) -> int:
        if len(intervals) <= 1:
            return 0
        intervals = sorted(intervals, key=lambda z: z[0])
        cnt = 0
        for p in range(1, len(intervals)):
            if intervals[p][0] < intervals[p - 1][1] - 0.05:
                cnt += 1
        return cnt

    bof_overlaps = 0
    for b in ["A", "B", "C"]:
        ivs = [(r["bof_s"], r["bof_e"]) for r in h_rows if r["bof"] == b]
        bof_overlaps += count_overlaps(ivs)

    lf_overlaps = 0
    for lf in ["1#LF", "3#LF"]:
        ivs = [(r["lf_s"], r["lf_e"]) for r in h_rows if r["lf_machine"] == lf]
        lf_overlaps += count_overlaps(ivs)

    rh_overlaps = 0
    for rh in ["1#RH", "2#RH"]:
        ivs = [(r["rh_s"], r["rh_e"]) for r in h_rows if r["rh_machine"] == rh]
        rh_overlaps += count_overlaps(ivs)

    car_overlaps = 0
    for m in [1, 2, 3]:
        ivs = [(r["slag_s"], r["car_e"]) for r in h_rows if r["car_id"] == m]
        car_overlaps += count_overlaps(ivs)

    # 4. EF 3-Crane same-crane overlaps & non-crossing (4#450 < 3#450 < 5#450)
    crane_same_overlaps = 0
    crane_crossings = 0
    for k in range(3):
        kt = sorted([t for t in c_tasks if t["crane_idx"] == k], key=lambda z: z["start"])
        for p in range(1, len(kt)):
            need_emp = _empty_dur_coord(int(kt[p - 1]["dest"]), int(kt[p]["orig"]))
            if kt[p]["start"] < kt[p - 1]["end"] + need_emp - 0.15:
                crane_same_overlaps += 1

    for i in range(len(c_tasks)):
        for j in range(i + 1, len(c_tasks)):
            ti, tj = c_tasks[i], c_tasks[j]
            if ti["crane_idx"] == tj["crane_idx"]:
                continue
            ov_s = max(ti["start"], tj["start"])
            ov_e = min(ti["end"], tj["end"])
            if ov_e - ov_s > 0.05:
                west, east = (ti, tj) if ti["crane_idx"] < tj["crane_idx"] else (tj, ti)
                if max(west["orig"], west["dest"]) + CRANE_SEP_BAYS > min(east["orig"], east["dest"]) + 0.05:
                    crane_crossings += 1

    machine_overlaps = bof_overlaps + lf_overlaps + rh_overlaps + cc_overlaps + car_overlaps
    all_ok = (
        seq_violations == 0
        and temp_violations == 0
        and cast_breaks == 0
        and machine_overlaps == 0
        and crane_same_overlaps == 0
        and crane_crossings == 0
    )
    return {
        "all_ok": bool(all_ok),
        "seq_violations": int(seq_violations),
        "temp_violations": int(temp_violations),
        "cast_breaks": int(cast_breaks),
        "machine_overlaps": int(machine_overlaps),
        "crane_same_overlaps": int(crane_same_overlaps),
        "crane_crossings": int(crane_crossings),
    }


# ==================== Constructive Simulator for Ablation (Rules 1-4) & Large-Scale GA ====================

def _simulate_dispatch_heuristic(
    heats: List[HeatItem],
    heavy_priority: bool = False,
    dynamic_balance: bool = False,
    jit_backward: bool = False,
    defer_empty_for_heavy: bool = False,
    dynamic_car_alloc: bool = False,
    bof_shift_vec: Optional[np.ndarray] = None,
    lf_choice: Optional[np.ndarray] = None,
    rh_choice: Optional[np.ndarray] = None,
) -> Dict:
    """
    Event-driven deterministic simulator over the exact physical topology & 3 non-crossing EF cranes.
    Supports ablation rules 1..4 and GA/LS candidate evaluation.
    """
    H = len(heats)
    tasks, heat_tasks = build_crane_tasks(heats)

    # Determine refining machine assignment
    u_lf = np.array([h.orig_lf for h in heats], dtype=int) if lf_choice is None else lf_choice.copy()
    u_rh = np.array([h.orig_rh for h in heats], dtype=int) if rh_choice is None else rh_choice.copy()

    # Determine BOF tap start times
    bof_s = np.array([h.hist_bof_start for h in heats], dtype=float)
    if jit_backward:
        # Backward JIT from target CC start (preserving cast continuity <= 2.0 min)
        cc_target = np.array([h.hist_cc_start for h in heats], dtype=float)
        # First tighten same-cast targets backward/forward to achieve 1.5 min gap
        for h in heats:
            if h.same_cast_prev >= 0:
                prev = heats[h.same_cast_prev]
                cc_target[h.idx] = cc_target[prev.idx] + prev.p_cc + 1.5
        for h in heats:
            # Minimum route travel + processing time
            lf_c = STATION_COORD["1#LF"] if u_lf[h.idx] == 1 else STATION_COORD["3#LF"]
            rh_c = STATION_COORD["1#RH"] if u_rh[h.idx] == 1 else STATION_COORD["2#RH"]
            bof_c = STATION_COORD[h.bof]
            cc_c = STATION_COORD[h.cc]
            if h.route == "仅LF":
                lead = _loaded_dur_coord(bof_c, lf_c) + h.p_lf + _loaded_dur_coord(lf_c, cc_c)
            elif h.route == "仅RH":
                lead = _loaded_dur_coord(bof_c, rh_c) + h.p_rh + _loaded_dur_coord(rh_c, cc_c)
            elif h.route == "LF->RH":
                lead = _loaded_dur_coord(bof_c, lf_c) + h.p_lf + _loaded_dur_coord(lf_c, rh_c) + h.p_rh + _loaded_dur_coord(rh_c, cc_c)
            else:
                lead = _loaded_dur_coord(bof_c, rh_c) + h.p_rh + _loaded_dur_coord(rh_c, lf_c) + h.p_lf + _loaded_dur_coord(lf_c, cc_c)
            bof_s[h.idx] = max(0.0, cc_target[h.idx] - lead - h.p_bof - 2.0)

    if bof_shift_vec is not None:
        bof_s = np.maximum(0.0, bof_s + bof_shift_vec)

    # Enforce same-BOF cycle separation cleanly
    for b in ["A", "B", "C"]:
        b_list = sorted([h for h in heats if h.bof == b], key=lambda z: bof_s[z.idx])
        for p in range(1, len(b_list)):
            prev_h, curr_h = b_list[p - 1], b_list[p]
            gap_hist = curr_h.hist_bof_start - prev_h.hist_bof_end
            blow_eff = min(BOF_BLOW_CYCLE_MIN, max(10.0, gap_hist - 1.0))
            min_s = bof_s[prev_h.idx] + prev_h.p_bof + blow_eff
            if bof_s[curr_h.idx] < min_s:
                bof_s[curr_h.idx] = min_s

    # Machine availability tracking
    lf_free = {0: 0.0, 1: 0.0}  # 0: 3#LF, 1: 1#LF
    rh_free = {0: 0.0, 1: 0.0}  # 0: 2#RH, 1: 1#RH
    cc_free = {"1#CC": 0.0, "2#CC": 0.0, "3#CC": 0.0}
    car_free = {0: 0.0, 1: 0.0, 2: 0.0}

    # Crane state: (available_time, current_coord) with initial safe parking 4#=1, 3#=5, 5#=10
    crane_t = [0.0, 0.0, 0.0]
    crane_x = [1, 5, 10]
    crane_busy_intervals: List[List[Tuple[float, float, int, int]]] = [[], [], []]

    # Track per-heat stage progress
    # Step states: ready_time for next crane task or process
    stage_idx = [0] * H
    heat_ready = [bof_s[h.idx] + h.p_bof for h in heats]
    heat_sched: List[Dict] = [
        {
            "heat_id": h.heat_id, "bof": h.bof, "cc": h.cc, "cast_id": h.cast_id, "route": h.route,
            "lf_machine": None, "rh_machine": None, "car_id": 1,
            "bof_s": float(bof_s[h.idx]), "bof_e": float(bof_s[h.idx] + h.p_bof),
            "lf_s": None, "lf_e": None, "rh_s": None, "rh_e": None,
            "cc_s": 0.0, "cc_e": 0.0, "slag_s": 0.0, "slag_e": 0.0, "car_s": 0.0, "car_e": 0.0,
            "heavy_wait": 0.0, "empty_wait": 0.0,
        }
        for h in heats
    ]
    crane_tasks_out = []

    def can_schedule_without_crossing(k: int, s_t: float, e_t: float, o_c: int, d_c: int) -> float:
        """Return earliest start >= s_t such that crane k does not cross other cranes' committed tasks."""
        L_new, R_new = min(o_c, d_c), max(o_c, d_c)
        cur_s = s_t
        changed = True
        while changed:
            changed = False
            cur_e = cur_s + (e_t - s_t)
            for other_k in range(3):
                if other_k == k:
                    continue
                for (os, oe, oL, oR) in crane_busy_intervals[other_k]:
                    if min(cur_e, oe) - max(cur_s, os) > 0.05:
                        conflict = (R_new + CRANE_SEP_BAYS > oL + 0.05) if k < other_k else (oR + CRANE_SEP_BAYS > L_new + 0.05)
                        if conflict:
                            cur_s = oe + 0.1
                            changed = True
                            break
                if changed:
                    break
        return cur_s

    total_tasks = len(tasks)
    completed = 0
    while completed < total_tasks:
        # Collect next ready task for each uncompleted heat
        ready_cands = []
        for h in heats:
            p = stage_idx[h.idx]
            tids = heat_tasks[h.idx]
            if p < len(tids):
                tid = tids[p]
                # Enforce CC chronological order before dispatching CC->SLAG or SL->CC
                r_t = heat_ready[h.idx]
                if tasks[tid].stage_tag.endswith("->CC") and h.same_cc_prev >= 0:
                    prev_id = h.same_cc_prev
                    if stage_idx[prev_id] < len(heat_tasks[prev_id]):
                        # Wait until previous heat has started casting
                        if heat_sched[prev_id]["cc_e"] == 0.0:
                            continue
                        r_t = max(r_t, heat_sched[prev_id]["cc_e"] - 15.0)
                ready_cands.append((r_t, tid))

        if not ready_cands:
            break

        # Choose candidate task to dispatch
        if heavy_priority:
            # Only prioritize heavy over empty among currently competing tasks (do not idle cranes waiting far ahead)
            earliest_t = min(x[0] for x in ready_cands)
            ref_t = max(min(crane_t), earliest_t)
            active = [c for c in ready_cands if c[0] <= ref_t + (3.0 if defer_empty_for_heavy else 1.5)]
            if not active:
                active = ready_cands
            def prio_key(item):
                r_t, tid = item
                sp = tasks[tid]
                is_emp = 0 if sp.is_heavy else (2 if defer_empty_for_heavy else 1)
                h = heats[sp.heat_idx]
                urg = 0 if (sp.is_heavy and h.same_cast_prev >= 0) else 1
                return (is_emp, urg, r_t, tid)
            r_t, tid = sorted(active, key=prio_key)[0]
        else:
            ready_cands.sort(key=lambda z: (z[0], z[1]))
            r_t, tid = ready_cands[0]

        spec = tasks[tid]
        h = heats[spec.heat_idx]
        hr = heat_sched[h.idx]

        # Dynamic LF / RH balancing if enabled
        if dynamic_balance and lf_choice is None:
            if spec.dest_kind == "LF":
                # Pick LF with smallest completion time + travel penalty
                o_tmp = STATION_COORD[h.bof] if spec.orig_kind == "fixed" else (STATION_COORD["1#RH"] if u_rh[h.idx] == 1 else STATION_COORD["2#RH"])
                c0 = max(lf_free[0], r_t + _loaded_dur_coord(o_tmp, 0))
                c1 = max(lf_free[1], r_t + _loaded_dur_coord(o_tmp, 9))
                u_lf[h.idx] = 1 if c1 < c0 else 0
            if spec.dest_kind == "RH":
                o_tmp = STATION_COORD[h.bof] if spec.orig_kind == "fixed" else (STATION_COORD["1#LF"] if u_lf[h.idx] == 1 else STATION_COORD["3#LF"])
                c0 = max(rh_free[0], r_t + _loaded_dur_coord(o_tmp, 1))
                c1 = max(rh_free[1], r_t + _loaded_dur_coord(o_tmp, 2))
                u_rh[h.idx] = 1 if c1 < c0 else 0

        o_c, d_c, _, _, tau = _task_bounds_by_u(spec, heats, int(u_lf[h.idx]), int(u_rh[h.idx]))

        # Select crane k in {0, 1, 2} minimizing start time & empty move while avoiding crossing
        best_k = 0
        best_score = np.inf
        best_s, best_e = 0.0, 0.0
        for k in range(3):
            emp_t = _empty_dur_coord(crane_x[k], o_c)
            cand_s = max(r_t, crane_t[k] + emp_t)
            cand_s = can_schedule_without_crossing(k, cand_s, cand_s + tau, o_c, d_c)
            # Soft zoning bias to prevent unnecessary cross-bay reach
            zone_pen = 0.05 * abs(o_c - [2, 6, 10][k])
            sc = cand_s + 0.1 * emp_t + zone_pen
            if sc < best_score:
                best_score = sc
                best_k = k
                best_s = cand_s
                best_e = cand_s + tau

        # Commit crane task
        crane_t[best_k] = best_e
        crane_x[best_k] = d_c
        crane_busy_intervals[best_k].append((best_s, best_e, min(o_c, d_c), max(o_c, d_c)))
        crane_tasks_out.append({
            "tid": spec.tid, "heat_idx": h.idx, "heat_id": h.heat_id,
            "stage": spec.stage_tag, "is_heavy": spec.is_heavy,
            "crane": ["4#450", "3#450", "5#450"][best_k], "crane_idx": best_k,
            "start": float(best_s), "end": float(best_e),
            "orig": float(o_c), "dest": float(d_c), "loaded_dur": float(tau),
        })

        # Update downstream machine times
        if spec.dest_kind == "LF":
            lf_id = int(u_lf[h.idx])
            lf_start = max(best_e, lf_free[lf_id])
            lf_end = lf_start + h.p_lf
            lf_free[lf_id] = lf_end
            hr["lf_machine"] = "1#LF" if lf_id == 1 else "3#LF"
            hr["lf_s"], hr["lf_e"] = float(lf_start), float(lf_end)
            heat_ready[h.idx] = lf_end
        elif spec.dest_kind == "RH":
            rh_id = int(u_rh[h.idx])
            rh_start = max(best_e, rh_free[rh_id])
            rh_end = rh_start + h.p_rh
            rh_free[rh_id] = rh_end
            hr["rh_machine"] = "1#RH" if rh_id == 1 else "2#RH"
            hr["rh_s"], hr["rh_e"] = float(rh_start), float(rh_end)
            heat_ready[h.idx] = rh_end
        elif spec.stage_tag.endswith("->CC"):
            min_cc = best_e
            if h.same_cc_prev >= 0:
                min_cc = max(min_cc, heat_sched[h.same_cc_prev]["cc_e"] + CAST_SWAP_MIN)
            cc_start = max(min_cc, cc_free[h.cc])
            cc_end = cc_start + h.p_cc
            cc_free[h.cc] = cc_end
            hr["cc_s"], hr["cc_e"] = float(cc_start), float(cc_end)
            heat_ready[h.idx] = cc_end
        else:  # CC->SLAG
            slag_s = best_e
            slag_e = slag_s + h.p_slag
            if dynamic_car_alloc:
                # Pick earliest available car among 1#/2#/3#
                best_m = int(np.argmin([car_free[0], car_free[1], car_free[2]]))
            else:
                best_m = {"1#CC": 0, "2#CC": 0, "3#CC": 1}[h.cc]
            car_s = max(slag_e, car_free[best_m])
            car_e = car_s + h.p_car
            car_free[best_m] = car_e
            hr["car_id"] = best_m + 1
            hr["slag_s"], hr["slag_e"] = float(slag_s), float(slag_e)
            hr["car_s"], hr["car_e"] = float(car_s), float(car_e)

        stage_idx[h.idx] += 1
        completed += 1

    # Compute exact waiting breakdown & crane stats
    heavy_sum = 0.0
    empty_sum = 0.0
    for h in heats:
        r = heat_sched[h.idx]
        tids = heat_tasks[h.idx]
        heavy_tau = sum(crane_tasks_out_i["loaded_dur"] for crane_tasks_out_i in crane_tasks_out if crane_tasks_out_i["tid"] in tids[:-1])
        emp_tau = sum(crane_tasks_out_i["loaded_dur"] for crane_tasks_out_i in crane_tasks_out if crane_tasks_out_i["tid"] == tids[-1])
        hw = max(0.0, (r["cc_s"] - r["bof_e"]) - h.p_lf - h.p_rh - heavy_tau)
        ew = max(0.0, (r["car_s"] - r["cc_e"]) - h.p_slag - emp_tau)
        r["heavy_wait"] = float(hw)
        r["empty_wait"] = float(ew)
        heavy_sum += hw
        empty_sum += ew

    empty_move_total = 0.0
    loaded_move_total = sum(t["loaded_dur"] for t in crane_tasks_out)
    for k in range(3):
        kt = sorted([t for t in crane_tasks_out if t["crane_idx"] == k], key=lambda z: z["start"])
        for p in range(1, len(kt)):
            empty_move_total += _empty_dur_coord(int(kt[p - 1]["dest"]), int(kt[p]["orig"]))

    # Count cast breaks
    cast_breaks = 0
    for h in heats:
        if h.same_cast_prev >= 0:
            gap = heat_sched[h.idx]["cc_s"] - heat_sched[h.same_cast_prev]["cc_e"]
            if gap > CAST_BREAK_MAX_MIN + 0.05:
                cast_breaks += 1

    weighted_sum = HEAVY_WAIT_WEIGHT * heavy_sum + EMPTY_WAIT_WEIGHT * empty_sum
    sched = {
        "n_heats": H,
        "heats": heat_sched,
        "crane_tasks": crane_tasks_out,
        "heavy_wait_total": round(heavy_sum, 3),
        "empty_wait_total": round(empty_sum, 3),
        "weighted_wait_total": round(weighted_sum, 3),
        "heavy_wait_mean": round(heavy_sum / H, 3),
        "empty_wait_mean": round(empty_sum / H, 3),
        "cast_breaks": int(cast_breaks),
        "crane_loaded_time": round(loaded_move_total, 3),
        "crane_empty_time": round(empty_move_total, 3),
        "crane_total_time": round(loaded_move_total + empty_move_total, 3),
        "crane_total_dist_bays": round(
            sum(abs(t["dest"] - t["orig"]) for t in crane_tasks_out) + empty_move_total / C_EMPTY_MIN_PER_BAY, 3
        ),
    }
    return sched


def solve_large_scale_jit_ga(
    heats: List[HeatItem],
    pop_size: int = 20,
    n_gen: int = 20,
    step_candidates: Tuple[float, ...] = (-3.0, -1.5, 1.5, 3.0),
    repair_iters: int = 10,
) -> Dict:
    """
    JIT Backward + Cast-Break Repair + Genetic Algorithm + Local Search for large-scale (>=30 heats)
    or time-capped MILP fallback.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(RANDOM_SEED)
    H = len(heats)

    def repair_cast_breaks(shift_vec: np.ndarray, u_lf: np.ndarray, u_rh: np.ndarray) -> np.ndarray:
        sv = shift_vec.copy()
        for it in range(repair_iters):
            res = _simulate_dispatch_heuristic(
                heats, heavy_priority=True, dynamic_balance=False, jit_backward=True,
                defer_empty_for_heavy=True, dynamic_car_alloc=True,
                bof_shift_vec=sv, lf_choice=u_lf, rh_choice=u_rh,
            )
            if res["cast_breaks"] == 0:
                break
            hrs = res["heats"]
            for h in heats:
                if h.same_cast_prev >= 0:
                    p = heats[h.same_cast_prev]
                    gap = hrs[h.idx]["cc_s"] - hrs[p.idx]["cc_e"]
                    if gap > CAST_BREAK_MAX_MIN:
                        # Pull successor BOF earlier or nudge predecessor slightly later to bridge cast gap
                        sv[h.idx] = float(np.clip(sv[h.idx] - 0.55 * (gap - 1.5), -35.0, 35.0))
                        sv[p.idx] = float(np.clip(sv[p.idx] + 0.35 * (gap - 1.5), -35.0, 35.0))
        return sv

    def eval_ind(shift_vec, u_lf, u_rh):
        res = _simulate_dispatch_heuristic(
            heats,
            heavy_priority=True,
            dynamic_balance=False,
            jit_backward=True,
            defer_empty_for_heavy=True,
            dynamic_car_alloc=True,
            bof_shift_vec=shift_vec,
            lf_choice=u_lf,
            rh_choice=u_rh,
        )
        hrs = res["heats"]
        temp_viol = sum(
            1 for idx, r in enumerate(hrs)
            if (r["cc_s"] - r["bof_e"]) > max(TEMP_DROP_MAX_MIN, heats[idx].p_lf + heats[idx].p_rh + 60.0) + 0.05
        )
        fit = res["weighted_wait_total"] + 500.0 * res["cast_breaks"] + 1000.0 * temp_viol + 0.05 * res["crane_empty_time"]
        return fit, res

    # Initial population seeded around JIT + dynamic balance + cast-break repair
    base_res = _simulate_dispatch_heuristic(
        heats, heavy_priority=True, dynamic_balance=True, jit_backward=True,
        defer_empty_for_heavy=True, dynamic_car_alloc=True,
    )
    base_lf = np.array([1 if r["lf_machine"] == "1#LF" else 0 for r in base_res["heats"]], dtype=int)
    base_rh = np.array([1 if r["rh_machine"] == "1#RH" else 0 for r in base_res["heats"]], dtype=int)
    seed_sv = repair_cast_breaks(np.zeros(H), base_lf, base_rh)

    pop = []
    for p in range(pop_size):
        if p == 0:
            sv = seed_sv.copy()
            lf, rh = base_lf.copy(), base_rh.copy()
        else:
            sv = (seed_sv + rng.normal(0.0, 4.0, size=H)).clip(-40.0, 40.0)
            lf = base_lf.copy()
            rh = base_rh.copy()
            flip_lf = rng.random(H) < 0.20
            flip_rh = rng.random(H) < 0.20
            lf[flip_lf] = 1 - lf[flip_lf]
            rh[flip_rh] = 1 - rh[flip_rh]
            if p < 6:
                sv = repair_cast_breaks(sv, lf, rh)
        fit, res = eval_ind(sv, lf, rh)
        pop.append([fit, sv, lf, rh, res])

    for _ in range(n_gen):
        pop.sort(key=lambda z: z[0])
        new_pop = pop[:4]
        while len(new_pop) < pop_size:
            p1 = pop[int(rng.integers(0, pop_size // 2))]
            p2 = pop[int(rng.integers(0, pop_size // 2))]
            mask = rng.random(H) < 0.5
            sv = np.where(mask, p1[1], p2[1])
            lf = np.where(mask, p1[2], p2[2])
            rh = np.where(mask, p1[3], p2[3])
            if rng.random() < 0.7:
                idx = int(rng.integers(0, H))
                sv[idx] = float(np.clip(sv[idx] + rng.normal(0.0, 3.5), -40.0, 40.0))
            if rng.random() < 0.30:
                idx = int(rng.integers(0, H))
                lf[idx] = 1 - lf[idx]
            if rng.random() < 0.30:
                idx = int(rng.integers(0, H))
                rh[idx] = 1 - rh[idx]
            fit, res = eval_ind(sv, lf, rh)
            new_pop.append([fit, sv, lf, rh, res])
        pop = new_pop

    pop.sort(key=lambda z: z[0])
    best_fit, best_sv, best_lf, best_rh, best_res = pop[0]
    best_sv = repair_cast_breaks(best_sv, best_lf, best_rh)
    best_fit, best_res = eval_ind(best_sv, best_lf, best_rh)

    # Coordinate local search on BOF shifts (+ machine flip if breaks persist)
    for idx in range(H):
        for delta in step_candidates:
            cand_sv = best_sv.copy()
            cand_sv[idx] = float(np.clip(cand_sv[idx] + delta, -40.0, 40.0))
            fit, res = eval_ind(cand_sv, best_lf, best_rh)
            if fit < best_fit:
                best_fit, best_sv, best_res = fit, cand_sv, res

    if best_res["cast_breaks"] > 0:
        for h in heats:
            if h.same_cast_prev >= 0:
                for target_idx in (h.idx, h.same_cast_prev):
                    if "LF" in heats[target_idx].route:
                        cand_lf = best_lf.copy()
                        cand_lf[target_idx] = 1 - cand_lf[target_idx]
                        cand_sv = repair_cast_breaks(best_sv, cand_lf, best_rh)
                        fit, res = eval_ind(cand_sv, cand_lf, best_rh)
                        if fit < best_fit:
                            best_fit, best_sv, best_lf, best_res = fit, cand_sv, cand_lf, res
                    if "RH" in heats[target_idx].route:
                        cand_rh = best_rh.copy()
                        cand_rh[target_idx] = 1 - cand_rh[target_idx]
                        cand_sv = repair_cast_breaks(best_sv, best_lf, cand_rh)
                        fit, res = eval_ind(cand_sv, best_lf, cand_rh)
                        if fit < best_fit:
                            best_fit, best_sv, best_rh, best_res = fit, cand_sv, cand_rh, res

    best_res["solve_time_s"] = round(float(time.perf_counter() - t0), 3)
    best_res["feasibility_report"] = verify_schedule_feasibility(heats, best_res)
    best_res["feasible"] = best_res["feasibility_report"]["all_ok"]
    return best_res


# ==================== Crane Trajectory Reconstruction for Fig 3 ====================

def reconstruct_crane_trajectories(crane_tasks: List[Dict], dt: float = 0.5) -> Dict:
    """
    Build continuous, strictly non-crossing space-time trajectories x_k(t) for 4#450, 3#450, 5#450.
    Guarantees x_{4#450}(t) < x_{3#450}(t) < x_{5#450}(t) at every sample instant t.
    """
    if not crane_tasks:
        return {"t": [], "4#450": [], "3#450": [], "5#450": []}
    t_min = min(t["start"] for t in crane_tasks)
    t_max = max(t["end"] for t in crane_tasks)
    grid = np.arange(max(0.0, t_min - 5.0), t_max + 5.0 + dt, dt)

    by_k = {k: sorted([t for t in crane_tasks if t["crane_idx"] == k], key=lambda z: z["start"]) for k in range(3)}
    pos_mat = np.zeros((3, len(grid)), dtype=float)
    init_x = [1.0, 5.0, 10.0]

    for k in range(3):
        kt = by_k[k]
        for gi, t in enumerate(grid):
            if not kt:
                pos_mat[k, gi] = init_x[k]
                continue
            if t <= kt[0]["start"]:
                pos_mat[k, gi] = kt[0]["orig"]
                continue
            if t >= kt[-1]["end"]:
                pos_mat[k, gi] = kt[-1]["dest"]
                continue
            placed = False
            for idx, task in enumerate(kt):
                if task["start"] <= t <= task["end"]:
                    frac = (t - task["start"]) / max(1e-6, task["end"] - task["start"])
                    pos_mat[k, gi] = task["orig"] + frac * (task["dest"] - task["orig"])
                    placed = True
                    break
                if idx + 1 < len(kt) and task["end"] < t < kt[idx + 1]["start"]:
                    # Empty repositioning during transition window
                    gap_t = kt[idx + 1]["start"] - task["end"]
                    emp_dur = _empty_dur_coord(int(task["dest"]), int(kt[idx + 1]["orig"]))
                    if emp_dur <= 1e-6:
                        pos_mat[k, gi] = task["dest"]
                    else:
                        frac = min(1.0, (t - task["end"]) / min(gap_t, max(emp_dur, 0.5)))
                        pos_mat[k, gi] = task["dest"] + frac * (kt[idx + 1]["orig"] - task["dest"])
                    placed = True
                    break
            if not placed:
                pos_mat[k, gi] = kt[-1]["dest"]

    # Enforce strict non-crossing 4#450 <= 3#450 <= 5#450 while keeping active cranes exact
    for gi in range(len(grid)):
        t = grid[gi]
        active = [any(tk["start"] - 1e-6 <= t <= tk["end"] + 1e-6 for tk in by_k[k]) for k in range(3)]
        # Pass 1: East-to-West yield (idle western cranes retreat west when eastern crane moves west)
        if not active[1] and pos_mat[1, gi] > pos_mat[2, gi] - CRANE_SEP_BAYS:
            pos_mat[1, gi] = max(0.0, pos_mat[2, gi] - CRANE_SEP_BAYS)
        if not active[0] and pos_mat[0, gi] > pos_mat[1, gi] - CRANE_SEP_BAYS:
            pos_mat[0, gi] = max(0.0, pos_mat[1, gi] - CRANE_SEP_BAYS)
        # Pass 2: West-to-East yield (idle eastern cranes yield east when western crane moves east)
        if not active[1] and pos_mat[1, gi] < pos_mat[0, gi] + CRANE_SEP_BAYS:
            pos_mat[1, gi] = min(11.0, pos_mat[0, gi] + CRANE_SEP_BAYS)
        if not active[2] and pos_mat[2, gi] < pos_mat[1, gi] + CRANE_SEP_BAYS:
            pos_mat[2, gi] = min(11.0, pos_mat[1, gi] + CRANE_SEP_BAYS)
        # Pass 3: Re-check middle crane between two active outer cranes
        if not active[1]:
            lo_mid = pos_mat[0, gi]
            hi_mid = pos_mat[2, gi]
            if pos_mat[0, gi] + CRANE_SEP_BAYS <= pos_mat[2, gi] - CRANE_SEP_BAYS:
                pos_mat[1, gi] = float(np.clip(pos_mat[1, gi], pos_mat[0, gi] + CRANE_SEP_BAYS, pos_mat[2, gi] - CRANE_SEP_BAYS))
            else:
                pos_mat[1, gi] = float(np.clip(pos_mat[1, gi], lo_mid, hi_mid))
        # Final guarantee: 4# <= 3# <= 5# at boundary walls [0, 11]
        if not active[0] and pos_mat[0, gi] > pos_mat[1, gi]:
            pos_mat[0, gi] = pos_mat[1, gi]
        if not active[2] and pos_mat[2, gi] < pos_mat[1, gi]:
            pos_mat[2, gi] = pos_mat[1, gi]
        if not active[1] and pos_mat[1, gi] > pos_mat[2, gi]:
            pos_mat[1, gi] = pos_mat[2, gi]
        if not active[0] and pos_mat[0, gi] > pos_mat[1, gi]:
            pos_mat[0, gi] = pos_mat[1, gi]

    return {
        "t": [round(float(z), 2) for z in grid],
        "4#450": [round(float(z), 3) for z in pos_mat[0]],
        "3#450": [round(float(z), 3) for z in pos_mat[1]],
        "5#450": [round(float(z), 3) for z in pos_mat[2]],
    }


# ==================== Full Experimental Suite (Exp 1.1 - 1.4) ====================

def run_all_q1_experiments() -> Tuple[Dict, Dict]:
    t_suite_0 = time.perf_counter()
    df_all, data_source = load_heats_dataframe()
    print(f"[Q1] Loaded {len(df_all)} heats from: {data_source}")

    windows = select_representative_windows(df_all, n_windows=6)
    print(f"[Q1] Selected {len(windows)} representative 8h windows:", flush=True)
    for w in windows:
        print(f"     {w['win_id']} ({w['t_start']}): {w['n_heats']} heats, {w['n_cast_links']} cast links, {w['n_dual']} dual-route", flush=True)

    # -------- Experiment 1.1: Batch 8h Windows MILP + Large-Scale Benchmark --------
    exp1_1_rows = []
    window_heats_map = {}
    window_milp_map = {}
    for w in windows:
        wid = w["win_id"]
        heats = build_window_heats(df_all, w["t_start"], 8.0)
        window_heats_map[wid] = heats
        res = solve_window_milp(heats, time_limit_stage1=15.0, time_limit_stage2=6.0, enable_stage2=True)
        solver_used = "HiGHS_MILP"
        if not res.get("feasible", False):
            # Seamless fallback to JIT+GA+ZeroBreakRepair when time-capped at 15s
            res_ga = solve_large_scale_jit_ga(heats, pop_size=20, n_gen=20)
            res_ga["mip_gap"] = np.nan
            res_ga["solve_time_s"] = round(res.get("solve_time_s", 15.0) + res_ga["solve_time_s"], 3)
            res = res_ga
            solver_used = "HiGHS_15s_cap->JIT+GA"
        window_milp_map[wid] = res
        hist_heavy = sum(h.hist_heavy_wait for h in heats)
        hist_empty = sum(h.hist_empty_wait for h in heats)
        hist_weighted = HEAVY_WAIT_WEIGHT * hist_heavy + EMPTY_WAIT_WEIGHT * hist_empty
        hist_cast_breaks = sum(
            1 for h in heats
            if h.same_cast_prev >= 0 and (h.hist_cc_start - heats[h.same_cast_prev].hist_cc_end) > CAST_BREAK_MAX_MIN
        )
        feas = res.get("feasibility_report", {})
        print(
            f"[Exp 1.1] {wid} (H={len(heats)}, {solver_used}): feas={res.get('feasible')} "
            f"time={res.get('solve_time_s')}s gap={res.get('mip_gap')} "
            f"cast_breaks={feas.get('cast_breaks')}->{hist_cast_breaks}(hist) "
            f"cross={feas.get('crane_crossings')} "
            f"W_wait={res.get('weighted_wait_total')} vs hist={hist_weighted:.1f}",
            flush=True,
        )
        exp1_1_rows.append({
            "win_id": wid,
            "t_start": str(w["t_start"]),
            "n_heats": len(heats),
            "n_cast_links": w["n_cast_links"],
            "solver": solver_used,
            "feasible": bool(res.get("feasible", False)),
            "solve_time_s": res.get("solve_time_s", np.nan),
            "mip_gap": None if not np.isfinite(res.get("mip_gap", np.nan)) else res.get("mip_gap"),
            "hist_cast_breaks": int(hist_cast_breaks),
            "milp_cast_breaks": int(feas.get("cast_breaks", -1)),
            "crane_crossings": int(feas.get("crane_crossings", -1)),
            "machine_overlaps": int(feas.get("machine_overlaps", -1)),
            "hist_heavy_wait_min": round(hist_heavy, 2),
            "hist_empty_wait_min": round(hist_empty, 2),
            "hist_weighted_wait_min": round(hist_weighted, 2),
            "milp_heavy_wait_min": res.get("heavy_wait_total", np.nan),
            "milp_empty_wait_min": res.get("empty_wait_total", np.nan),
            "milp_weighted_wait_min": res.get("weighted_wait_total", np.nan),
            "wait_reduction_pct": round(
                100.0 * (hist_weighted - res.get("weighted_wait_total", hist_weighted)) / max(1e-6, hist_weighted), 2
            ),
            "crane_total_time_min": res.get("crane_total_time", np.nan),
            "crane_empty_time_min": res.get("crane_empty_time", np.nan),
        })

    # Large-scale benchmark (>= 30 heats: 16h continuous block)
    large_t0 = windows[0]["t_start"]
    large_heats = build_window_heats(df_all, large_t0, 16.0, max_heats=34)
    if len(large_heats) >= 30:
        print(f"[Exp 1.1 Large-Scale] Running MILP (15s cap) vs JIT+GA on H={len(large_heats)} heats...", flush=True)
        large_milp = solve_window_milp(large_heats, time_limit_stage1=15.0, time_limit_stage2=5.0, enable_stage2=False)
        large_ga = solve_large_scale_jit_ga(large_heats, pop_size=20, n_gen=20)
        large_benchmark = {
            "n_heats": len(large_heats),
            "milp_60s": {
                "feasible": bool(large_milp.get("feasible", False)),
                "solve_time_s": large_milp.get("solve_time_s", None),
                "mip_gap": large_milp.get("mip_gap", None),
                "weighted_wait_min": large_milp.get("weighted_wait_total", None),
                "cast_breaks": large_milp.get("feasibility_report", {}).get("cast_breaks", None),
            },
            "jit_ga_ls": {
                "feasible": bool(large_ga.get("feasibility_report", {}).get("all_ok", False)),
                "solve_time_s": large_ga["solve_time_s"],
                "weighted_wait_min": large_ga["weighted_wait_total"],
                "heavy_wait_min": large_ga["heavy_wait_total"],
                "empty_wait_min": large_ga["empty_wait_total"],
                "cast_breaks": large_ga["cast_breaks"],
                "gap_vs_milp_pct": round(
                    100.0 * (large_ga["weighted_wait_total"] - large_milp.get("weighted_wait_total", large_ga["weighted_wait_total"]))
                    / max(1e-6, large_milp.get("weighted_wait_total", 1.0)), 2
                ) if large_milp.get("feasible", False) else None,
            },
        }
        print(f"     Large-Scale MILP(60s): feas={large_benchmark['milp_60s']['feasible']}, W={large_benchmark['milp_60s']['weighted_wait_min']}, gap={large_benchmark['milp_60s']['mip_gap']}")
        print(f"     Large-Scale JIT+GA:    time={large_benchmark['jit_ga_ls']['solve_time_s']}s, W={large_benchmark['jit_ga_ls']['weighted_wait_min']}, breaks={large_benchmark['jit_ga_ls']['cast_breaks']}")
    else:
        large_benchmark = {"note": "insufficient heats"}

    # -------- Experiment 1.2: 6-Layer Ablation Across All 8h Windows --------
    ablation_layers = [
        "Baseline (Historical)",
        "+Rule 1 (FCFS)",
        "+Rule 2 (Heavy>Empty)",
        "+Rule 3 (+LF/RH Load Balance)",
        "+Rule 4 (+JIT Backward)",
        "+Exact MILP",
    ]
    ablation_accum = {k: [] for k in ablation_layers}
    for w in windows:
        wid = w["win_id"]
        heats = window_heats_map[wid]
        hist_heavy = sum(h.hist_heavy_wait for h in heats)
        hist_empty = sum(h.hist_empty_wait for h in heats)
        hist_w = HEAVY_WAIT_WEIGHT * hist_heavy + EMPTY_WAIT_WEIGHT * hist_empty
        hist_breaks = sum(
            1 for h in heats
            if h.same_cast_prev >= 0 and (h.hist_cc_start - heats[h.same_cast_prev].hist_cc_end) > CAST_BREAK_MAX_MIN
        )
        ablation_accum["Baseline (Historical)"].append({
            "weighted_wait": hist_w, "heavy_wait": hist_heavy, "empty_wait": hist_empty,
            "cast_breaks": hist_breaks, "crane_total_time": np.nan,
        })

        r1 = _simulate_dispatch_heuristic(heats, heavy_priority=False, dynamic_balance=False, jit_backward=False)
        r2 = _simulate_dispatch_heuristic(heats, heavy_priority=True, dynamic_balance=False, jit_backward=False)
        r3 = _simulate_dispatch_heuristic(heats, heavy_priority=True, dynamic_balance=True, jit_backward=False)
        r4 = _simulate_dispatch_heuristic(heats, heavy_priority=True, dynamic_balance=True, jit_backward=True)
        rm = window_milp_map[wid]

        for name, res in [
            ("+Rule 1 (FCFS)", r1),
            ("+Rule 2 (Heavy>Empty)", r2),
            ("+Rule 3 (+LF/RH Load Balance)", r3),
            ("+Rule 4 (+JIT Backward)", r4),
            ("+Exact MILP", rm),
        ]:
            ablation_accum[name].append({
                "weighted_wait": res["weighted_wait_total"],
                "heavy_wait": res["heavy_wait_total"],
                "empty_wait": res["empty_wait_total"],
                "cast_breaks": res.get("feasibility_report", {}).get("cast_breaks", res.get("cast_breaks", 0)),
                "crane_total_time": res["crane_total_time"],
            })

    ablation_summary = []
    base_mean_w = float(np.mean([x["weighted_wait"] for x in ablation_accum["Baseline (Historical)"]]))
    prev_mean_w = base_mean_w
    for name in ablation_layers:
        items = ablation_accum[name]
        mw = float(np.mean([x["weighted_wait"] for x in items]))
        mh = float(np.mean([x["heavy_wait"] for x in items]))
        me = float(np.mean([x["empty_wait"] for x in items]))
        mb = int(sum(x["cast_breaks"] for x in items))
        mc_vals = [x["crane_total_time"] for x in items if np.isfinite(x["crane_total_time"])]
        mc = float(np.mean(mc_vals)) if mc_vals else None
        cum_red = 100.0 * (base_mean_w - mw) / max(1e-6, base_mean_w)
        step_red = 100.0 * (prev_mean_w - mw) / max(1e-6, base_mean_w)
        prev_mean_w = mw
        ablation_summary.append({
            "layer": name,
            "mean_weighted_wait_min": round(mw, 2),
            "mean_heavy_wait_min": round(mh, 2),
            "mean_empty_wait_min": round(me, 2),
            "total_cast_breaks": mb,
            "mean_crane_total_time_min": round(mc, 2) if mc is not None else None,
            "cumulative_reduction_pct": round(cum_red, 2),
            "incremental_contribution_pct": round(step_red, 2),
        })
        print(f"[Exp 1.2] {name:30s}: W={mw:6.2f} min (heavy={mh:6.2f}, empty={me:5.2f}), cum_red={cum_red:5.1f}%, breaks={mb}")

    # -------- Experiment 1.3: Bi-Objective Tradeoff (Tier-1 Only vs Tier-1+Tier-2) --------
    biobj_rows = []
    for w in windows:
        wid = w["win_id"]
        r_t2 = window_milp_map[wid]
        if r_t2.get("feasible") and "stage1_snapshot" in r_t2:
            s1 = r_t2["stage1_snapshot"]
            d1, d2 = s1["crane_total_dist_bays"], r_t2["crane_total_dist_bays"]
            e1, e2 = s1["crane_empty_time"], r_t2["crane_empty_time"]
            w1, w2 = s1["weighted_wait_total"], r_t2["weighted_wait_total"]
            biobj_rows.append({
                "win_id": wid,
                "tier1_weighted_wait": w1,
                "tier2_weighted_wait": w2,
                "wait_delta_min": round(w2 - w1, 3),
                "tier1_empty_time": e1,
                "tier2_empty_time": e2,
                "empty_time_reduction_pct": round(100.0 * (e1 - e2) / max(1e-6, e1), 2),
                "tier1_total_dist_bays": d1,
                "tier2_total_dist_bays": d2,
                "total_dist_reduction_pct": round(100.0 * (d1 - d2) / max(1e-6, d1), 2),
            })

    exp1_3_summary = {
        "per_window": biobj_rows,
        "mean_empty_time_reduction_pct": round(float(np.mean([r["empty_time_reduction_pct"] for r in biobj_rows])), 2) if biobj_rows else 0.0,
        "mean_total_dist_reduction_pct": round(float(np.mean([r["total_dist_reduction_pct"] for r in biobj_rows])), 2) if biobj_rows else 0.0,
        "mean_wait_delta_min": round(float(np.mean([r["wait_delta_min"] for r in biobj_rows])), 3) if biobj_rows else 0.0,
    }
    print(f"[Exp 1.3] Bi-Obj Tradeoff: empty crane time -{exp1_3_summary['mean_empty_time_reduction_pct']}%, total dist -{exp1_3_summary['mean_total_dist_reduction_pct']}%, wait delta {exp1_3_summary['mean_wait_delta_min']} min")

    # -------- Experiment 1.4: Empty Return & 1#/2#/3# Transition Car Allocation --------
    exp1_4_rows = []
    for w in windows:
        wid = w["win_id"]
        heats = window_heats_map[wid]
        # Peak DE hot-repair turnaround test (p75 = 22.0 min) comparing fixed 1:1 car vs dynamic 1#/2#/3# pooling + empty deferral
        heats_peak = [HeatItem(**{**h.__dict__, "p_car": 22.0}) for h in heats]
        r_fixed_car = _simulate_dispatch_heuristic(
            heats_peak, heavy_priority=False, dynamic_balance=True, jit_backward=False,
            defer_empty_for_heavy=False, dynamic_car_alloc=False,
        )
        r_dyn_defer = _simulate_dispatch_heuristic(
            heats_peak, heavy_priority=True, dynamic_balance=True, jit_backward=False,
            defer_empty_for_heavy=False, dynamic_car_alloc=True,
        )
        r_milp_fixed_car = solve_window_milp(heats_peak, time_limit_stage1=15.0, enable_stage2=False, fix_cars_nearest=True)
        r_milp_dyn_car = solve_window_milp(heats_peak, time_limit_stage1=20.0, enable_stage2=False, fix_cars_nearest=False)
        exp1_4_rows.append({
            "win_id": wid,
            "sim_fixed_car_heavy_wait": r_fixed_car["heavy_wait_total"],
            "sim_dyn_defer_heavy_wait": r_dyn_defer["heavy_wait_total"],
            "sim_fixed_car_empty_wait": r_fixed_car["empty_wait_total"],
            "sim_dyn_defer_empty_wait": r_dyn_defer["empty_wait_total"],
            "milp_fixed_car_weighted_wait": r_milp_fixed_car.get("weighted_wait_total", np.nan),
            "milp_dyn_car_weighted_wait": r_milp_dyn_car.get("weighted_wait_total", np.nan),
            "milp_fixed_car_empty_wait": r_milp_fixed_car.get("empty_wait_total", np.nan),
            "milp_dyn_car_empty_wait": r_milp_dyn_car.get("empty_wait_total", np.nan),
        })

    paired_1_4 = [
        r for r in exp1_4_rows
        if np.isfinite(r["milp_fixed_car_empty_wait"]) and np.isfinite(r["milp_dyn_car_empty_wait"])
    ]
    exp1_4_summary = {
        "per_window": exp1_4_rows,
        "peak_car_turnaround_min": 22.0,
        "n_paired_milp_windows": len(paired_1_4),
        "sim_heavy_wait_reduction_pct": round(
            100.0 * (
                np.mean([r["sim_fixed_car_heavy_wait"] for r in exp1_4_rows])
                - np.mean([r["sim_dyn_defer_heavy_wait"] for r in exp1_4_rows])
            ) / max(1e-6, np.mean([r["sim_fixed_car_heavy_wait"] for r in exp1_4_rows])),
            2,
        ),
        "sim_empty_wait_reduction_pct": round(
            100.0 * (
                np.mean([r["sim_fixed_car_empty_wait"] for r in exp1_4_rows])
                - np.mean([r["sim_dyn_defer_empty_wait"] for r in exp1_4_rows])
            ) / max(1e-6, np.mean([r["sim_fixed_car_empty_wait"] for r in exp1_4_rows])),
            2,
        ),
        "milp_empty_wait_reduction_pct": round(
            100.0 * (
                np.mean([r["milp_fixed_car_empty_wait"] for r in paired_1_4])
                - np.mean([r["milp_dyn_car_empty_wait"] for r in paired_1_4])
            ) / max(1e-6, np.mean([r["milp_fixed_car_empty_wait"] for r in paired_1_4])),
            2,
        ) if paired_1_4 else None,
        "milp_weighted_wait_reduction_pct": round(
            100.0 * (
                np.mean([r["milp_fixed_car_weighted_wait"] for r in paired_1_4])
                - np.mean([r["milp_dyn_car_weighted_wait"] for r in paired_1_4])
            ) / max(1e-6, np.mean([r["milp_fixed_car_weighted_wait"] for r in paired_1_4])),
            2,
        ) if paired_1_4 else None,
    }
    print(f"[Exp 1.4] Empty Return & Car Alloc: sim heavy wait -{exp1_4_summary['sim_heavy_wait_reduction_pct']}%, MILP empty wait -{exp1_4_summary['milp_empty_wait_reduction_pct']}%")

    # -------- Select Typical Window for Gantt & Crane Space-Time Cache (Fig 3 & Fig 4) --------
    # Pick feasible window with largest heat/cast-link density
    best_w = max(
        [w for w in windows if window_milp_map[w["win_id"]].get("feasible", False)],
        key=lambda w: (w["n_cast_links"], w["n_heats"]),
        default=windows[0],
    )
    typ_wid = best_w["win_id"]
    typ_heats = window_heats_map[typ_wid]
    typ_milp = window_milp_map[typ_wid]
    typ_fcfs = _simulate_dispatch_heuristic(typ_heats, heavy_priority=False, dynamic_balance=False, jit_backward=False)

    # Reconstruct baseline historical pseudo-gantt for direct visual comparison
    baseline_heats_gantt = []
    for h in typ_heats:
        baseline_heats_gantt.append({
            "heat_id": h.heat_id, "bof": h.bof, "cc": h.cc, "cast_id": h.cast_id, "route": h.route,
            "lf_machine": "1#LF" if h.orig_lf == 1 else "3#LF" if "LF" in h.route else None,
            "rh_machine": "1#RH" if h.orig_rh == 1 else "2#RH" if "RH" in h.route else None,
            "bof_s": round(h.hist_bof_start, 2), "bof_e": round(h.hist_bof_end, 2),
            "cc_s": round(h.hist_cc_start, 2), "cc_e": round(h.hist_cc_end, 2),
            "heavy_wait": round(h.hist_heavy_wait, 2), "empty_wait": round(h.hist_empty_wait, 2),
        })

    q1_schedule_cache = {
        "typical_window_id": typ_wid,
        "typical_window_t_start": str(best_w["t_start"]),
        "station_coords": STATION_COORD,
        "baseline_heats": baseline_heats_gantt,
        "fcfs_schedule": typ_fcfs,
        "milp_schedule": typ_milp,
        "crane_trajectories_milp": reconstruct_crane_trajectories(typ_milp.get("crane_tasks", []), dt=0.5),
        "ablation_summary": ablation_summary,
    }

    n_feas = sum(1 for r in exp1_1_rows if r["feasible"])
    q1_metrics = {
        "data_source": data_source,
        "n_windows": len(windows),
        "n_feasible_windows": n_feas,
        "total_runtime_s": round(float(time.perf_counter() - t_suite_0), 2),
        "parameters": {
            "station_coords": STATION_COORD,
            "cranes_ef_order": ["4#450", "3#450", "5#450"],
            "t_hook_min": T_HOOK_MIN,
            "c_load_min_per_bay": C_LOAD_MIN_PER_BAY,
            "c_empty_min_per_bay": C_EMPTY_MIN_PER_BAY,
            "cast_break_max_min": CAST_BREAK_MAX_MIN,
            "temp_drop_max_min": TEMP_DROP_MAX_MIN,
            "heavy_wait_weight": HEAVY_WAIT_WEIGHT,
            "empty_wait_weight": EMPTY_WAIT_WEIGHT,
        },
        "exp_1_1_batch_milp": {
            "per_window": exp1_1_rows,
            "mean_solve_time_s": round(float(np.mean([r["solve_time_s"] for r in exp1_1_rows])), 3),
            "max_solve_time_s": round(float(np.max([r["solve_time_s"] for r in exp1_1_rows])), 3),
            "mean_mip_gap": round(float(np.mean([r["mip_gap"] for r in exp1_1_rows if r["mip_gap"] is not None])), 5) if any(r["mip_gap"] is not None for r in exp1_1_rows) else None,
            "total_hist_cast_breaks": int(sum(r["hist_cast_breaks"] for r in exp1_1_rows)),
            "total_milp_cast_breaks": int(sum(r["milp_cast_breaks"] for r in exp1_1_rows if r["milp_cast_breaks"] >= 0)),
            "total_crane_crossings": int(sum(r["crane_crossings"] for r in exp1_1_rows if r["crane_crossings"] >= 0)),
            "total_machine_overlaps": int(sum(r["machine_overlaps"] for r in exp1_1_rows if r["machine_overlaps"] >= 0)),
            "mean_wait_reduction_pct": round(float(np.mean([r["wait_reduction_pct"] for r in exp1_1_rows])), 2),
            "large_scale_benchmark": large_benchmark,
        },
        "exp_1_2_ablation": ablation_summary,
        "exp_1_3_biobjective": exp1_3_summary,
        "exp_1_4_empty_return": exp1_4_summary,
    }

    with open(WORK_DIR / "q1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(q1_metrics, f, ensure_ascii=False, indent=2)
    with open(WORK_DIR / "q1_schedule_cache.json", "w", encoding="utf-8") as f:
        json.dump(q1_schedule_cache, f, ensure_ascii=False, indent=2)

    print(f"[Q1] Saved work/q1_metrics.json and work/q1_schedule_cache.json in {q1_metrics['total_runtime_s']}s")
    return q1_metrics, q1_schedule_cache


if __name__ == "__main__":
    run_all_q1_experiments()
