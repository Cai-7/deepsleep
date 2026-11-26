# -*- coding: utf-8 -*-
"""
Experiments E5 & E6:
  - E5: Continuous CC Re-sequencing Cap Pareto Extension (cap in {0%, 5%, 10%, 20%, 100%})
        across 4 disruption scenarios and all 52 continuous 8h windows.
  - E6: Single-Factor Exogenous Parameter Sensitivity Analysis (OFAT) on 15 representative 8h windows:
        1) Station pitch / crane travel speed (+/-20%)
        2) Crane hook/unhook hoisting duration (2.0 min +/-20%)
        3) Hot-repair & 26-ladle turnaround return duration (+/-20%)
        4) Break-cast penalty weight P in {40, 80, 120, 160}
        Checking stability of optimal unilateral buffer b* (~6 min neighborhood) and strategy ranking.

Exclusive outputs:
  - work/e5_e6_metrics.json (does NOT modify q2_metrics.json or q3_metrics.json)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import exp_q2_robust as q2
import exp_q3_reschedule as q3

ROOT_DIR = q3.ROOT_DIR
WORK_DIR = q3.WORK_DIR
OUT_E5_E6_PATH = WORK_DIR / "e5_e6_metrics.json"
SEED = 20270506


# ---------------------------------------------------------------------------
# Helper: Parameterized Simulator supporting E6 exogenous factors
# ---------------------------------------------------------------------------
class ParameterizedSimulator(q3.SteelPlantSimulator):
    """
    Extends SteelPlantSimulator with explicit exogenous knobs for E6 OFAT sensitivity:
      - travel_scale: scales crane travel grid pitch / speed ratio (+/-20%)
      - hoist_base_min: crane hook+unhook base duration (2.0 min +/-20%)
      - hot_repair_scale: scales hot-repair + slag turnaround duration (+/-20%) on 26-ladle pool
    """

    def __init__(
        self,
        heavy_priority: bool = False,
        anti_cross_crane: bool = False,
        lf1_fault: Optional[Tuple[float, float]] = None,
        crane3_fault: Optional[Tuple[float, float]] = None,
        travel_scale: float = 1.0,
        hoist_base_min: float = 2.0,
        hot_repair_scale: float = 1.0,
        hot_repair_base_min: float = 51.5,
        n_ladles: int = 26,
    ):
        super().__init__(
            heavy_priority=heavy_priority,
            anti_cross_crane=anti_cross_crane,
            lf1_fault=lf1_fault,
            crane3_fault=crane3_fault,
        )
        self.travel_scale = travel_scale
        self.hoist_base_min = hoist_base_min
        self.hot_repair_scale = hot_repair_scale
        self.hot_repair_base_min = hot_repair_base_min
        self.n_ladles = n_ladles

    def simulate_param(self, jobs: List[q3.HeatJob]) -> Dict[str, Any]:
        orig_grid = q3.GRID_METERS
        orig_hh = q3.HOIST_HEAVY_MIN
        orig_he = q3.HOIST_EMPTY_MIN
        try:
            q3.GRID_METERS = orig_grid * self.travel_scale
            q3.HOIST_HEAVY_MIN = self.hoist_base_min * 1.20
            q3.HOIST_EMPTY_MIN = self.hoist_base_min * 0.90

            adj_jobs = [j.copy() for j in jobs]
            ladle_free_times = [0.0] * self.n_ladles
            ladle_wait_extra = 0.0
            turnaround_min = (self.hot_repair_base_min + 6.5) * self.hot_repair_scale

            ordered_idx = sorted(
                range(len(adj_jobs)),
                key=lambda i: adj_jobs[i].plan_tap_end + adj_jobs[i].cur_tap_shift + adj_jobs[i].extra_tap_delay,
            )
            for idx in ordered_idx:
                j = adj_jobs[idx]
                tap_t = j.plan_tap_end + j.cur_tap_shift + j.extra_tap_delay
                best_l = int(np.argmin(ladle_free_times))
                if ladle_free_times[best_l] > tap_t:
                    w_l = ladle_free_times[best_l] - tap_t
                    ladle_wait_extra += w_l
                    j.extra_tap_delay += w_l
                    tap_t += w_l
                est_cycle_end = (
                    tap_t
                    + j.tap_hold_min
                    + j.extra_argon_hold
                    + (j.lf_dur if "LF" in j.route else 0.0)
                    + (j.rh_dur if "RH" in j.route else 0.0)
                    + j.cc_dur
                    + 12.0
                    + turnaround_min
                )
                ladle_free_times[best_l] = est_cycle_end

            res = super().simulate(adj_jobs)
        finally:
            q3.GRID_METERS = orig_grid
            q3.HOIST_HEAVY_MIN = orig_hh
            q3.HOIST_EMPTY_MIN = orig_he

        return {
            "sim_result": res,
            "ladle_pool_wait_min": round(ladle_wait_extra, 3),
        }


def _init_jobs(base_jobs: List[q3.HeatJob]) -> List[q3.HeatJob]:
    """Ensure mutable scheduling fields (cur_cc_seq, cur_lf_id, cur_rh_id) are initialized."""
    out = []
    for j in base_jobs:
        jc = j.copy()
        jc.cur_lf_id = jc.lf_id
        jc.cur_rh_id = jc.rh_id
        jc.cur_cc_seq = jc.orig_cc_seq
        jc.cur_tap_shift = 0.0
        out.append(jc)
    return out


# ---------------------------------------------------------------------------
# Parameterized Rolling-Horizon Solver for E5 (cap sweep) & E6 (P sweep)
# ---------------------------------------------------------------------------
def solve_rolling_cap(
    base_jobs: List[q3.HeatJob],
    reseq_cap_pct: float,
    b_star_min: float = 6.0,
    freeze_horizon_min: float = 12.0,
    t_trigger: float = 0.0,
    lf1_fault: Optional[Tuple[float, float]] = None,
    crane3_fault: Optional[Tuple[float, float]] = None,
    penalty_p: float = 25.0,
    sim_override: Optional[ParameterizedSimulator] = None,
    allow_jit: bool = True,
) -> Tuple[q3.SimResult, float]:
    """
    Unified rolling-horizon solver parameterized by reseq_cap_pct in {0, 5, 10, 20, 100}
    with non-degradation wait guard consistent with Q3.
    """
    t0_cpu = time.perf_counter()
    jobs = _init_jobs(base_jobs)
    n = len(jobs)

    sim = sim_override or q3.SteelPlantSimulator(
        heavy_priority=True,
        anti_cross_crane=True,
        lf1_fault=lf1_fault,
        crane3_fault=crane3_fault,
    )

    def run_sim(c_jobs: List[q3.HeatJob]) -> q3.SimResult:
        if isinstance(sim, ParameterizedSimulator):
            return sim.simulate_param(c_jobs)["sim_result"]
        return sim.simulate(c_jobs)

    def is_better(cand: q3.SimResult, best: q3.SimResult, min_gain: float = 0.2) -> bool:
        if cand.break_cast_count > best.break_cast_count:
            return False
        bc_saved = best.break_cast_count - cand.break_cast_count
        # Guard against large waiting explosions when trading for 1 break-cast
        max_wait_trade = min(10.0, 0.25 * penalty_p) * bc_saved
        if cand.total_wait_min > best.total_wait_min + max_wait_trade:
            return False
        cand_obj = penalty_p * cand.break_cast_count + cand.total_wait_min
        best_obj = penalty_p * best.break_cast_count + best.total_wait_min
        return cand_obj < best_obj - min_gain

    resched_idx = []
    for idx, j in enumerate(jobs):
        eff_tap = j.plan_tap_end + j.extra_tap_delay
        is_fault_affected = (
            lf1_fault is not None
            and j.lf_id == "1#LF"
            and eff_tap + j.tap_hold_min >= lf1_fault[0] - 10.0
        )
        if eff_tap > t_trigger + freeze_horizon_min or is_fault_affected:
            resched_idx.append(idx)

    best_jobs = [j.copy() for j in jobs]
    best_res = run_sim(best_jobs)

    # Step 1: Dynamic parallel refining unit reassignment (1#LF<->3#LF, 1#RH<->2#RH)
    for _pass in range(2):
        changed = False
        for idx in resched_idx:
            j = best_jobs[idx]
            if "LF" in j.route:
                cand = [x.copy() for x in best_jobs]
                cand[idx].cur_lf_id = "3#LF" if j.cur_lf_id == "1#LF" else "1#LF"
                c_res = run_sim(cand)
                if is_better(c_res, best_res, 0.2):
                    best_jobs, best_res = cand, c_res
                    changed = True
            if "RH" in j.route:
                cand = [x.copy() for x in best_jobs]
                cand[idx].cur_rh_id = "2#RH" if j.cur_rh_id == "1#RH" else "1#RH"
                c_res = run_sim(cand)
                if is_better(c_res, best_res, 0.2):
                    best_jobs, best_res = cand, c_res
                    changed = True
        if not changed:
            break

    # Step 2: Bounded CC sequence swap under reseq_cap_pct
    max_reseq_heats = int(math.floor((reseq_cap_pct / 100.0) * n))
    cc_groups: Dict[str, List[int]] = {}
    for idx in resched_idx:
        cc_groups.setdefault(best_jobs[idx].cc_id, []).append(idx)

    if max_reseq_heats >= 2:
        if reseq_cap_pct <= 10.0:
            max_span = 2
        elif reseq_cap_pct <= 25.0:
            max_span = 4
        else:
            max_span = max(2, n)

        for cc_id, idxs in cc_groups.items():
            idxs.sort(key=lambda i: best_jobs[i].cur_cc_seq)
            if len(idxs) < 2:
                continue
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
                        c_res = run_sim(cand)
                        if is_better(c_res, best_res, 0.25):
                            best_jobs, best_res = cand, c_res
                            idxs[a], idxs[b] = idxs[b], idxs[a]
                            improved = True
                            break
                    if improved:
                        break

    # Step 3: JIT BOF tap pacing preserving Q2 unilateral buffer b*
    if allow_jit:
        shift_lo, shift_hi = (-8.0, 15.0) if reseq_cap_pct <= 20.0 else (-25.0, 40.0)
        for _pass in range(2):
            for idx in resched_idx:
                j = best_jobs[idx]
                lg = best_res.heat_logs.get(j.heat_id)
                if lg is None:
                    continue
                cc_excess = max(0.0, lg["cc_wait"] - b_star_min)
                excess_wait = cc_excess + 0.6 * lg["proc_wait"]
                if excess_wait > 2.0:
                    target_shift = min(shift_hi, max(shift_lo, j.cur_tap_shift + 0.75 * excess_wait))
                    if abs(target_shift - j.cur_tap_shift) > 1.0:
                        cand = [x.copy() for x in best_jobs]
                        cand[idx].cur_tap_shift = target_shift
                        c_res = run_sim(cand)
                        if is_better(c_res, best_res, 0.2):
                            best_jobs, best_res = cand, c_res

    # Step 4: Second-pass global sequence swap after JIT alignment (when cap >= 20%)
    if max_reseq_heats >= 2 and reseq_cap_pct >= 20.0:
        for cc_id, idxs in cc_groups.items():
            idxs.sort(key=lambda i: best_jobs[i].cur_cc_seq)
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    i1, i2 = idxs[a], idxs[b]
                    cand = [x.copy() for x in best_jobs]
                    cand[i1].cur_cc_seq, cand[i2].cur_cc_seq = cand[i2].cur_cc_seq, cand[i1].cur_cc_seq
                    reseq_now = sum(1 for x in cand if x.cur_cc_seq != x.orig_cc_seq)
                    if reseq_now > max_reseq_heats:
                        continue
                    c_res = run_sim(cand)
                    if is_better(c_res, best_res, 0.2):
                        best_jobs, best_res = cand, c_res
                        idxs[a], idxs[b] = idxs[b], idxs[a]

    return best_res, (time.perf_counter() - t0_cpu) * 1000.0


# ---------------------------------------------------------------------------
# E5: Continuous Re-sequencing Cap Sweep (0%, 5%, 10%, 20%, 100%)
# ---------------------------------------------------------------------------
def run_e5_cap_extension(
    windows: List[Dict[str, Any]],
    tap_dev_dist: np.ndarray,
    b_star: float = 6.0,
) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    caps = [0, 5, 10, 20, 100]
    pos_delays = tap_dev_dist[(tap_dev_dist >= 10.0) & (tap_dev_dist <= 25.0)]
    if len(pos_delays) < 10:
        pos_delays = np.array([12.0, 15.0, 18.0, 22.0, 25.0])

    rep_wins = sorted(windows, key=lambda w: w["n_heats"], reverse=True)[:10]
    scenarios_spec = [
        "S1_tap_delay_10_25",
        "S2_argon_hold_plus15",
        "S3_lf1_fault_30_45",
        "S4_crane3_fault_30",
    ]

    # Part A: 4 Disruption Scenarios x 10 high-load windows
    scenario_cap_results: Dict[str, Any] = {}
    for s_key in scenarios_spec:
        cap_records: Dict[int, List[Dict[str, float]]] = {c: [] for c in caps}
        for w in rep_wins:
            base_jobs = [j.copy() for j in w["jobs"]]
            lf1_fault = None
            crane3_fault = None
            mid_t = 120.0
            if s_key == "S1_tap_delay_10_25":
                for ci in [i for i, j in enumerate(base_jobs) if j.plan_tap_end >= 50.0][:5]:
                    base_jobs[ci].extra_tap_delay = float(rng.choice(pos_delays))
                t_trig = 40.0
            elif s_key == "S2_argon_hold_plus15":
                for ci in [i for i, j in enumerate(base_jobs) if j.plan_tap_end >= 50.0][:5]:
                    base_jobs[ci].extra_argon_hold = 15.0
                t_trig = 40.0
            elif s_key == "S3_lf1_fault_30_45":
                lf1_fault = (mid_t, mid_t + float(rng.uniform(30.0, 45.0)))
                t_trig = mid_t - 20.0
            else:
                crane3_fault = (mid_t, mid_t + 30.0)
                t_trig = mid_t - 20.0

            sim_t0 = q3.SteelPlantSimulator(
                heavy_priority=False, anti_cross_crane=False,
                lf1_fault=lf1_fault, crane3_fault=crane3_fault,
            )
            res_t0 = sim_t0.simulate(_init_jobs(base_jobs))

            for cap in caps:
                # For cap=0% without JIT (Tier 2 baseline) vs cap in {5,10,20,100} with bounded JIT+reseq:
                # We keep allow_jit=(cap > 0) so cap=0% matches Tier 2 exactly, and note quantization at cap=5%
                res_c, dt_ms = solve_rolling_cap(
                    base_jobs, reseq_cap_pct=float(cap), b_star_min=b_star,
                    t_trigger=t_trig, lf1_fault=lf1_fault, crane3_fault=crane3_fault,
                    penalty_p=25.0, allow_jit=(cap > 0),
                )
                wr_pct = 100.0 * (res_t0.total_wait_min - res_c.total_wait_min) / max(1e-6, res_t0.total_wait_min)
                bc_red_pct = (
                    100.0 * (res_t0.break_cast_count - res_c.break_cast_count) / max(1, res_t0.break_cast_count)
                )
                cap_records[cap].append({
                    "wait_reduction_pct": wr_pct,
                    "break_cast_reduction_pct": bc_red_pct,
                    "break_casts_after": float(res_c.break_cast_count),
                    "break_casts_t0": float(res_t0.break_cast_count),
                    "reseq_pct": res_c.reseq_pct,
                    "solve_time_ms": dt_ms,
                })

        scenario_cap_results[s_key] = {}
        for cap in caps:
            recs = cap_records[cap]
            tot_t0_bc = sum(r["break_casts_t0"] for r in recs)
            tot_c_bc = sum(r["break_casts_after"] for r in recs)
            scenario_cap_results[s_key][f"cap_{cap}pct"] = {
                "cap_pct": cap,
                "wait_reduction_pct": round(float(np.mean([r["wait_reduction_pct"] for r in recs])), 2),
                "break_cast_reduction_pct": round(100.0 * (tot_t0_bc - tot_c_bc) / max(1.0, tot_t0_bc), 2),
                "mean_break_casts": round(float(np.mean([r["break_casts_after"] for r in recs])), 2),
                "actual_reseq_pct": round(float(np.mean([r["reseq_pct"] for r in recs])), 2),
                "mean_solve_time_ms": round(float(np.mean([r["solve_time_ms"] for r in recs])), 2),
            }

    pareto_4scen = []
    for cap in caps:
        k = f"cap_{cap}pct"
        pareto_4scen.append({
            "cap_pct": cap,
            "wait_reduction_pct": round(float(np.mean([scenario_cap_results[s][k]["wait_reduction_pct"] for s in scenarios_spec])), 2),
            "break_cast_reduction_pct": round(float(np.mean([scenario_cap_results[s][k]["break_cast_reduction_pct"] for s in scenarios_spec])), 2),
            "actual_reseq_pct": round(float(np.mean([scenario_cap_results[s][k]["actual_reseq_pct"] for s in scenarios_spec])), 2),
            "mean_solve_time_ms": round(float(np.mean([scenario_cap_results[s][k]["mean_solve_time_ms"] for s in scenarios_spec])), 2),
        })

    # Part B: All 52 Continuous 8h Windows
    rng_52 = np.random.default_rng(q3.RANDOM_SEED)
    win52_records: Dict[int, List[Dict[str, float]]] = {c: [] for c in caps}
    t0_bc_total = 0
    for w in windows:
        base_jobs = [j.copy() for j in w["jobs"]]
        n_w = len(base_jobs)
        k_dist = max(1, int(round(0.25 * n_w)))
        for di in rng_52.choice(n_w, size=k_dist, replace=False):
            d_val = float(rng_52.choice(tap_dev_dist[tap_dev_dist > 0]))
            base_jobs[di].extra_tap_delay = min(35.0, max(2.0, d_val))

        res_t0 = q3.SteelPlantSimulator(heavy_priority=False, anti_cross_crane=False).simulate(_init_jobs(base_jobs))
        t0_bc_total += res_t0.break_cast_count

        for cap in caps:
            res_c, dt_ms = solve_rolling_cap(
                base_jobs, reseq_cap_pct=float(cap), b_star_min=b_star,
                t_trigger=0.0, penalty_p=25.0, allow_jit=(cap > 0),
            )
            wr_pct = 100.0 * (res_t0.total_wait_min - res_c.total_wait_min) / max(1e-6, res_t0.total_wait_min)
            win52_records[cap].append({
                "wait_reduction_pct": wr_pct,
                "wait_reduction_min": res_t0.total_wait_min - res_c.total_wait_min,
                "break_casts_after": float(res_c.break_cast_count),
                "reseq_pct": res_c.reseq_pct,
                "solve_time_ms": dt_ms,
            })

    pareto_52win = []
    for cap in caps:
        recs = win52_records[cap]
        tot_after = int(sum(r["break_casts_after"] for r in recs))
        pareto_52win.append({
            "cap_pct": cap,
            "mean_wait_reduction_pct": round(float(np.mean([r["wait_reduction_pct"] for r in recs])), 2),
            "median_wait_reduction_pct": round(float(np.median([r["wait_reduction_pct"] for r in recs])), 2),
            "mean_wait_reduction_min_per_window": round(float(np.mean([r["wait_reduction_min"] for r in recs])), 2),
            "total_break_casts_after": tot_after,
            "total_break_casts_reduced": int(t0_bc_total - tot_after),
            "break_cast_reduction_pct": round(100.0 * (t0_bc_total - tot_after) / max(1, t0_bc_total), 2),
            "mean_actual_reseq_pct": round(float(np.mean([r["reseq_pct"] for r in recs])), 2),
            "max_actual_reseq_pct": round(float(np.max([r["reseq_pct"] for r in recs])), 2),
            "mean_solve_time_ms": round(float(np.mean([r["solve_time_ms"] for r in recs])), 2),
            "p95_solve_time_ms": round(float(np.quantile([r["solve_time_ms"] for r in recs], 0.95)), 2),
        })

    return {
        "caps_tested_pct": caps,
        "discrete_swap_note": "In an 8h window (~22 heats), 1 pair swap alters 2 heats (~9%), so cap=5% permits 0 pair swaps (yielding JIT+parallel only) and cap=10% is the minimal active re-sequencing tier.",
        "four_scenarios_breakdown": scenario_cap_results,
        "four_scenarios_pareto_curve": pareto_4scen,
        "all_52_windows_pareto_curve": pareto_52win,
    }


# ---------------------------------------------------------------------------
# E6: Exogenous Single-Factor Sensitivity Analysis (15 Representative Windows)
# ---------------------------------------------------------------------------
def _prepare_q2_context() -> Tuple[List[List[dict]], List[Tuple[int, dict]]]:
    """Load Q2's Copula generator & 5 high-load benchmark windows (200 CRN MC scenarios) for exact b* sensitivity."""
    df_q2, _, df_dev = q2.load_q2_data()
    work_df, datasets = q2.prepare_joint_datasets(df_q2, df_dev)
    q2_wins_5 = q2.extract_representative_windows(work_df, n_windows=5)

    d1_arr, _ = datasets["D1_delay_triad"]
    n_tr = int(len(d1_arr) * 0.70)
    cop = q2.GaussianCopulaGenerator(seed=q2.SEED).fit(d1_arr[:n_tr])

    # Generate 200 CRN Copula scenarios matching Q2 Exp 2.3 sample size
    scenarios = []
    for mc in range(200):
        w_idx = mc % len(q2_wins_5)
        draw = cop.sample(len(q2_wins_5[w_idx]))
        tap_d = (draw[:, 0] - np.median(draw[:, 0])) * 0.42
        cat_d = (draw[:, 1] - np.median(draw[:, 1])) * 0.30
        cas_d = (draw[:, 2] - np.median(draw[:, 2])) * 0.50
        scenarios.append((w_idx, {"tap_delay": tap_d, "catchup_dev": cat_d, "cast_dev": cas_d}))
    return q2_wins_5, scenarios


def _evaluate_q2_buffer_b_star(
    q2_wins_5: List[List[dict]],
    copula_scenarios: List[Tuple[int, dict]],
    travel_scale: float = 1.0,
    hoist_base_min: float = 2.0,
    hot_repair_scale: float = 1.0,
    penalty_p: float = 60.0,
) -> Dict[str, Any]:
    """
    Evaluate Q2 unilateral buffer b in {0, 3, 6, 9, 12, 15} min across 200 Copula MC draws
    under perturbed exogenous parameters.
    """
    b_grid = [0, 3, 6, 9, 12, 15]
    orig_pitch = q2.STATION_PITCH_M
    orig_hook = q2.NOMINAL_HOOK_MIN

    adj_wins = []
    for w in q2_wins_5:
        nw = []
        for h in w:
            hc = dict(h)
            hc["slag_dur_nom"] = float(h["slag_dur_nom"]) * hot_repair_scale
            nw.append(hc)
        adj_wins.append(nw)

    curve = []
    try:
        q2.STATION_PITCH_M = orig_pitch * travel_scale
        q2.NOMINAL_HOOK_MIN = hoist_base_min
        for b in b_grid:
            eff_risks = []
            mean_waits = []
            break_rates = []
            for w_idx, stoch in copula_scenarios:
                st_use = stoch
                if abs(hot_repair_scale - 1.0) > 1e-3:
                    st_use = {
                        "tap_delay": stoch["tap_delay"] + (hot_repair_scale - 1.0) * 1.5,
                        "catchup_dev": stoch["catchup_dev"],
                        "cast_dev": stoch["cast_dev"],
                    }
                r = q2.simulate_window(
                    adj_wins[w_idx],
                    v_max=q2.NOMINAL_V_MAX,
                    acc=q2.NOMINAL_ACC,
                    eta=q2.NOMINAL_ETA,
                    buffer_b=float(b),
                    policy="lookahead",
                    stochastic_sample=st_use,
                )
                eff = (
                    r["mean_total_wait_min"]
                    + penalty_p * r["cast_break_rate"]
                    + 25.0 * r["temp_violation_rate"]
                )
                eff_risks.append(eff)
                mean_waits.append(r["mean_total_wait_min"])
                break_rates.append(r["cast_break_rate"])

            arr_eff = np.array(eff_risks)
            cvar_eff = q2.compute_cvar(arr_eff, 0.95)
            mean_eff = float(np.mean(arr_eff))
            robust_obj = 0.5 * mean_eff + 0.5 * cvar_eff
            curve.append({
                "b_min": b,
                "mean_total_wait_min": round(float(np.mean(mean_waits)), 3),
                "cast_break_rate": round(float(np.mean(break_rates)), 4),
                "cvar95_eff_risk": round(cvar_eff, 3),
                "robust_objective": round(robust_obj, 3),
            })
    finally:
        q2.STATION_PITCH_M = orig_pitch
        q2.NOMINAL_HOOK_MIN = orig_hook

    best_pt = min(curve, key=lambda x: x["robust_objective"])
    pt_b6 = next(x for x in curve if x["b_min"] == 6)
    pt_b0 = next(x for x in curve if x["b_min"] == 0)
    gap_b6_pct = 100.0 * (pt_b6["robust_objective"] - best_pt["robust_objective"]) / max(1e-6, best_pt["robust_objective"])
    return {
        "b_star_min": best_pt["b_min"],
        "b_star_robust_obj": best_pt["robust_objective"],
        "b6_robust_obj": pt_b6["robust_objective"],
        "b0_robust_obj": pt_b0["robust_objective"],
        "gap_at_b6_vs_bstar_pct": round(float(gap_b6_pct), 2),
        "b6_beats_b0": bool(pt_b6["robust_objective"] < pt_b0["robust_objective"]),
        "curve": curve,
    }


def _evaluate_strategy_ranking(
    rep15_wins: List[Dict[str, Any]],
    tap_dev_dist: np.ndarray,
    travel_scale: float = 1.0,
    hoist_base_min: float = 2.0,
    hot_repair_scale: float = 1.0,
    penalty_p: float = 80.0,
) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 77)
    pos_delays = tap_dev_dist[(tap_dev_dist >= 10.0) & (tap_dev_dist <= 25.0)]
    if len(pos_delays) < 10:
        pos_delays = np.array([15.0, 18.0, 22.0])

    tier_stats: Dict[str, List[Dict[str, float]]] = {f"Tier {t}": [] for t in [0, 1, 2, 3]}
    for w in rep15_wins:
        base_jobs = [j.copy() for j in w["jobs"]]
        for ci in rng.choice(len(base_jobs), size=max(2, len(base_jobs) // 5), replace=False):
            base_jobs[ci].extra_tap_delay = float(rng.choice(pos_delays))

        psim_t0 = ParameterizedSimulator(
            heavy_priority=False, anti_cross_crane=False,
            travel_scale=travel_scale, hoist_base_min=hoist_base_min, hot_repair_scale=hot_repair_scale,
        )
        res_t0 = psim_t0.simulate_param(_init_jobs(base_jobs))["sim_result"]
        tier_stats["Tier 0"].append({
            "mean_wait": res_t0.mean_wait_min,
            "break_casts": float(res_t0.break_cast_count),
            "score": res_t0.total_wait_min + penalty_p * res_t0.break_cast_count,
            "wait_red_pct": 0.0,
        })

        psim_t1 = ParameterizedSimulator(
            heavy_priority=True, anti_cross_crane=True,
            travel_scale=travel_scale, hoist_base_min=hoist_base_min, hot_repair_scale=hot_repair_scale,
        )
        res_t1 = psim_t1.simulate_param(_init_jobs(base_jobs))["sim_result"]
        tier_stats["Tier 1"].append({
            "mean_wait": res_t1.mean_wait_min,
            "break_casts": float(res_t1.break_cast_count),
            "score": res_t1.total_wait_min + penalty_p * res_t1.break_cast_count,
            "wait_red_pct": 100.0 * (res_t0.total_wait_min - res_t1.total_wait_min) / max(1e-6, res_t0.total_wait_min),
        })

        res_t2, _ = solve_rolling_cap(
            base_jobs, reseq_cap_pct=0.0, b_star_min=6.0,
            penalty_p=25.0, sim_override=psim_t1, allow_jit=False,
        )
        tier_stats["Tier 2"].append({
            "mean_wait": res_t2.mean_wait_min,
            "break_casts": float(res_t2.break_cast_count),
            "score": res_t2.total_wait_min + penalty_p * res_t2.break_cast_count,
            "wait_red_pct": 100.0 * (res_t0.total_wait_min - res_t2.total_wait_min) / max(1e-6, res_t0.total_wait_min),
        })

        res_t3, _ = solve_rolling_cap(
            base_jobs, reseq_cap_pct=10.0, b_star_min=6.0,
            penalty_p=25.0, sim_override=psim_t1, allow_jit=True,
        )
        tier_stats["Tier 3"].append({
            "mean_wait": res_t3.mean_wait_min,
            "break_casts": float(res_t3.break_cast_count),
            "score": res_t3.total_wait_min + penalty_p * res_t3.break_cast_count,
            "wait_red_pct": 100.0 * (res_t0.total_wait_min - res_t3.total_wait_min) / max(1e-6, res_t0.total_wait_min),
        })

    summary = {}
    for k, recs in tier_stats.items():
        summary[k] = {
            "mean_wait_per_heat_min": round(float(np.mean([r["mean_wait"] for r in recs])), 3),
            "wait_reduction_pct": round(float(np.mean([r["wait_red_pct"] for r in recs])), 2),
            "mean_break_casts": round(float(np.mean([r["break_casts"] for r in recs])), 2),
            "mean_composite_score": round(float(np.mean([r["score"] for r in recs])), 2),
        }

    s0, s1, s2, s3 = [summary[f"Tier {t}"]["mean_composite_score"] for t in (0, 1, 2, 3)]
    w0, w1, w2, w3 = [summary[f"Tier {t}"]["mean_wait_per_heat_min"] for t in (0, 1, 2, 3)]

    return {
        "tiers": summary,
        "ranking_order_by_wait": "Tier3 > Tier2 > Tier1 >= Tier0" if (w3 < w2 < w1 <= w0 + 0.1) else "INVERTED",
        "ranking_order_by_composite": "Tier3 > Tier2 > Tier1/Tier0" if (s3 < s2 < min(s1, s0)) else "INVERTED",
    }


def run_e6_ofat_sensitivity(
    windows: List[Dict[str, Any]],
    tap_dev_dist: np.ndarray,
) -> Dict[str, Any]:
    idx_15 = np.linspace(0, len(windows) - 1, 15, dtype=int)
    rep15_wins = [windows[int(i)] for i in idx_15]
    q2_wins_15, copula_scenarios = _prepare_q2_context()

    factors_spec = [
        ("station_pitch_and_speed", "travel_scale", [0.8, 1.0, 1.2], "-20% / Baseline / +20%"),
        ("crane_hoist_time", "hoist_base_min", [1.6, 2.0, 2.4], "1.6 / 2.0 / 2.4 min (±20%)"),
        ("hot_repair_turnaround", "hot_repair_scale", [0.8, 1.0, 1.2], "-20% / Baseline / +20%"),
        ("break_cast_penalty_P", "penalty_p", [40.0, 80.0, 120.0, 160.0], "P in {40, 80, 120, 160}"),
    ]

    ofat_results: Dict[str, Any] = {}
    all_b_stars = []
    all_ranks_preserved = True

    for f_name, kwarg_key, levels, desc in factors_spec:
        level_entries = []
        for lv in levels:
            sim_kwargs: Dict[str, Any] = {
                "travel_scale": 1.0,
                "hoist_base_min": 2.0,
                "hot_repair_scale": 1.0,
                "penalty_p": 60.0,  # Q2 nominal break-cast penalty for b* check
            }
            sim_kwargs[kwarg_key] = float(lv)

            b_res = _evaluate_q2_buffer_b_star(q2_wins_15, copula_scenarios, **sim_kwargs)

            rk_kwargs = dict(sim_kwargs)
            if kwarg_key != "penalty_p":
                rk_kwargs["penalty_p"] = 80.0
            rk_res = _evaluate_strategy_ranking(rep15_wins, tap_dev_dist, **rk_kwargs)

            all_b_stars.append(b_res["b_star_min"])
            if rk_res["ranking_order_by_composite"] == "INVERTED":
                all_ranks_preserved = False

            level_entries.append({
                "level": lv,
                "b_star_min": b_res["b_star_min"],
                "b_star_robust_obj": b_res["b_star_robust_obj"],
                "b6_robust_obj": b_res["b6_robust_obj"],
                "gap_at_b6_vs_bstar_pct": b_res["gap_at_b6_vs_bstar_pct"],
                "b6_beats_b0": b_res["b6_beats_b0"],
                "b_curve": b_res["curve"],
                "strategy_ranking": rk_res,
            })

        ofat_results[f_name] = {
            "description": desc,
            "levels": level_entries,
            "b_star_values": [e["b_star_min"] for e in level_entries],
            "rank_preserved_all_levels": all(
                e["strategy_ranking"]["ranking_order_by_composite"] != "INVERTED" for e in level_entries
            ),
        }

    return {
        "n_representative_windows": len(rep15_wins),
        "window_ids": [w["window_id"] for w in rep15_wins],
        "ofat_factors": ofat_results,
        "global_robustness_verdict": {
            "b_star_range_min": [int(min(all_b_stars)), int(max(all_b_stars))],
            "b_star_mode_min": int(max(set(all_b_stars), key=all_b_stars.count)),
            "all_strategy_rankings_preserved": all_ranks_preserved,
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    df, tap_dev_dist, data_info = q3.load_real_dataset()
    windows = q3.build_8h_windows(df)

    e5_res = run_e5_cap_extension(windows, tap_dev_dist, b_star=6.0)
    e6_res = run_e6_ofat_sensitivity(windows, tap_dev_dist)

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    payload = {
        "meta": {
            "data_source": data_info["source"],
            "n_heats": data_info["n_heats"],
            "n_windows": len(windows),
            "b_star_reference_min": 6.0,
            "seed": SEED,
            "elapsed_sec": elapsed_sec,
        },
        "E5_reseq_cap_pareto_extension": e5_res,
        "E6_exogenous_ofat_sensitivity": e6_res,
    }

    with open(OUT_E5_E6_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[E5/E6 DONE in {elapsed_sec}s] -> {OUT_E5_E6_PATH}")
    print("E5 4-scenario Pareto cap curve:")
    for row in e5_res["four_scenarios_pareto_curve"]:
        print(" ", row)
    print("E5 52-window Pareto cap curve:")
    for row in e5_res["all_52_windows_pareto_curve"]:
        print(" ", row)
    print("E6 global verdict:", e6_res["global_robustness_verdict"])
    for fname, fdata in e6_res["ofat_factors"].items():
        print(f"  {fname}: b*={fdata['b_star_values']}, rank_ok={fdata['rank_preserved_all_levels']}")


if __name__ == "__main__":
    main()
