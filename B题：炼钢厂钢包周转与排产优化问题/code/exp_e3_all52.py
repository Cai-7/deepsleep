# -*- coding: utf-8 -*-
"""
E3 (Upgraded): Full 52-Window (17.5-day) Q1 Coverage Experiment
- Evaluates all 52 consecutive 8h windows (window_8h_id = 0..51) from work/clean_heats.parquet.
- Uses parallel ProcessPoolExecutor across windows (with single-threaded BLAS per worker).
- Compact HiGHS MILP budget: Stage 1 time_limit=20.0s, Stage 2 time_limit=5.0s (mip_rel_gap=0.02).
- Upgraded fallback: JIT Backward + GA (pop_size=48, n_gen=48) + multi-scale coordinate search
  + enhanced zero-break cast-chain repair.
- Strictly verifies 0 crane crossings and 0 machine overlaps across all 52 windows.
- Writes work/e3_metrics.json and work/gantt_W18.json (without modifying q1_metrics.json).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import exp_q1_milp as q1

BASE_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = BASE_DIR / "work"
PARQUET_PATH = WORK_DIR / "clean_heats.parquet"

MILP_STAGE1_LIMIT_S = 20.0
MILP_STAGE2_LIMIT_S = 5.0
GA_POP_SIZE = 48
GA_N_GEN = 48
GA_STEPS = (-8.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0)
GA_REPAIR_ITERS = 20


def load_all52_dataframe() -> pd.DataFrame:
    df = pd.read_parquet(PARQUET_PATH)
    df = df[df["is_4anchor_mono_repaired"] == True].copy()
    df = df[df["window_8h_id"].between(0, 51)].copy()

    mask_bof_na = ~df["转炉设备号"].isin(["A", "B", "C"])
    if "plan_bof" in df.columns:
        df.loc[mask_bof_na & df["plan_bof"].isin(["A", "B", "C"]), "转炉设备号"] = df.loc[mask_bof_na, "plan_bof"]

    def resolve_cc(row):
        v = row.get("连铸机设备号")
        if pd.notna(v):
            s = str(v).replace(".0", "").strip()
            if s.startswith("1"):
                return "1#CC"
            if s.startswith("2"):
                return "2#CC"
            if s.startswith("3"):
                return "3#CC"
        pc = str(row.get("plan_cc", "")).strip()
        if pc == "A":
            return "1#CC"
        if pc == "B":
            return "2#CC"
        if pc == "C":
            return "3#CC"
        return "1#CC"

    df["cc_norm"] = df.apply(resolve_cc, axis=1)
    df = df[df["转炉设备号"].isin(["A", "B", "C"]) & df["cc_norm"].notna()].copy()

    dt_cols = [
        "空罐放到转炉钢包车时间", "出钢开始时间", "出钢结束时间", "重罐吊起时间",
        "重罐落到LF待机位时间", "LF进处理位时间", "LF出处理位时间", "LF重罐吊起时间",
        "RH处理开始时间", "RH处理结束时间", "RH吊起时间",
        "吊至连铸机时间", "开浇时间", "停浇时间", "空包在连铸位吊起时间",
        "翻渣开始时间", "翻渣结束时间", "空罐放下过渡平车时间",
    ]
    for c in dt_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    if "连连浇号_对齐" in df.columns:
        df["连连浇号_use"] = df["连连浇号_对齐"].fillna(df.get("连连浇号"))
    else:
        df["连连浇号_use"] = df.get("连连浇号")

    df = df.sort_values(["window_8h_id", "出钢结束时间"]).reset_index(drop=True)
    return df


def build_heats_for_subset(sub: pd.DataFrame, meds: Dict[str, float]) -> List[q1.HeatItem]:
    sub = sub.sort_values("出钢结束时间").reset_index(drop=True)
    t0 = sub["出钢结束时间"].min() - pd.Timedelta(minutes=35)

    def rel_min(ts) -> float:
        return float((ts - t0).total_seconds() / 60.0)

    def clip_dur(c2, c1, row, lo, hi, default) -> float:
        if c2 in row and c1 in row and pd.notna(row[c2]) and pd.notna(row[c1]):
            val = (row[c2] - row[c1]).total_seconds() / 60.0
            if lo <= val <= hi:
                return float(val)
        return float(default)

    heats: List[q1.HeatItem] = []
    for _, row in sub.iterrows():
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

        bof_e = rel_min(row["出钢结束时间"])
        bof_s = rel_min(row["出钢开始时间"]) if pd.notna(row["出钢开始时间"]) else (bof_e - p_bof)
        cc_s = rel_min(row["开浇时间"])
        cc_e = rel_min(row["停浇时间"])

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
            q1.HeatItem(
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
                p_car=q1.CAR_TURNAROUND_MIN,
                hist_bof_start=bof_s,
                hist_bof_end=bof_e,
                hist_cc_start=cc_s,
                hist_cc_end=cc_e,
                hist_heavy_wait=hist_heavy,
                hist_empty_wait=emp_wait,
            )
        )

    by_cc: Dict[str, List[q1.HeatItem]] = {"1#CC": [], "2#CC": [], "3#CC": []}
    for h in heats:
        by_cc[h.cc].append(h)

    for lst in by_cc.values():
        lst.sort(key=lambda x: x.hist_cc_start)
        for pos in range(1, len(lst)):
            prev_h, curr_h = lst[pos - 1], lst[pos]
            curr_h.same_cc_prev = prev_h.idx
            hist_gap = curr_h.hist_cc_start - prev_h.hist_cc_end
            if (
                curr_h.cast_id == prev_h.cast_id
                and not curr_h.cast_id.startswith("SINGLE_")
                and hist_gap <= q1.SAME_CAST_HIST_GAP_MAX
            ):
                curr_h.same_cast_prev = prev_h.idx

    return heats


def _solve_single_window_worker(args: Tuple[int, str, List[q1.HeatItem]]):
    wid, t_start_str, heats = args
    hist_heavy = float(sum(h.hist_heavy_wait for h in heats))
    hist_empty = float(sum(h.hist_empty_wait for h in heats))
    hist_weighted = q1.HEAVY_WAIT_WEIGHT * hist_heavy + q1.EMPTY_WAIT_WEIGHT * hist_empty
    hist_breaks = int(sum(
        1 for h in heats
        if h.same_cast_prev >= 0 and (h.hist_cc_start - heats[h.same_cast_prev].hist_cc_end) > q1.CAST_BREAK_MAX_MIN
    ))

    res = q1.solve_window_milp(
        heats,
        time_limit_stage1=MILP_STAGE1_LIMIT_S,
        time_limit_stage2=MILP_STAGE2_LIMIT_S,
        enable_stage2=True,
    )
    s2_diff = None
    if res.get("feasible", False):
        solver_type = "HiGHS_MILP"
        mip_gap = float(res.get("mip_gap", 0.0))
        s1 = res.get("stage1_snapshot", {})
        if s1 and s1.get("crane_empty_time", 0.0) > 1e-6:
            s2_diff = {
                "win_id": f"W{wid:02d}",
                "empty_red_pct": 100.0 * (s1["crane_empty_time"] - res["crane_empty_time"]) / s1["crane_empty_time"],
                "dist_red_pct": 100.0 * (s1["crane_total_dist_bays"] - res["crane_total_dist_bays"]) / max(1e-6, s1["crane_total_dist_bays"]),
                "wait_delta": res["weighted_wait_total"] - s1["weighted_wait_total"],
            }
    else:
        t_cap = float(res.get("solve_time_s", MILP_STAGE1_LIMIT_S))
        res = q1.solve_large_scale_jit_ga(
            heats,
            pop_size=GA_POP_SIZE,
            n_gen=GA_N_GEN,
            step_candidates=GA_STEPS,
            repair_iters=GA_REPAIR_ITERS,
        )
        res["solve_time_s"] = round(t_cap + float(res.get("solve_time_s", 0.0)), 3)
        solver_type = "JIT+GA_Fallback"
        mip_gap = None

    feas = res.get("feasibility_report", q1.verify_schedule_feasibility(heats, res))
    opt_breaks = int(feas.get("cast_breaks", res.get("cast_breaks", 0)))
    safe_ok = (feas.get("crane_crossings", 1) == 0 and feas.get("machine_overlaps", 1) == 0)

    w_row = {
        "win_id": f"W{wid:02d}",
        "window_8h_id": int(wid),
        "t_start": t_start_str,
        "n_heats": len(heats),
        "n_cast_links": int(sum(1 for h in heats if h.same_cast_prev >= 0)),
        "solver_type": solver_type,
        "feasible_hard_safety": bool(safe_ok),
        "zero_break_feasible": bool(feas.get("all_ok", False)),
        "solve_time_s": float(res.get("solve_time_s", 0.0)),
        "mip_gap": round(mip_gap, 5) if mip_gap is not None else None,
        "hist_cast_breaks": hist_breaks,
        "opt_cast_breaks": opt_breaks,
        "crane_crossings": int(feas.get("crane_crossings", -1)),
        "machine_overlaps": int(feas.get("machine_overlaps", -1)),
        "seq_violations": int(feas.get("seq_violations", -1)),
        "temp_violations": int(feas.get("temp_violations", -1)),
        "hist_heavy_wait_min": round(hist_heavy, 2),
        "hist_empty_wait_min": round(hist_empty, 2),
        "hist_weighted_wait_min": round(hist_weighted, 2),
        "opt_heavy_wait_min": float(res.get("heavy_wait_total", 0.0)),
        "opt_empty_wait_min": float(res.get("empty_wait_total", 0.0)),
        "opt_weighted_wait_min": float(res.get("weighted_wait_total", 0.0)),
        "wait_reduction_pct": round(100.0 * (hist_weighted - float(res.get("weighted_wait_total", 0.0))) / max(1e-6, hist_weighted), 2),
        "crane_empty_time_min": float(res.get("crane_empty_time", 0.0)),
        "crane_total_time_min": float(res.get("crane_total_time", 0.0)),
    }

    gantt_w18_payload = None
    if wid == 18:
        base_gantt = [
            {
                "heat_id": h.heat_id, "bof": h.bof, "cc": h.cc, "cast_id": h.cast_id, "route": h.route,
                "lf_machine": "1#LF" if h.orig_lf == 1 else "3#LF" if "LF" in h.route else None,
                "rh_machine": "1#RH" if h.orig_rh == 1 else "2#RH" if "RH" in h.route else None,
                "bof_s": round(h.hist_bof_start, 2), "bof_e": round(h.hist_bof_end, 2),
                "cc_s": round(h.hist_cc_start, 2), "cc_e": round(h.hist_cc_end, 2),
                "heavy_wait": round(h.hist_heavy_wait, 2), "empty_wait": round(h.hist_empty_wait, 2),
            }
            for h in heats
        ]
        traj = q1.reconstruct_crane_trajectories(res.get("crane_tasks", []), dt=0.5)
        gantt_w18_payload = {
            "win_id": "W18",
            "t_start": t_start_str,
            "solver_type": solver_type,
            "station_coords": q1.STATION_COORD,
            "baseline_heats": base_gantt,
            "schedule": res,
            "crane_trajectories": traj,
        }

    return w_row, s2_diff, gantt_w18_payload


def run_e3_all52():
    t_wall0 = time.perf_counter()
    df = load_all52_dataframe()
    meds = q1._compute_empirical_durations(df)
    n_workers = min(4, os.cpu_count() or 2)
    print(f"[E3] Loaded {len(df)} heats across {df['window_8h_id'].nunique()} windows; running {n_workers} parallel workers (MILP {MILP_STAGE1_LIMIT_S}s+{MILP_STAGE2_LIMIT_S}s, GA {GA_POP_SIZE}x{GA_N_GEN})...", flush=True)

    tasks_args = []
    for wid in range(52):
        sub = df[df["window_8h_id"] == wid]
        heats = build_heats_for_subset(sub, meds)
        tasks_args.append((wid, str(sub["出钢结束时间"].min()), heats))

    results_by_wid = {}
    stage2_diffs = []
    gantt_w18_payload = None

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_solve_single_window_worker, a): a[0] for a in tasks_args}
        for fut in as_completed(futs):
            wid = futs[fut]
            w_row, s2_diff, w18_pay = fut.result()
            results_by_wid[wid] = w_row
            if s2_diff is not None:
                stage2_diffs.append(s2_diff)
            if w18_pay is not None:
                gantt_w18_payload = w18_pay
            print(
                f"[E3] W{wid:02d} H={w_row['n_heats']:2d} {w_row['solver_type']:15s} t={w_row['solve_time_s']:5.2f}s "
                f"W={w_row['opt_weighted_wait_min']:6.1f} vs {w_row['hist_weighted_wait_min']:6.1f} (-{w_row['wait_reduction_pct']:5.1f}%) "
                f"breaks={w_row['opt_cast_breaks']}->{w_row['hist_cast_breaks']} cross={w_row['crane_crossings']} ovlp={w_row['machine_overlaps']}",
                flush=True,
            )

    per_window = [results_by_wid[wid] for wid in range(52)]
    milp_rows = [r for r in per_window if r["solver_type"] == "HiGHS_MILP"]
    gaps = [r["mip_gap"] for r in milp_rows if r["mip_gap"] is not None]
    times_all = [r["solve_time_s"] for r in per_window]
    times_milp = [r["solve_time_s"] for r in milp_rows]

    hist_w_mean = float(np.mean([r["hist_weighted_wait_min"] for r in per_window]))
    opt_w_mean = float(np.mean([r["opt_weighted_wait_min"] for r in per_window]))
    hist_h_mean = float(np.mean([r["hist_heavy_wait_min"] for r in per_window]))
    opt_h_mean = float(np.mean([r["opt_heavy_wait_min"] for r in per_window]))
    hist_e_mean = float(np.mean([r["hist_empty_wait_min"] for r in per_window]))
    opt_e_mean = float(np.mean([r["opt_empty_wait_min"] for r in per_window]))

    tot_hist_breaks = int(sum(r["hist_cast_breaks"] for r in per_window))
    tot_opt_breaks = int(sum(r["opt_cast_breaks"] for r in per_window))

    e3_metrics = {
        "n_windows": len(per_window),
        "total_heats_covered": int(sum(r["n_heats"] for r in per_window)),
        "milp_time_limit_s": MILP_STAGE1_LIMIT_S,
        "stage2_time_limit_s": MILP_STAGE2_LIMIT_S,
        "ga_pop_size": GA_POP_SIZE,
        "ga_n_gen": GA_N_GEN,
        "parallel_workers": n_workers,
        "total_runtime_s": round(float(time.perf_counter() - t_wall0), 2),
        "coverage_summary": {
            "milp_direct_count": len(milp_rows),
            "milp_direct_rate_pct": round(100.0 * len(milp_rows) / len(per_window), 2),
            "jit_ga_fallback_count": len(per_window) - len(milp_rows),
            "overall_feasible_count": int(sum(1 for r in per_window if r["feasible_hard_safety"])),
            "overall_feasible_rate_pct": round(100.0 * sum(1 for r in per_window if r["feasible_hard_safety"]) / len(per_window), 2),
            "zero_break_windows": int(sum(1 for r in per_window if r["opt_cast_breaks"] == 0)),
        },
        "solve_time_stats": {
            "all_mean_s": round(float(np.mean(times_all)), 3),
            "all_median_s": round(float(np.median(times_all)), 3),
            "all_p90_s": round(float(np.percentile(times_all, 90)), 3),
            "all_max_s": round(float(np.max(times_all)), 3),
            "milp_mean_s": round(float(np.mean(times_milp)), 3) if times_milp else None,
        },
        "mip_gap_stats": {
            "n_milp": len(gaps),
            "mean": round(float(np.mean(gaps)), 5) if gaps else None,
            "median": round(float(np.median(gaps)), 5) if gaps else None,
            "p25": round(float(np.percentile(gaps, 25)), 5) if gaps else None,
            "p75": round(float(np.percentile(gaps, 75)), 5) if gaps else None,
            "max": round(float(np.max(gaps)), 5) if gaps else None,
        },
        "waiting_summary": {
            "hist_weighted_mean_min": round(hist_w_mean, 2),
            "opt_weighted_mean_min": round(opt_w_mean, 2),
            "weighted_wait_reduction_pct": round(100.0 * (hist_w_mean - opt_w_mean) / max(1e-6, hist_w_mean), 2),
            "hist_heavy_mean_min": round(hist_h_mean, 2),
            "opt_heavy_mean_min": round(opt_h_mean, 2),
            "heavy_wait_reduction_pct": round(100.0 * (hist_h_mean - opt_h_mean) / max(1e-6, hist_h_mean), 2),
            "hist_empty_mean_min": round(hist_e_mean, 2),
            "opt_empty_mean_min": round(opt_e_mean, 2),
        },
        "cast_breaks_summary": {
            "total_hist_cast_breaks": tot_hist_breaks,
            "total_opt_cast_breaks": tot_opt_breaks,
            "cast_break_reduction_pct": round(100.0 * (tot_hist_breaks - tot_opt_breaks) / max(1, tot_hist_breaks), 2),
        },
        "stage2_biobjective_summary": {
            "n_stage2_windows": len(stage2_diffs),
            "mean_empty_time_reduction_pct": round(float(np.mean([d["empty_red_pct"] for d in stage2_diffs])), 2) if stage2_diffs else 0.0,
            "mean_total_dist_reduction_pct": round(float(np.mean([d["dist_red_pct"] for d in stage2_diffs])), 2) if stage2_diffs else 0.0,
            "mean_wait_delta_min": round(float(np.mean([d["wait_delta"] for d in stage2_diffs])), 3) if stage2_diffs else 0.0,
        },
        "safety_verification": {
            "total_crane_crossings": int(sum(r["crane_crossings"] for r in per_window)),
            "total_machine_overlaps": int(sum(r["machine_overlaps"] for r in per_window)),
            "total_seq_violations": int(sum(r["seq_violations"] for r in per_window)),
            "total_temp_violations": int(sum(r["temp_violations"] for r in per_window)),
            "all_52_safe": bool(all(r["feasible_hard_safety"] for r in per_window)),
        },
        "per_window": per_window,
    }

    with open(WORK_DIR / "e3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(e3_metrics, f, ensure_ascii=False, indent=2, allow_nan=False)
    if gantt_w18_payload is not None:
        with open(WORK_DIR / "gantt_W18.json", "w", encoding="utf-8") as f:
            json.dump(gantt_w18_payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(
        f"[E3 DONE] {e3_metrics['n_windows']}/52 covered ({e3_metrics['total_heats_covered']} heats), "
        f"MILP direct={e3_metrics['coverage_summary']['milp_direct_count']}/52 ({e3_metrics['coverage_summary']['milp_direct_rate_pct']}%), "
        f"W_wait={opt_w_mean:.1f} vs {hist_w_mean:.1f} (-{e3_metrics['waiting_summary']['weighted_wait_reduction_pct']}%), "
        f"breaks={tot_opt_breaks}->{tot_hist_breaks}, cross={e3_metrics['safety_verification']['total_crane_crossings']}, "
        f"ovlp={e3_metrics['safety_verification']['total_machine_overlaps']} in {e3_metrics['total_runtime_s']}s",
        flush=True,
    )
    return e3_metrics


if __name__ == "__main__":
    run_e3_all52()
