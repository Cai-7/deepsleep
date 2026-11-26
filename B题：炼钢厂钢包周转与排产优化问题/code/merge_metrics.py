# -*- coding: utf-8 -*-
"""
Merge and validate Q0, Q1, Q2, Q3 and E1, E3, E4, E5, E6 metrics into the
single source of truth: work/final_metrics.json
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = PROJECT_ROOT / "work"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sanitize_nans(obj: Any, path: str = "root", sanitized: list[str] | None = None) -> tuple[Any, list[str]]:
    if sanitized is None:
        sanitized = []
    if isinstance(obj, float):
        if math.isinf(obj):
            raise ValueError(f"Inf detected at {path}: {obj}")
        if math.isnan(obj):
            sanitized.append(path)
            return None, sanitized
        return obj, sanitized
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out[k], _ = sanitize_nans(v, f"{path}.{k}", sanitized)
        return out, sanitized
    if isinstance(obj, list):
        out_l = []
        for idx, v in enumerate(obj):
            val, _ = sanitize_nans(v, f"{path}[{idx}]", sanitized)
            out_l.append(val)
        return out_l, sanitized
    return obj, sanitized


def validate_trajectory_non_crossing(traj: dict[str, Any], sched: dict[str, Any]) -> dict[str, Any]:
    t_arr = traj.get("t", [])
    c4 = traj.get("4#450", [])
    c3 = traj.get("3#450", [])
    c5 = traj.get("5#450", [])
    n = min(len(t_arr), len(c4), len(c3), len(c5))
    crossings = 0
    for i in range(n):
        if not (c4[i] <= c3[i] + 1e-6 and c3[i] <= c5[i] + 1e-6):
            crossings += 1
    feas_rep = sched.get("feasibility_report", {})
    return {
        "trajectory_points": n,
        "trajectory_crossings": crossings,
        "feasible": bool(sched.get("feasible", False)),
        "feasibility_report": feas_rep,
    }


def main() -> None:
    q0_path = WORK_DIR / "q0_metrics.json"
    q1_path = WORK_DIR / "q1_metrics.json"
    q2_path = WORK_DIR / "q2_metrics.json"
    q3_path = WORK_DIR / "q3_metrics.json"
    q1_cache_path = WORK_DIR / "q1_schedule_cache.json"

    e1_path = WORK_DIR / "e1_metrics.json"
    e3_path = WORK_DIR / "e3_metrics.json"
    gantt_w18_path = WORK_DIR / "gantt_W18.json"
    e4_path = WORK_DIR / "e4_metrics.json"
    e5_e6_path = WORK_DIR / "e5_e6_metrics.json"

    required = [
        q0_path, q1_path, q2_path, q3_path, q1_cache_path,
        e1_path, e3_path, gantt_w18_path, e4_path, e5_e6_path,
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Missing required input file: {p}")

    q0 = load_json(q0_path)
    q1 = load_json(q1_path)
    q2 = load_json(q2_path)
    q3 = load_json(q3_path)
    q1_cache = load_json(q1_cache_path)

    e1 = load_json(e1_path)
    e3 = load_json(e3_path)
    gantt_w18 = load_json(gantt_w18_path)
    e4 = load_json(e4_path)
    e5_e6 = load_json(e5_e6_path)

    sanitized_paths: list[str] = []
    q0, _ = sanitize_nans(q0, "q0", sanitized_paths)
    q1, _ = sanitize_nans(q1, "q1", sanitized_paths)
    q2, _ = sanitize_nans(q2, "q2", sanitized_paths)
    q3, _ = sanitize_nans(q3, "q3", sanitized_paths)
    e1, _ = sanitize_nans(e1, "q0_stats", sanitized_paths)
    e3, _ = sanitize_nans(e3, "q1_bilevel_52w", sanitized_paths)
    e4, _ = sanitize_nans(e4, "q2_xgb_loop", sanitized_paths)
    e5_e6, _ = sanitize_nans(e5_e6, "e5_e6", sanitized_paths)

    e5 = e5_e6["E5_reseq_cap_pareto_extension"]
    e6 = e5_e6["E6_exogenous_ofat_sensitivity"]

    # Cross-module consistency checks
    tw_all = q0["waiting_decomposition"]["all_unique_heats"]["three_way_breakdown"]
    sum_hours = (
        tw_all["intra_process_wait_hours"]
        + tw_all["crane_queue_hours"]
        + tw_all["pure_transfer_hours"]
    )
    sum_pct = (
        tw_all["intra_process_wait_pct"]
        + tw_all["crane_queue_pct"]
        + tw_all["pure_transfer_pct"]
    )

    q1_batch = q1["exp_1_1_batch_milp"]
    q1_traj_check = validate_trajectory_non_crossing(
        q1_cache.get("crane_trajectories_milp", {}),
        q1_cache.get("milp_schedule", {}),
    )
    w18_traj_check = validate_trajectory_non_crossing(
        gantt_w18.get("crane_trajectories", {}),
        gantt_w18.get("schedule", {}),
    )
    q2_b_star = float(q2["exp_2_3_robust_buffer_cvar"]["optimal_b_star_min"])
    q3_b_star = float(q3["rolling_horizon_params"]["b_star_min"])
    e4_ov = e4["oof_prediction_performance"]["overall"]

    checks = {
        "q0_unique_heats_1278": q0["dataset_summary"]["n_unique_heats"] == 1278,
        "q0_ef_crane_order": q0["crane_roles_verified"]["ef_450_order_west_to_east"] == ["4#450", "3#450", "5#450"],
        "q0_three_way_hours_consistent": abs(sum_hours - tw_all["total_non_process_hours"]) < 0.05,
        "q0_three_way_pct_consistent": abs(sum_pct - 100.0) < 0.1,
        "q0_ladles_26": q0["exp_0_3_ladle_and_cars"]["total_unique_ladles_in_plant"] == 26,
        "q1_all_windows_feasible": q1["n_feasible_windows"] == q1["n_windows"] and q1["n_windows"] >= 5,
        "q1_zero_cast_breaks": q1_batch["total_milp_cast_breaks"] == 0,
        "q1_zero_crane_crossings": q1_batch["total_crane_crossings"] == 0,
        "q1_zero_machine_overlaps": q1_batch["total_machine_overlaps"] == 0,
        "q1_cache_traj_non_crossing": q1_traj_check["trajectory_crossings"] == 0,
        "q1_cache_feasible": q1_traj_check["feasible"] and q1_traj_check["feasibility_report"].get("all_ok", False),
        "q2_time_unit_minute": q2["meta"]["time_unit"] == "minute",
        "q2_q3_b_star_aligned": abs(q2_b_star - q3_b_star) < 1e-6 and bool(q3["rolling_horizon_params"]["q2_b_star_aligned"]),
        "q3_52_windows_1137_heats": (
            q3["exp_3_3_full_cycle_replay"]["n_windows"] == 52
            and q3["exp_3_3_full_cycle_replay"]["total_heats_replayed"] == 1137
        ),
        # New E1 / E3 / E4 / E5 / E6 checks
        "e1_funnel_6_steps_and_26BD6651": (
            len(e1["cleaning_funnel"]["funnel_steps"]) == 6
            and e1["benchmark_heat_26BD6651"]["heat_id"] == "26BD6651"
        ),
        "e3_52_windows_1137_heats_all_safe": (
            e3["n_windows"] == 52
            and e3["total_heats_covered"] == 1137
            and e3["coverage_summary"]["overall_feasible_count"] == 52
            and e3["safety_verification"]["total_crane_crossings"] == 0
            and e3["safety_verification"]["total_machine_overlaps"] == 0
            and e3["safety_verification"]["total_seq_violations"] == 0
        ),
        "e3_gantt_W18_feasible_non_crossing": (
            w18_traj_check["trajectory_crossings"] == 0
            and w18_traj_check["feasible"]
            and w18_traj_check["feasibility_report"].get("all_ok", False)
        ),
        "e4_oof_1254_hgbr_beats_baselines": (
            e4["meta"]["n_samples"] == 1254
            and e4_ov["hgbr_oof"]["rmse_min"] < e4_ov["caster_mean_baseline"]["rmse_min"] < e4_ov["global_mean_baseline"]["rmse_min"]
        ),
        "e5_5_caps_and_e6_ranking_preserved": (
            len(e5["all_52_windows_pareto_curve"]) == 5
            and bool(e6["global_robustness_verdict"]["all_strategy_rankings_preserved"])
        ),
    }
    all_passed = all(checks.values())
    if not all_passed:
        failed = [k for k, v in checks.items() if not v]
        raise AssertionError(f"Cross-module validation failed: {failed}")

    input_hashes = {}
    for p in required + [
        WORK_DIR / "q0_cache.json",
        WORK_DIR / "q2_cache.json",
        WORK_DIR / "q3_cache.json",
        WORK_DIR / "clean_heats.parquet",
    ]:
        if p.exists():
            rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
            input_hashes[rel] = sha256_file(p)

    # Headline summary for convenient lookup
    q1_abl = {row["layer"]: row for row in q1["exp_1_2_ablation"]}
    q2_u = q2["exp_2_3_robust_buffer_cvar"]
    q2_av = q2["exp_2_4_crane_avoidance_policy"]
    q3_rep = q3["exp_3_3_full_cycle_replay"]
    e4_b6 = e4["closed_loop_simulation_benefit"]["b_6"]
    e5_cap10 = next(r for r in e5["all_52_windows_pareto_curve"] if r["cap_pct"] == 10)

    final_metrics = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "project": "2027 UESTC MCM Practice Problem B - Steelmaking Ladle Turnover & Scheduling Optimization",
            "time_unit": "minute",
            "source_hashes_sha256": input_hashes,
            "validation_checks": checks,
            "all_checks_passed": all_passed,
            "sanitized_nan_to_null_paths": sanitized_paths,
            "q1_cache_check": q1_traj_check,
            "gantt_W18_check": w18_traj_check,
        },
        "cross_module_summary": {
            "n_unique_heats": q0["dataset_summary"]["n_unique_heats"],
            "n_4anchor_heats": q0["exp_0_1_calibers"]["caliber_comparison"]["4_anchor_monotonic_raw"]["count"],
            "n_strict8_repaired_heats": q0["exp_0_1_calibers"]["caliber_comparison"]["8_event_strict_repaired_3m"]["count"],
            "n_full20_repaired_heats": q0["exp_0_1_calibers"]["caliber_comparison"]["full_20event_causal_repaired_3m"]["count"],
            "plan_actual_match_rate_pct": q0["exp_0_1_calibers"]["plan_actual_match"]["match_rate_pct"],
            "ef_crane_mean_util_pct": q0["bottleneck_diagnostics"]["crane_utilization_pct"]["mean_3crane"],
            "queue_while_at_least_1_idle_pct": q0["bottleneck_diagnostics"]["queue_while_idle"]["at_least_1_idle_mid_pct"],
            "heavy_queue_overlap_empty_pct": q0["bottleneck_diagnostics"]["empty_vs_heavy_conflict"]["overlap_with_empty_return_pct"],
            "cc_early_arrival_same_seq_pct": q0["bottleneck_diagnostics"]["cc_early_arrival_mismatch"]["same_seq_early_arrival_pct"],
            "q1_n_windows": q1["n_windows"],
            "q1_mean_wait_reduction_pct": q1_batch["mean_wait_reduction_pct"],
            "q1_hist_cast_breaks": q1_batch["total_hist_cast_breaks"],
            "q1_milp_cast_breaks": q1_batch["total_milp_cast_breaks"],
            "q1_biobj_empty_time_reduction_pct": q1["exp_1_3_biobjective"]["mean_empty_time_reduction_pct"],
            "q1_biobj_total_dist_reduction_pct": q1["exp_1_3_biobjective"]["mean_total_dist_reduction_pct"],
            "q1_ablation_milp_cum_reduction_pct": q1_abl["+Exact MILP"]["cumulative_reduction_pct"],
            "q2_optimal_b_star_min": q2_b_star,
            "q2_b_star_cvar95_risk_min": q2_u["at_b_star"]["cvar95_effective_risk_min"],
            "q2_b_star_robust_obj_min": q2_u["at_b_star"]["robust_objective_min"],
            "q2_lookahead_conflict_wait_reduction_pct": q2_av["conflict_wait_reduction_pct"],
            "q2_lookahead_total_wait_reduction_pct": q2_av["total_wait_reduction_pct"],
            "q3_delta_trig_min": q3["rolling_horizon_params"]["delta_trig_min"],
            "q3_tier2_replay_wait_reduction_pct": q3_rep["tiers"]["Tier 2"]["mean_wait_reduction_pct"],
            "q3_tier3_replay_wait_reduction_pct": q3_rep["tiers"]["Tier 3"]["mean_wait_reduction_pct"],
            "q3_tier3_replay_reseq_pct": q3_rep["tiers"]["Tier 3"]["mean_reseq_pct"],
            "q3_tier3_replay_break_casts_reduced": q3_rep["tiers"]["Tier 3"]["total_break_casts_reduced"],
            "q3_tier3_replay_p95_ms": q3_rep["tiers"]["Tier 3"]["p95_solve_time_ms"],
            # E3 / E4 / E5 / E6 headline additions
            "e3_52w_milp_direct_count": e3["coverage_summary"]["milp_direct_count"],
            "e3_52w_milp_direct_rate_pct": e3["coverage_summary"]["milp_direct_rate_pct"],
            "e3_52w_wait_reduction_pct": e3["waiting_summary"]["weighted_wait_reduction_pct"],
            "e3_52w_cast_break_reduction_pct": e3["cast_breaks_summary"]["cast_break_reduction_pct"],
            "e4_oof_hgbr_rmse_min": round(e4_ov["hgbr_oof"]["rmse_min"], 4),
            "e4_oof_rmse_reduction_vs_global_pct": round(e4_ov["rmse_reduction_vs_global_pct"], 2),
            "e4_b6_cvar95_wait_reduction_vs_global_pct": round(e4_b6["improvement_hgbr_vs_global_mean_pct"]["cvar95_total_wait_pct"], 2),
            "e4_b6_break_prob_rel_reduction_vs_global_pct": round(e4_b6["improvement_hgbr_vs_global_mean_pct"]["cast_break_prob_rel_pct"], 2),
            "e5_52w_cap10_wait_reduction_pct": e5_cap10["mean_wait_reduction_pct"],
            "e5_52w_cap10_break_reduction_pct": e5_cap10["break_cast_reduction_pct"],
            "e6_all_strategy_rankings_preserved": bool(e6["global_robustness_verdict"]["all_strategy_rankings_preserved"]),
        },
        "q0": q0,
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "q0_stats": e1,
        "q1_bilevel_52w": e3,
        "q2_xgb_loop": e4,
        "q3_pareto_extended": e5,
        "verify_sensitivity": e6,
    }

    out_path = WORK_DIR / "final_metrics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"[OK] Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"[OK] All {len(checks)} cross-module checks passed:", json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
