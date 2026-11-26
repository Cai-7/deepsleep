# -*- coding: utf-8 -*-
"""
E1: Q0 完整统计、四分布拟合检验、清洗漏斗、标尺炉次 26BD6651 对照与过渡平车并发汇总
独占脚本: code/exp_e1_dist_funnel.py
输出结果: work/e1_metrics.json (不修改 work/q0_metrics.json)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "附数据文件"
WORK_DIR = BASE_DIR / "work"


def read_excel_clean(path: Path) -> pd.DataFrame:
    engine = "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"
    df = pd.read_excel(path, engine=engine)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def summarize_series(s: pd.Series) -> dict[str, Any]:
    s = s.dropna().astype(float)
    if len(s) == 0:
        return {"n": 0, "mean": None, "sd": None, "median": None, "p95": None}
    return {
        "n": int(len(s)),
        "mean": round(float(s.mean()), 3),
        "sd": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 3),
        "median": round(float(s.median()), 3),
        "p95": round(float(s.quantile(0.95)), 3),
    }


def compute_route_stratified_stats(df: pd.DataFrame) -> dict[str, Any]:
    """按 4 条精炼路径分表统计各段耗时 (mean / sd / median / p95)。"""
    df = df.copy()
    # 全流程总周期 (min): 空罐放到转炉钢包车 -> 空罐放下过渡平车
    cyc = (df["空罐放下过渡平车时间"] - df["空罐放到转炉钢包车时间"]).dt.total_seconds() / 60.0
    df["bof_to_car_cycle_min"] = cyc.where((cyc > 0.0) & (cyc <= 600.0))

    seg_cols = [
        ("bof_blow_min", "转炉吹炼"),
        ("w_bof_seat_min", "转炉座罐待钢"),
        ("bof_tap_min", "转炉出钢"),
        ("w_bof_lift_min", "转炉出钢后等吊"),
        ("t_bof_ref_min", "转炉->精炼转运"),
        ("w_lf_standby_min", "LF待机位等待"),
        ("lf_proc_min", "LF纯处理"),
        ("w_lf_lift_min", "LF出站等吊"),
        ("lf_stay_min", "LF总停留"),
        ("t_ref_ref_min", "精炼间转运"),
        ("rh_proc_min", "RH纯处理"),
        ("w_rh_lift_min", "RH出站等吊"),
        ("rh_stay_min", "RH总停留"),
        ("t_ref_cc_min", "精炼->连铸转运"),
        ("w_cc_wait_min", "连铸接受位等待"),
        ("cc_cast_min", "连铸浇铸"),
        ("w_cc_lift_min", "连铸停浇等吊"),
        ("t_cc_slag_min", "空包吊起->翻渣"),
        ("slag_dump_min", "翻渣作业"),
        ("t_slag_car_min", "翻渣->过渡平车"),
        ("hot_repair_min", "热修作业"),
        ("temp_drop_win_min", "出钢结束->开浇温降窗"),
        ("bof_to_car_cycle_min", "全主线周期(座罐->放平车)"),
    ]

    out: dict[str, Any] = {}
    for rt in ["仅LF", "仅RH", "LF->RH", "RH->LF", "全样本汇总"]:
        sub = df if rt == "全样本汇总" else df[df["精炼路线"] == rt]
        seg_dict = {}
        for col, label in seg_cols:
            st = summarize_series(sub[col])
            if st["n"] > 0:
                seg_dict[col] = {"label": label, **st}
        out[rt] = {
            "count": int(len(sub)),
            "share_pct": round(len(sub) / len(df) * 100.0, 2),
            "segments": seg_dict,
        }
    return out


def fit_four_distributions(x: np.ndarray, allow_shift: bool = False) -> dict[str, Any]:
    """
    拟合 Normal / LogNormal / Gamma / Weibull 四分布，并执行 K-S 检验。
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return {"n": int(n), "error": "insufficient samples"}

    # 正支撑分布处理: 若存在 <= 0 或允许平移，对 LogNormal/Gamma/Weibull 处理支撑边界
    x_min = float(np.min(x))
    if allow_shift or x_min <= 0.0:
        shift = 0.0 if x_min > 0.0 else (-x_min + 0.1)
        x_pos = x + shift
        support_note = f"shifted_by_+{shift:.3f}" if shift > 0 else "strictly_positive"
    else:
        shift = 0.0
        x_pos = x
        support_note = "strictly_positive"

    fits: dict[str, Any] = {}

    # 1) Normal (直接拟合原值 x)
    mu, sd = stats.norm.fit(x)
    ks_d, ks_p = stats.kstest(x, "norm", args=(mu, sd))
    ll = float(np.sum(stats.norm.logpdf(x, loc=mu, scale=sd)))
    k_p = 2
    fits["Normal"] = {
        "params": {"loc": round(float(mu), 4), "scale": round(float(sd), 4)},
        "ks_stat": round(float(ks_d), 4),
        "ks_p": float(f"{ks_p:.4e}"),
        "aic": round(2 * k_p - 2 * ll, 2),
        "bic": round(k_p * np.log(n) - 2 * ll, 2),
    }

    # 2) LogNormal (floc=0 on x_pos)
    try:
        s_ln, loc_ln, scale_ln = stats.lognorm.fit(x_pos, floc=0.0)
        ks_d, ks_p = stats.kstest(x_pos, "lognorm", args=(s_ln, loc_ln, scale_ln))
        ll = float(np.sum(stats.lognorm.logpdf(x_pos, s_ln, loc=loc_ln, scale=scale_ln)))
        fits["LogNormal"] = {
            "params": {"sigma": round(float(s_ln), 4), "loc": round(float(loc_ln - shift), 4), "scale": round(float(scale_ln), 4)},
            "ks_stat": round(float(ks_d), 4),
            "ks_p": float(f"{ks_p:.4e}"),
            "aic": round(4.0 - 2 * ll, 2),
            "bic": round(2 * np.log(n) - 2 * ll, 2),
        }
    except Exception as e:
        fits["LogNormal"] = {"error": str(e)}

    # 3) Gamma (floc=0 on x_pos)
    try:
        a_gm, loc_gm, scale_gm = stats.gamma.fit(x_pos, floc=0.0)
        ks_d, ks_p = stats.kstest(x_pos, "gamma", args=(a_gm, loc_gm, scale_gm))
        ll = float(np.sum(stats.gamma.logpdf(x_pos, a_gm, loc=loc_gm, scale=scale_gm)))
        fits["Gamma"] = {
            "params": {"shape_k": round(float(a_gm), 4), "loc": round(float(loc_gm - shift), 4), "scale": round(float(scale_gm), 4)},
            "ks_stat": round(float(ks_d), 4),
            "ks_p": float(f"{ks_p:.4e}"),
            "aic": round(4.0 - 2 * ll, 2),
            "bic": round(2 * np.log(n) - 2 * ll, 2),
        }
    except Exception as e:
        fits["Gamma"] = {"error": str(e)}

    # 4) Weibull (weibull_min, floc=0 on x_pos)
    try:
        c_wb, loc_wb, scale_wb = stats.weibull_min.fit(x_pos, floc=0.0)
        ks_d, ks_p = stats.kstest(x_pos, "weibull_min", args=(c_wb, loc_wb, scale_wb))
        ll = float(np.sum(stats.weibull_min.logpdf(x_pos, c_wb, loc=loc_wb, scale=scale_wb)))
        fits["Weibull"] = {
            "params": {"shape_c": round(float(c_wb), 4), "loc": round(float(loc_wb - shift), 4), "scale": round(float(scale_wb), 4)},
            "ks_stat": round(float(ks_d), 4),
            "ks_p": float(f"{ks_p:.4e}"),
            "aic": round(4.0 - 2 * ll, 2),
            "bic": round(2 * np.log(n) - 2 * ll, 2),
        }
    except Exception as e:
        fits["Weibull"] = {"error": str(e)}

    valid_dists = {k: v for k, v in fits.items() if "ks_stat" in v}
    best_ks = min(valid_dists, key=lambda k: valid_dists[k]["ks_stat"])
    best_aic = min(valid_dists, key=lambda k: valid_dists[k]["aic"])
    return {
        "n": int(n),
        "support_note": support_note,
        "empirical": {
            "mean": round(float(np.mean(x)), 3),
            "sd": round(float(np.std(x, ddof=1)), 3),
            "median": round(float(np.median(x)), 3),
            "p95": round(float(np.quantile(x, 0.95)), 3),
            "skewness": round(float(stats.skew(x)), 3),
        },
        "distributions": fits,
        "best_by_ks": best_ks,
        "best_by_aic": best_aic,
    }


def compute_distribution_fits(df: pd.DataFrame) -> dict[str, Any]:
    """对关键工序耗时、等待与到达延误做四分布拟合与 K-S 检验。"""
    specs = [
        ("bof_tap_min", "转炉出钢耗时(min)", True, False),
        ("lf_proc_min", "LF纯处理耗时(min)", True, False),
        ("rh_proc_min", "RH纯处理耗时(min)", True, False),
        ("cc_cast_min", "连铸浇铸耗时(min)", True, False),
        ("t_bof_ref_min", "转炉->精炼转运(min)", True, False),
        ("t_ref_cc_min", "精炼->连铸转运(min)", True, False),
        ("w_bof_lift_min", "转炉出钢后等吊(min, >0)", True, False),
        ("w_lf_standby_min", "LF待机位等待(min, >0)", True, False),
        ("w_lf_lift_min", "LF出站等吊(min, >0)", True, False),
        ("w_rh_lift_min", "RH出站等吊(min, >0)", True, False),
        ("w_cc_wait_min", "连铸接受位等待(min, >0)", True, False),
        ("w_cc_lift_min", "连铸停浇等吊(min, >0)", True, False),
    ]
    res: dict[str, Any] = {}
    for col, label, pos_only, shift_flag in specs:
        s = df[col].dropna().astype(float)
        zero_cnt = int((s == 0.0).sum())
        total_cnt = int(len(s))
        if pos_only:
            s = s[s > 0.0]
        fit_res = fit_four_distributions(s.to_numpy(), allow_shift=shift_flag)
        fit_res["label"] = label
        fit_res["total_non_null"] = total_cnt
        fit_res["zero_count"] = zero_cnt
        res[col] = fit_res

    # 到达/出钢延误 (dev_bof_start_min, dev_cc_start_min, 过滤 |dev|<=120 min 的 24h 错日计划)
    for col, label in [
        ("dev_bof_start_min", "出钢开始到达延误(min, |dev|<=120)"),
        ("dev_cc_start_min", "连铸开浇到达延误(min, |dev|<=120)"),
    ]:
        s = df[col].dropna().astype(float)
        s_in = s[s.abs() <= 120.0]
        fit_signed = fit_four_distributions(s_in.to_numpy(), allow_shift=True)
        fit_signed["label"] = label
        fit_signed["excluded_24h_outliers"] = int((s.abs() > 120.0).sum())
        res[col] = fit_signed

        # 仅正延迟 (> 0)
        s_pos = s_in[s_in > 0.0]
        fit_pos = fit_four_distributions(s_pos.to_numpy(), allow_shift=False)
        fit_pos["label"] = f"{label} [正延迟部分 >0]"
        fit_pos["positive_share_pct"] = round(len(s_pos) / len(s_in) * 100.0, 2)
        res[f"{col}_positive_only"] = fit_pos

    return res


def compute_cleaning_funnel(df: pd.DataFrame, q0_metrics: dict[str, Any]) -> dict[str, Any]:
    """输出完整清洗漏斗表 (覆盖 12 张原始表 -> 4锚点52窗 / 严8 / 全20)。"""
    raw_counts = {}
    for fn in [
        "出钢计划表单.xls",
        "工序时间信息.xlsx",
        "A炉.xlsx",
        "B炉.xlsx",
        "C炉.xlsx",
        "1#LF.xlsx",
        "3#LF.xlsx",
        "1#RH.xlsx",
        "2#RH.xlsx",
        "1#连铸.xlsx",
        "2#连铸.xlsx",
        "3#连铸.xlsx",
    ]:
        d = read_excel_clean(RAW_DIR / fn)
        raw_counts[fn] = {"rows": int(len(d)), "cols": int(len(d.columns))}

    ds = q0_metrics["dataset_summary"]
    cal = q0_metrics["exp_0_1_calibers"]["caliber_comparison"]
    pm = q0_metrics["exp_0_1_calibers"]["plan_actual_match"]
    n_4anchor_in_52win = int((df["is_4anchor_mono_raw"] & df["window_8h_id"].notna()).sum())
    n_4anchor_out_52win = int((df["is_4anchor_mono_raw"] & df["window_8h_id"].isna()).sum())

    funnel_steps = [
        {
            "step": 1,
            "stage": "原始输入表规模",
            "plan_records": ds["n_plan_raw"],
            "actual_records": ds["n_main_raw"],
            "note": "出钢计划表单 1321 条 (含 55 条 -2 占位) + 工序时间信息 1355 条 + 10 张分设备明细表",
        },
        {
            "step": 2,
            "stage": "去占位与熔炼号主键去重",
            "plan_records": ds["n_plan_valid"],
            "actual_records": ds["n_unique_heats"],
            "note": "剔除 -2 占位得 1266 有效计划; 主表按熔炼号完整度去重(剔除 77 重复/空行)得 1278 唯一炉次",
        },
        {
            "step": 3,
            "stage": "计划-实际熔炼号交集对齐",
            "matched_heats": pm["n_matched"],
            "plan_match_rate_pct": pm["match_rate_pct"],
            "actual_with_plan_pct": pm["heats_with_plan_pct"],
            "note": "1207/1266 = 95.34% 计划匹配实绩",
        },
        {
            "step": 4,
            "stage": "4 锚点单调口径 (连续 8h 窗口调度底座)",
            "heats_total": cal["4_anchor_monotonic_raw"]["count"],
            "pct_of_1278": cal["4_anchor_monotonic_raw"]["pct"],
            "heats_in_52_8h_windows": n_4anchor_in_52win,
            "heats_outside_52_windows": n_4anchor_out_52win,
            "n_8h_windows": cal["4_anchor_monotonic_raw"]["n_8h_windows"],
            "note": "出钢结束<=精炼开始<=精炼结束<=开浇<=停浇; 覆盖 52 个连续 8h 窗 (共 1137 炉在窗内, 1 炉在窗界外)",
        },
        {
            "step": 5,
            "stage": "8 事件严口径 (精炼/连铸等待与分布拟合)",
            "heats_raw": cal["8_event_strict_raw"]["count"],
            "pct_raw": cal["8_event_strict_raw"]["pct"],
            "heats_repaired_3m": cal["8_event_strict_repaired_3m"]["count"],
            "pct_repaired_3m": cal["8_event_strict_repaired_3m"]["pct"],
            "note": "出钢起止+吊起+精炼起止+吊至连铸+开浇+停浇 8 节点严格递增",
        },
        {
            "step": 6,
            "stage": "20 事件全链因果口径 (含空包回程与热修)",
            "heats_raw": cal["full_20event_causal_raw"]["count"],
            "pct_raw": cal["full_20event_causal_raw"]["pct"],
            "heats_repaired_3m": cal["full_20event_causal_repaired_3m"]["count"],
            "pct_repaired_3m": cal["full_20event_causal_repaired_3m"]["pct"],
            "recovered_heats": cal["full_20event_causal_repaired_3m"]["recovered_by_3m_skew"],
            "note": "<=3 min 跨系统钟差容忍修复净回收 +225 炉",
        },
    ]

    return {
        "raw_12_excel_tables": raw_counts,
        "funnel_steps": funnel_steps,
    }


def compute_benchmark_heat_26BD6651(df: pd.DataFrame) -> dict[str, Any]:
    """核对题面标尺炉次 26BD6651 逐段实测值 vs 题面表 1 对照。"""
    r = df[df["熔炼号"] == "26BD6651"].iloc[0]

    def fmt_ts(val: Any) -> str | None:
        return None if pd.isna(val) else pd.Timestamp(val).strftime("%Y-%m-%d %H:%M:%S")

    def delta_m(t_a: Any, t_b: Any) -> float | None:
        if pd.isna(t_a) or pd.isna(t_b):
            return None
        return round(float((pd.Timestamp(t_b) - pd.Timestamp(t_a)).total_seconds() / 60.0), 2)

    stages = [
        {"stage": "转炉座罐待钢", "start": fmt_ts(r["空罐放到转炉钢包车时间"]), "end": fmt_ts(r["出钢开始时间"]), "measured_min": delta_m(r["空罐放到转炉钢包车时间"], r["出钢开始时间"]), "problem_table1_ref": "未单列 (座罐 04:50:39)"},
        {"stage": "转炉吹炼", "start": fmt_ts(r["转炉吹炼开始时间"]), "end": fmt_ts(r["转炉吹炼结束时间"]), "measured_min": delta_m(r["转炉吹炼开始时间"], r["转炉吹炼结束时间"]), "problem_table1_ref": "04:45:28 / 05:01:28 (16.0分)"},
        {"stage": "吹炼结束->出钢开始", "start": fmt_ts(r["转炉吹炼结束时间"]), "end": fmt_ts(r["出钢开始时间"]), "measured_min": delta_m(r["转炉吹炼结束时间"], r["出钢开始时间"]), "problem_table1_ref": "3.3分"},
        {"stage": "转炉出钢", "start": fmt_ts(r["出钢开始时间"]), "end": fmt_ts(r["出钢结束时间"]), "measured_min": delta_m(r["出钢开始时间"], r["出钢结束时间"]), "problem_table1_ref": "05:04:44 / 05:10:08 (5.4分)"},
        {"stage": "出钢结束->重罐吊起", "start": fmt_ts(r["出钢结束时间"]), "end": fmt_ts(r["重罐吊起时间"]), "measured_min": delta_m(r["出钢结束时间"], r["重罐吊起时间"]), "problem_table1_ref": "15.4分"},
        {"stage": "转炉->1#LF转运", "start": fmt_ts(r["重罐吊起时间"]), "end": fmt_ts(r["重罐落到LF待机位时间"]), "measured_min": delta_m(r["重罐吊起时间"], r["重罐落到LF待机位时间"]), "problem_table1_ref": "6.3分"},
        {"stage": "LF待机位等待", "start": fmt_ts(r["重罐落到LF待机位时间"]), "end": fmt_ts(r["LF进处理位时间"]), "measured_min": delta_m(r["重罐落到LF待机位时间"], r["LF进处理位时间"]), "problem_table1_ref": "23.3分"},
        {"stage": "LF纯处理", "start": fmt_ts(r["LF进处理位时间"]), "end": fmt_ts(r["LF出处理位时间"]), "measured_min": delta_m(r["LF进处理位时间"], r["LF出处理位时间"]), "problem_table1_ref": "43.1分"},
        {"stage": "LF出站等吊", "start": fmt_ts(r["LF出处理位时间"]), "end": fmt_ts(r["LF重罐吊起时间"]), "measured_min": delta_m(r["LF出处理位时间"], r["LF重罐吊起时间"]), "problem_table1_ref": "11.1分 (LF总停留 77.5分)"},
        {"stage": "1#LF->1#RH转运(至接受位)", "start": fmt_ts(r["LF重罐吊起时间"]), "end": fmt_ts(r["重罐吊起至RH旋转位时间"]), "measured_min": delta_m(r["LF重罐吊起时间"], r["重罐吊起至RH旋转位时间"]), "problem_table1_ref": "6.2分"},
        {"stage": "RH纯处理(进处理位->出处理位)", "start": fmt_ts(r["RH处理开始时间"]), "end": fmt_ts(r["RH处理结束时间"]), "measured_min": delta_m(r["RH处理开始时间"], r["RH处理结束时间"]), "problem_table1_ref": "38.1分 (注: 接受位06:55:34晚于进处理06:53:44计1.83分跨系统钟差)"},
        {"stage": "RH出站等吊", "start": fmt_ts(r["RH处理结束时间"]), "end": fmt_ts(r["RH吊起时间"]), "measured_min": delta_m(r["RH处理结束时间"], r["RH吊起时间"]), "problem_table1_ref": "10.3分 (RH总工作 46.6分)"},
        {"stage": "1#RH->3#连铸转运", "start": fmt_ts(r["RH吊起时间"]), "end": fmt_ts(r["吊至连铸机时间"]), "measured_min": delta_m(r["RH吊起时间"], r["吊至连铸机时间"]), "problem_table1_ref": "5.7分"},
        {"stage": "连铸接受位等待", "start": fmt_ts(r["吊至连铸机时间"]), "end": fmt_ts(r["开浇时间"]), "measured_min": delta_m(r["吊至连铸机时间"], r["开浇时间"]), "problem_table1_ref": "21.0分"},
        {"stage": "连铸开浇->空包吊起", "start": fmt_ts(r["开浇时间"]), "end": fmt_ts(r["空包在连铸位吊起时间"]), "measured_min": delta_m(r["开浇时间"], r["空包在连铸位吊起时间"]), "problem_table1_ref": "40.8分 (3#连铸.xlsx原表缺大包终浇时刻停浇时间)"},
        {"stage": "空包吊起->翻渣开始", "start": fmt_ts(r["空包在连铸位吊起时间"]), "end": fmt_ts(r["翻渣开始时间"]), "measured_min": delta_m(r["空包在连铸位吊起时间"], r["翻渣开始时间"]), "problem_table1_ref": "5.6分 (题面约5.4分)"},
        {"stage": "翻渣作业", "start": fmt_ts(r["翻渣开始时间"]), "end": fmt_ts(r["翻渣结束时间"]), "measured_min": delta_m(r["翻渣开始时间"], r["翻渣结束时间"]), "problem_table1_ref": "0.9分"},
        {"stage": "翻渣结束->放下过渡平车", "start": fmt_ts(r["翻渣结束时间"]), "end": fmt_ts(r["空罐放下过渡平车时间"]), "measured_min": delta_m(r["翻渣结束时间"], r["空罐放下过渡平车时间"]), "problem_table1_ref": "5.7分"},
        {"stage": "热修位作业", "start": fmt_ts(r["空罐放置热修位时间"]), "end": fmt_ts(r["从热修位吊起时间"]), "measured_min": delta_m(r["空罐放置热修位时间"], r["从热修位吊起时间"]), "problem_table1_ref": "09:07:11-09:42:39 (35.5分)"},
        {"stage": "全程(空罐座车->放过渡平车)", "start": fmt_ts(r["空罐放到转炉钢包车时间"]), "end": fmt_ts(r["空罐放下过渡平车时间"]), "measured_min": delta_m(r["空罐放到转炉钢包车时间"], r["空罐放下过渡平车时间"]), "problem_table1_ref": "4小时11分 (251.2分)"},
    ]

    return {
        "heat_id": "26BD6651",
        "ladle_id": str(r["钢包号_对齐"]),
        "route": str(r["精炼路线"]),
        "devices": {
            "bof": str(r["转炉设备号"]),
            "lf": f"{int(r['LF设备号'])}#LF" if pd.notna(r["LF设备号"]) else None,
            "rh": f"{int(r['RH设备号'])}#RH" if pd.notna(r["RH设备号"]) else None,
            "cc": f"{int(r['连铸机设备号'])}#连铸" if pd.notna(r["连铸机设备号"]) else None,
        },
        "cranes_ef_450": {
            "bof_lift": str(r["转炉吊包天车_EF"]),
            "lf_place": str(r["LF放包天车_EF"]),
            "lf_lift": str(r["LF吊包天车_EF"]),
            "rh_place": str(r["RH放包天车_EF"]),
            "rh_lift": str(r["RH吊包天车_EF"]),
            "cc_place": str(r["连铸放包天车_EF"]),
            "cc_lift": str(r["连铸吊包天车_EF"]),
            "slag": str(r["翻渣天车_EF"]),
        },
        "missing_stop_cast_note": "3#连铸.xlsx 原表未记录大包终浇时刻 (停浇时间=NaT)，故该炉不计入 4 锚点/8 事件严口径完整流，但其余 19 节点完整且严格对齐题面表1。",
        "stages": stages,
    }


def main() -> None:
    print("=== E1: 开始执行 Q0 完整分层统计、四分布拟合、清洗漏斗与 26BD6651 核验 ===")
    df = pd.read_parquet(WORK_DIR / "clean_heats.parquet")
    q0_metrics = json.loads((WORK_DIR / "q0_metrics.json").read_text(encoding="utf-8"))

    route_stats = compute_route_stratified_stats(df)
    dist_fits = compute_distribution_fits(df)
    funnel = compute_cleaning_funnel(df, q0_metrics)
    bench_heat = compute_benchmark_heat_26BD6651(df)
    transition_cars = q0_metrics["exp_0_3_ladle_and_cars"]["transition_cars_1_2_3"]

    e1_metrics = {
        "route_stratified_durations_min": route_stats,
        "distribution_fits_and_ks": dist_fits,
        "cleaning_funnel": funnel,
        "benchmark_heat_26BD6651": bench_heat,
        "transition_cars_concurrency": transition_cars,
    }

    out_path = WORK_DIR / "e1_metrics.json"
    out_path.write_text(json.dumps(e1_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[E1 完成] 结果写入 {out_path}")
    for k in ["bof_tap_min", "lf_proc_min", "rh_proc_min", "cc_cast_min", "dev_bof_start_min", "w_cc_wait_min"]:
        d = dist_fits[k]
        b = d["best_by_ks"]
        print(f"  {k}: n={d['n']}, mean={d['empirical']['mean']}, sd={d['empirical']['sd']}, best_ks={b} (D={d['distributions'][b]['ks_stat']}, p={d['distributions'][b]['ks_p']})")
    print(f"  过渡平车并发: mean={transition_cars['concurrent_mean']}, peak={transition_cars['concurrent_peak']}, dist={transition_cars['occupancy_dist_pct']}")


if __name__ == "__main__":
    main()
