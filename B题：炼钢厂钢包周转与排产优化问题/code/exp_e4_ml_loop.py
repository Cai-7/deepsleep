# -*- coding: utf-8 -*-
"""
E4 实验：ML 工期预测闭环收益检验 (code/exp_e4_ml_loop.py)

严格遵循交接计划书 E4 要求（所有时间单位严格为分钟，严禁信息泄露）：
1. 基于 work/clean_heats.parquet 使用 5 折分组交叉验证（GroupKFold by window_8h_id，
   确保同一 8h 窗口内所有炉次同进同出验证集，彻底杜绝泄露）训练 HistGradientBoostingRegressor
   预测连铸纯浇铸时长 cc_dur_pred；对比“全局均值”、“分铸机均值”与“HGBR 工况条件预测”
   在全量及 1#/2#/3# 铸机上的 5 折 OOF RMSE / MAE / R2。
2. 将 5 折 OOF cc_dur_pred 注入 Q2 Copula 蒙特卡洛仿真器（复用 Q2 分段梯形运动学、
   EF 3 台 450T 单轨不越车前瞻避让及高斯 Copula 联合延迟采样；在最优单边缓冲 b*=6.0 min
   与次优 b=9.0 min 下各跑 100 次分层全周期 MC），在完全同源真实执行 cc_dur_actual 下，
   实测对比“均值基线计划” vs “HGBR OOF 闭环计划”对 Mean Wait、CVaR(0.95) 与断浇概率的闭环改善幅度。

输出：
- work/e4_metrics.json（不覆盖 q2_metrics.json）
"""

from __future__ import annotations

import heapq
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "code"))
import exp_q2_robust as q2  # noqa: E402

SEED = 42
WORK_DIR = BASE_DIR / "work"
OUT_E4_PATH = WORK_DIR / "e4_metrics.json"


def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """构造连铸纯浇铸时长预测特征矩阵（仅使用开浇前可观测的工艺/计划/钢水特征）。"""
    work = df.copy()
    work["cc_cast_min"] = pd.to_numeric(work["cc_cast_min"], errors="coerce")
    valid = work["cc_cast_min"].notna() & (work["cc_cast_min"] >= 20.0) & (work["cc_cast_min"] <= 90.0)
    work = work[valid].copy().reset_index(drop=True)

    net_weight = pd.to_numeric(work["钢包车上重包重量"], errors="coerce") - pd.to_numeric(work["钢包车上空包重量"], errors="coerce")
    steel_wt = pd.to_numeric(work["cc_steel_weight"], errors="coerce").fillna(net_weight)

    cc_id = work["连铸机设备号"].apply(lambda v: q2._normalize_device_name(v, "CC"))
    cc_num = cc_id.map({"1#CC": 1.0, "2#CC": 2.0, "3#CC": 3.0}).fillna(2.0)

    spec_s = work["铸坯规格"].astype(str)
    spec_parts = spec_s.str.extract(r"(\d+)\*(\d+)")
    slab_thick = pd.to_numeric(spec_parts[0], errors="coerce")
    slab_width_plan = pd.to_numeric(spec_parts[1], errors="coerce")

    width_odd = pd.to_numeric(work["cc_width"], errors="coerce")
    width_even = pd.to_numeric(work["cc_width_even"], errors="coerce")
    speed_odd = pd.to_numeric(work["cc_speed"], errors="coerce")
    speed_even = pd.to_numeric(work["cc_speed_even"], errors="coerce")
    avg_width = pd.concat([width_odd, width_even], axis=1).mean(axis=1).fillna(slab_width_plan)
    avg_speed = pd.concat([speed_odd, speed_even], axis=1).mean(axis=1)
    phys_proxy = steel_wt / np.maximum(avg_width * avg_speed, 100.0)

    plan_s = pd.to_datetime(work.get("计划浇铸开始时间"), errors="coerce")
    plan_e = pd.to_datetime(work.get("计划浇铸结束时间"), errors="coerce")
    plan_cc_dur = ((plan_e - plan_s).dt.total_seconds() / 60.0).where(lambda s: s.between(20.0, 90.0))

    X = pd.DataFrame({
        "cc_num": cc_num,
        "steel_wt": steel_wt,
        "hot_metal_wt": pd.to_numeric(work.get("铁水装入量"), errors="coerce"),
        "slab_thick": slab_thick,
        "cc_width_odd": width_odd,
        "cc_width_even": width_even,
        "avg_width": avg_width,
        "cc_speed_odd": speed_odd,
        "cc_speed_even": speed_even,
        "avg_speed": avg_speed,
        "phys_proxy": phys_proxy,
        "plan_cc_dur": plan_cc_dur,
        "route_code": work["精炼路线"].astype("category").cat.codes.astype(float),
        "bof_code": work["转炉设备号"].astype(str).astype("category").cat.codes.astype(float),
        "grade_code": work["牌号"].fillna("UNK").astype("category").cat.codes.astype(float),
        "shift_code": work["班次"].fillna("UNK").astype("category").cat.codes.astype(float),
    })
    y = work["cc_cast_min"].astype(float)
    work["cc_norm"] = cc_id
    return X, y, work


def run_5fold_oof(X: pd.DataFrame, y: pd.Series, work: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """执行 5 折窗口分组交叉验证（GroupKFold by window_8h_id），避免同窗口未来泄露。"""
    groups = work["window_8h_id"].fillna(-1).astype(int).to_numpy()
    gkf = GroupKFold(n_splits=5)

    pred_global = np.zeros(len(y), dtype=float)
    pred_caster = np.zeros(len(y), dtype=float)
    pred_hgbr = np.zeros(len(y), dtype=float)

    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        y_tr = y.iloc[tr_idx]
        g_mean = float(y_tr.mean())
        pred_global[val_idx] = g_mean

        cc_tr = work["cc_norm"].iloc[tr_idx]
        c_means = y_tr.groupby(cc_tr).mean().to_dict()
        pred_caster[val_idx] = work["cc_norm"].iloc[val_idx].map(c_means).fillna(g_mean).to_numpy()

        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_iter=300,
            max_depth=5,
            min_samples_leaf=20,
            l2_regularization=1.0,
            categorical_features=["cc_num", "route_code", "bof_code", "grade_code", "shift_code"],
            random_state=SEED + fold_idx,
        )
        model.fit(X.iloc[tr_idx], y_tr)
        pred_hgbr[val_idx] = model.predict(X.iloc[val_idx])

    oof_df = pd.DataFrame({
        "heat_id": work["熔炼号"].astype(str).str.strip(),
        "cc_norm": work["cc_norm"],
        "y_true": y.to_numpy(),
        "pred_global_mean": pred_global,
        "pred_caster_mean": pred_caster,
        "pred_hgbr_oof": pred_hgbr,
    })

    def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "n": int(len(y_true)),
            "rmse_min": float(root_mean_squared_error(y_true, y_pred)),
            "mae_min": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
            "p95_abs_err_min": float(np.quantile(np.abs(y_true - y_pred), 0.95)),
        }

    overall = {
        "global_mean_baseline": calc_metrics(oof_df["y_true"], oof_df["pred_global_mean"]),
        "caster_mean_baseline": calc_metrics(oof_df["y_true"], oof_df["pred_caster_mean"]),
        "hgbr_oof": calc_metrics(oof_df["y_true"], oof_df["pred_hgbr_oof"]),
    }
    overall["rmse_reduction_vs_global_pct"] = float(
        (overall["global_mean_baseline"]["rmse_min"] - overall["hgbr_oof"]["rmse_min"])
        / overall["global_mean_baseline"]["rmse_min"]
        * 100.0
    )
    overall["rmse_reduction_vs_caster_pct"] = float(
        (overall["caster_mean_baseline"]["rmse_min"] - overall["hgbr_oof"]["rmse_min"])
        / overall["caster_mean_baseline"]["rmse_min"]
        * 100.0
    )

    by_caster = {}
    for cc_name in ["1#CC", "2#CC", "3#CC"]:
        sub = oof_df[oof_df["cc_norm"] == cc_name]
        m_glob = calc_metrics(sub["y_true"], sub["pred_global_mean"])
        m_cast = calc_metrics(sub["y_true"], sub["pred_caster_mean"])
        m_hgbr = calc_metrics(sub["y_true"], sub["pred_hgbr_oof"])
        by_caster[cc_name] = {
            "global_mean_baseline": m_glob,
            "caster_mean_baseline": m_cast,
            "hgbr_oof": m_hgbr,
            "rmse_reduction_vs_caster_pct": float(
                (m_cast["rmse_min"] - m_hgbr["rmse_min"]) / max(m_cast["rmse_min"], 1e-6) * 100.0
            ),
            "rmse_reduction_vs_global_pct": float(
                (m_glob["rmse_min"] - m_hgbr["rmse_min"]) / max(m_glob["rmse_min"], 1e-6) * 100.0
            ),
        }

    return oof_df, {
        "cv_method": "5-fold GroupKFold (grouped by window_8h_id)",
        "overall": overall,
        "by_caster": by_caster,
    }


def simulate_closed_loop_window(
    heats: List[dict],
    cc_dur_plan: List[float],
    cc_dur_actual: List[float],
    buffer_b: float,
    tap_delays: np.ndarray,
    catchup_devs: np.ndarray,
    cast_noise: np.ndarray,
) -> dict:
    """
    闭环检验仿真器：
    1. 上游规划层：基于各自预测工期 cc_dur_plan 与单边缓冲 b 构建机台无冲突的 JIT 放行计划；
    2. 物理执行层：全部统一在真实浇铸工期 cc_dur_actual + Copula 联合扰动 + Q2 梯形运动学下运行。
    """
    n_h = len(heats)
    lf_free = {"1#LF": -1e6, "3#LF": -1e6}
    rh_free = {"1#RH": -1e6, "2#RH": -1e6}
    cc_plan_end: Dict[str, float | None] = {"1#CC": None, "2#CC": None, "3#CC": None}
    planned_tap = np.zeros(n_h, dtype=float)
    bal_lf: List[str] = []
    bal_rh: List[str] = []

    for i, h in enumerate(heats):
        cc = h["cc"]
        route = h["route"]
        first_loc = h["lf"] if "LF" in route else h["rh"]
        t1 = q2.kinematic_travel_time_min(abs(q2.STATION_COORDS[h["bof"]] - q2.STATION_COORDS[first_loc]) * q2.STATION_PITCH_M)[0]

        if route == "仅LF":
            lf_c = "1#LF" if lf_free["1#LF"] <= lf_free["3#LF"] else "3#LF"
            t_end = q2.kinematic_travel_time_min(abs(q2.STATION_COORDS[lf_c] - q2.STATION_COORDS[cc]) * q2.STATION_PITCH_M)[0]
            lead = t1 + h["lf_proc_nom"] + t_end
            bal_lf.append(lf_c)
            bal_rh.append(h["rh"])
        elif route == "仅RH":
            rh_c = "1#RH" if rh_free["1#RH"] <= rh_free["2#RH"] else "2#RH"
            t_end = q2.kinematic_travel_time_min(abs(q2.STATION_COORDS[rh_c] - q2.STATION_COORDS[cc]) * q2.STATION_PITCH_M)[0]
            lead = t1 + h["rh_proc_nom"] + t_end
            bal_lf.append(h["lf"])
            bal_rh.append(rh_c)
        elif route == "LF->RH":
            lf_c = "1#LF" if lf_free["1#LF"] <= lf_free["3#LF"] else "3#LF"
            rh_c = "1#RH" if rh_free["1#RH"] <= rh_free["2#RH"] else "2#RH"
            t2 = q2.kinematic_travel_time_min(abs(q2.STATION_COORDS[lf_c] - q2.STATION_COORDS[rh_c]) * q2.STATION_PITCH_M)[0]
            t3 = q2.kinematic_travel_time_min(abs(q2.STATION_COORDS[rh_c] - q2.STATION_COORDS[cc]) * q2.STATION_PITCH_M)[0]
            lead = t1 + h["lf_proc_nom"] + t2 + h["rh_proc_nom"] + t3
            bal_lf.append(lf_c)
            bal_rh.append(rh_c)
        else:
            rh_c = "1#RH" if rh_free["1#RH"] <= rh_free["2#RH"] else "2#RH"
            lf_c = "1#LF" if lf_free["1#LF"] <= lf_free["3#LF"] else "3#LF"
            t2 = q2.kinematic_travel_time_min(abs(q2.STATION_COORDS[rh_c] - q2.STATION_COORDS[lf_c]) * q2.STATION_PITCH_M)[0]
            t3 = q2.kinematic_travel_time_min(abs(q2.STATION_COORDS[lf_c] - q2.STATION_COORDS[cc]) * q2.STATION_PITCH_M)[0]
            lead = t1 + h["rh_proc_nom"] + t2 + h["lf_proc_nom"] + t3
            bal_lf.append(lf_c)
            bal_rh.append(rh_c)

        t_tap_0 = h["tap_end_nom"] if cc_plan_end[cc] is None else (cc_plan_end[cc] - buffer_b - lead)

        if route == "仅LF":
            s_lf = max(t_tap_0 + t1, lf_free[bal_lf[-1]])
            arr_cc_nom = s_lf + h["lf_proc_nom"] + t_end
            lf_free[bal_lf[-1]] = s_lf + h["lf_proc_nom"]
            t_tap_0 = s_lf - t1
        elif route == "仅RH":
            s_rh = max(t_tap_0 + t1, rh_free[bal_rh[-1]])
            arr_cc_nom = s_rh + h["rh_proc_nom"] + t_end
            rh_free[bal_rh[-1]] = s_rh + h["rh_proc_nom"]
            t_tap_0 = s_rh - t1
        elif route == "LF->RH":
            s_lf = max(t_tap_0 + t1, lf_free[bal_lf[-1]])
            s_rh = max(s_lf + h["lf_proc_nom"] + t2, rh_free[bal_rh[-1]])
            arr_cc_nom = s_rh + h["rh_proc_nom"] + t3
            lf_free[bal_lf[-1]] = s_lf + h["lf_proc_nom"]
            rh_free[bal_rh[-1]] = s_rh + h["rh_proc_nom"]
            t_tap_0 = arr_cc_nom - lead
        else:
            s_rh = max(t_tap_0 + t1, rh_free[bal_rh[-1]])
            s_lf = max(s_rh + h["rh_proc_nom"] + t2, lf_free[bal_lf[-1]])
            arr_cc_nom = s_lf + h["lf_proc_nom"] + t3
            rh_free[bal_rh[-1]] = s_rh + h["rh_proc_nom"]
            lf_free[bal_lf[-1]] = s_lf + h["lf_proc_nom"]
            t_tap_0 = arr_cc_nom - lead

        planned_tap[i] = t_tap_0
        if cc_plan_end[cc] is None:
            cc_plan_end[cc] = arr_cc_nom + cc_dur_plan[i]
        else:
            cc_plan_end[cc] = max(arr_cc_nom, cc_plan_end[cc]) + cc_dur_plan[i]

    min_t = float(np.min(planned_tap))
    if min_t < 0.0:
        planned_tap -= min_t

    # 物理执行仿真（严格时间顺序 heapq + Q2 前瞻让车）
    machine_free = {"1#LF": 0.0, "3#LF": 0.0, "1#RH": 0.0, "2#RH": 0.0}
    cc_last_end: Dict[str, float | None] = {"1#CC": None, "2#CC": None, "3#CC": None}
    cc_last_seq: Dict[str, str | None] = {"1#CC": None, "2#CC": None, "3#CC": None}
    crane_free = [0.0, 0.0, 0.0]
    crane_pos = list(q2.DEFAULT_CRANE_HOME)

    heat_steps = []
    heat_tap_time = np.zeros(n_h, dtype=float)
    heat_crane_wait = np.zeros(n_h, dtype=float)
    heat_mach_wait = np.zeros(n_h, dtype=float)
    cc_waits = []
    cast_breaks, cast_trans, temp_viol = 0, 0, 0
    heap: list = []
    seq = 0

    for i, h in enumerate(heats):
        c = float(catchup_devs[i])
        r = h["route"]
        if r == "仅LF":
            steps = [(bal_lf[i], max(15.0, h["lf_proc_nom"] + c))]
        elif r == "仅RH":
            steps = [(bal_rh[i], max(15.0, h["rh_proc_nom"] + c))]
        elif r == "LF->RH":
            steps = [
                (bal_lf[i], max(14.0, h["lf_proc_nom"] + 0.5 * c)),
                (bal_rh[i], max(14.0, h["rh_proc_nom"] + 0.5 * c)),
            ]
        else:
            steps = [
                (bal_rh[i], max(14.0, h["rh_proc_nom"] + 0.5 * c)),
                (bal_lf[i], max(14.0, h["lf_proc_nom"] + 0.5 * c)),
            ]
        heat_steps.append(steps)
        t_tap = max(0.0, float(planned_tap[i] + tap_delays[i]))
        heat_tap_time[i] = t_tap
        seq += 1
        heapq.heappush(heap, (t_tap, seq, "REQ_CRANE", (i, 0, h["bof"], steps[0][0], True)))

    pending: List[list] = []

    def try_disp(now: float):
        nonlocal seq
        while pending:
            idle = [c for c in range(3) if crane_free[c] <= now + 1e-9]
            if not idle:
                break
            pending.sort(key=lambda x: (x[1], x[0], x[2]))
            req_t, _, _, h_idx, s_idx, s_name, d_name, is_h = pending[0]
            src, dst = float(q2.STATION_COORDS[s_name]), float(q2.STATION_COORDS[d_name])
            best = None
            for c in idle:
                blk = q2._crane_corridor_blocked(crane_pos, c, min(crane_pos[c], src, dst), max(crane_pos[c], src, dst))
                if blk is not None and crane_free[blk] > now + 1e-9:
                    continue
                av = blk is not None
                bp = 0.25 if av else 0.0
                te = q2.kinematic_travel_time_min(abs(crane_pos[c] - src) * q2.STATION_PITCH_M, hook_min=0.0)[0]
                tl = q2.kinematic_travel_time_min(abs(dst - src) * q2.STATION_PITCH_M, avoid_active=av)[0]
                opt = ((now + bp + te + tl, abs(crane_pos[c] - src)), c, te, tl, bp)
                if best is None or opt[0] < best[0]:
                    best = opt
            if best is None:
                break
            _, ch, te, tl, bp = best
            pending.pop(0)
            if is_h:
                heat_crane_wait[h_idx] += max(0.0, now - req_t) + bp
            arr = now + bp + te + tl
            crane_free[ch] = arr
            crane_pos[ch] = dst
            if ch == 0:
                crane_pos[1] = max(crane_pos[1], crane_pos[0] + 0.5)
                crane_pos[2] = max(crane_pos[2], crane_pos[1] + 0.5)
            elif ch == 1:
                crane_pos[0] = min(crane_pos[0], crane_pos[1] - 0.5)
                crane_pos[2] = max(crane_pos[2], crane_pos[1] + 0.5)
            else:
                crane_pos[1] = min(crane_pos[1], crane_pos[2] - 0.5)
                crane_pos[0] = min(crane_pos[0], crane_pos[1] - 0.5)
            for k in range(3):
                crane_pos[k] = float(np.clip(crane_pos[k], 0.0, 11.0))
            seq += 1
            heapq.heappush(heap, (arr, seq, "CRANE_DONE", (ch, h_idx, s_idx, d_name, is_h)))

    while heap:
        now, _, etype, pay = heapq.heappop(heap)
        if etype == "REQ_CRANE":
            h_idx, s_idx, sn, dn, ih = pay
            seq += 1
            pending.append([now, 0 if ih else 1, seq, h_idx, s_idx, sn, dn, ih])
            try_disp(now)
        else:
            _, h_idx, s_idx, _, ih = pay
            if not ih:
                try_disp(now)
                continue
            steps = heat_steps[h_idx]
            if s_idx < len(steps):
                mn, pdur = steps[s_idx]
                ms = max(now, machine_free[mn])
                heat_mach_wait[h_idx] += max(0.0, ms - now)
                me = ms + pdur
                machine_free[mn] = me
                nxt = steps[s_idx + 1][0] if s_idx + 1 < len(steps) else heats[h_idx]["cc"]
                seq += 1
                heapq.heappush(heap, (me, seq, "REQ_CRANE", (h_idx, s_idx + 1, mn, nxt, True)))
            else:
                h = heats[h_idx]
                cc = h["cc"]
                pe, ps = cc_last_end[cc], cc_last_seq[cc]
                if pe is None:
                    cs, cw = now, 0.0
                else:
                    if ps == h["cast_seq"]:
                        cast_trans += 1
                        if now > pe + q2.CAST_BREAK_TOL_MIN:
                            cast_breaks += 1
                    cs = max(now, pe)
                    cw = max(0.0, pe - now)
                cdur = max(25.0, float(cc_dur_actual[h_idx] + cast_noise[h_idx]))
                ce = cs + cdur
                cc_last_end[cc] = ce
                cc_last_seq[cc] = h["cast_seq"]
                cc_waits.append(cw)
                if (cs - heat_tap_time[h_idx]) > q2.THERMAL_LIMIT_MIN:
                    temp_viol += 1
                seq += 1
                heapq.heappush(heap, (ce + 2.0, seq, "REQ_CRANE", (h_idx, 99, cc, "SLAG", False)))
            try_disp(now)

    total_waits = np.array(cc_waits) + heat_mach_wait + heat_crane_wait
    return {
        "mean_total_wait_min": float(np.mean(total_waits)),
        "mean_cc_wait_min": float(np.mean(cc_waits)),
        "cast_break_rate": float(cast_breaks / max(cast_trans, 1)),
        "temp_violation_rate": float(temp_viol / max(n_h, 1)),
    }


def run_closed_loop_mc(
    df_raw: pd.DataFrame,
    df_dev: pd.DataFrame,
    oof_df: pd.DataFrame,
    buffers: List[float] = [6.0, 9.0],
    n_mc: int = 100,
) -> dict:
    """在 b*=6.0 min 与 b=9.0 min 下各跑 100 次全周期分层 Copula 蒙特卡洛闭环对比。"""
    work_df, datasets = q2.prepare_joint_datasets(df_raw, df_dev)
    windows = q2.extract_representative_windows(work_df, n_windows=52)
    oof_map = oof_df.set_index("heat_id").to_dict(orient="index")

    d1_arr, _ = datasets["D1_delay_triad"]
    n_tr_d1 = int(0.70 * len(d1_arr))
    copula_d1 = q2.GaussianCopulaGenerator(seed=SEED).fit(d1_arr[:n_tr_d1])

    rng_noise = np.random.default_rng(SEED + 404)
    # 均匀分层抽样覆盖全部 51 个可用 8h 窗口（100 次 MC）
    win_indices = [int(i * len(windows) / n_mc) for i in range(n_mc)]
    base_scenarios = []
    for w_idx in win_indices:
        n_h = len(windows[w_idx])
        draw = copula_d1.sample(n_h)
        tap_d = (draw[:, 0] - np.median(draw[:, 0])) * 0.42
        cat_d = (draw[:, 1] - np.median(draw[:, 1])) * 0.30
        cast_noise = rng_noise.normal(0.0, 1.0, size=n_h)
        base_scenarios.append((w_idx, tap_d, cat_d, cast_noise))

    def eval_mode(plan_key: str, b_val: float) -> dict:
        mean_waits, cc_waits, break_rates, temp_rates, eff_risks = [], [], [], [], []
        for w_idx, tap_d, cat_d, cast_noise in base_scenarios:
            w = windows[w_idx]
            plan_durs = [float(oof_map[h["heat_id"]][plan_key]) if h["heat_id"] in oof_map else float(h["cc_dur_nom"]) for h in w]
            act_durs = [float(oof_map[h["heat_id"]]["y_true"]) if h["heat_id"] in oof_map else float(h["cc_dur_nom"]) for h in w]
            r = simulate_closed_loop_window(w, plan_durs, act_durs, b_val, tap_d, cat_d, cast_noise)
            mean_waits.append(r["mean_total_wait_min"])
            cc_waits.append(r["mean_cc_wait_min"])
            break_rates.append(r["cast_break_rate"])
            temp_rates.append(r["temp_violation_rate"])
            eff_risks.append(r["mean_total_wait_min"] + 60.0 * r["cast_break_rate"] + 25.0 * r["temp_violation_rate"])

        arr_w = np.array(mean_waits)
        arr_cc = np.array(cc_waits)
        arr_eff = np.array(eff_risks)
        return {
            "mean_total_wait_min": float(np.mean(arr_w)),
            "mean_cc_wait_min": float(np.mean(arr_cc)),
            "cvar95_total_wait_min": q2.compute_cvar(arr_w, 0.95),
            "cvar95_effective_risk_min": q2.compute_cvar(arr_eff, 0.95),
            "cast_break_prob": float(np.mean(break_rates)),
            "temp_violation_prob": float(np.mean(temp_rates)),
            "robust_objective_min": float(0.5 * np.mean(arr_eff) + 0.5 * q2.compute_cvar(arr_eff, 0.95)),
        }

    results_by_b = {}
    for b_val in buffers:
        res_glob = eval_mode("pred_global_mean", b_val)
        res_cast = eval_mode("pred_caster_mean", b_val)
        res_hgbr = eval_mode("pred_hgbr_oof", b_val)

        def pct_imp(base_v: float, new_v: float) -> float:
            return float((base_v - new_v) / max(abs(base_v), 1e-9) * 100.0)

        results_by_b[f"b_{int(b_val)}"] = {
            "buffer_b_min": float(b_val),
            "n_mc": int(n_mc),
            "n_windows_covered": int(len(windows)),
            "global_mean_plan": res_glob,
            "caster_mean_plan": res_cast,
            "hgbr_oof_plan": res_hgbr,
            "improvement_hgbr_vs_global_mean_pct": {
                "mean_total_wait_pct": pct_imp(res_glob["mean_total_wait_min"], res_hgbr["mean_total_wait_min"]),
                "mean_cc_wait_pct": pct_imp(res_glob["mean_cc_wait_min"], res_hgbr["mean_cc_wait_min"]),
                "cvar95_total_wait_pct": pct_imp(res_glob["cvar95_total_wait_min"], res_hgbr["cvar95_total_wait_min"]),
                "cvar95_effective_risk_pct": pct_imp(res_glob["cvar95_effective_risk_min"], res_hgbr["cvar95_effective_risk_min"]),
                "cast_break_prob_rel_pct": pct_imp(res_glob["cast_break_prob"], res_hgbr["cast_break_prob"]),
                "cast_break_prob_abs_pp": float((res_glob["cast_break_prob"] - res_hgbr["cast_break_prob"]) * 100.0),
            },
            "improvement_hgbr_vs_caster_mean_pct": {
                "mean_total_wait_pct": pct_imp(res_cast["mean_total_wait_min"], res_hgbr["mean_total_wait_min"]),
                "mean_cc_wait_pct": pct_imp(res_cast["mean_cc_wait_min"], res_hgbr["mean_cc_wait_min"]),
                "cvar95_total_wait_pct": pct_imp(res_cast["cvar95_total_wait_min"], res_hgbr["cvar95_total_wait_min"]),
                "cvar95_effective_risk_pct": pct_imp(res_cast["cvar95_effective_risk_min"], res_hgbr["cvar95_effective_risk_min"]),
                "cast_break_prob_rel_pct": pct_imp(res_cast["cast_break_prob"], res_hgbr["cast_break_prob"]),
                "cast_break_prob_abs_pp": float((res_cast["cast_break_prob"] - res_hgbr["cast_break_prob"]) * 100.0),
            },
        }
    return results_by_b


def main():
    t0 = time.perf_counter()
    print("=== E4: ML 工期预测闭环收益检验启动 ===")
    df_raw, _, df_dev = q2.load_q2_data()
    X, y, work = build_feature_matrix(df_raw)
    print(f"  有效连铸浇铸样本: n={len(y)}, 特征数={X.shape[1]}")

    oof_df, cv_metrics = run_5fold_oof(X, y, work)
    ov = cv_metrics["overall"]
    print(
        f"  [5-fold OOF RMSE] GlobalMean={ov['global_mean_baseline']['rmse_min']:.3f}m | "
        f"CasterMean={ov['caster_mean_baseline']['rmse_min']:.3f}m | "
        f"HGBR={ov['hgbr_oof']['rmse_min']:.3f}m "
        f"(-{ov['rmse_reduction_vs_global_pct']:.2f}% vs Global, -{ov['rmse_reduction_vs_caster_pct']:.2f}% vs Caster)"
    )
    for cc_name, d in cv_metrics["by_caster"].items():
        print(
            f"    {cc_name} (n={d['hgbr_oof']['n']}): CasterMean={d['caster_mean_baseline']['rmse_min']:.3f}m -> "
            f"HGBR={d['hgbr_oof']['rmse_min']:.3f}m (-{d['rmse_reduction_vs_caster_pct']:.2f}%)"
        )

    print("  [闭环 MC 仿真] 注入 5 折 OOF 预测至 Q2 Copula 仿真器 (b*=6.0, b=9.0; 各 100 MC)...")
    closed_loop = run_closed_loop_mc(df_raw, df_dev, oof_df, buffers=[6.0, 9.0], n_mc=100)
    for bk, bv in closed_loop.items():
        imp_g = bv["improvement_hgbr_vs_global_mean_pct"]
        imp_c = bv["improvement_hgbr_vs_caster_mean_pct"]
        print(
            f"    [{bk}] MeanWait: Global={bv['global_mean_plan']['mean_total_wait_min']:.2f} / "
            f"Caster={bv['caster_mean_plan']['mean_total_wait_min']:.2f} -> "
            f"HGBR={bv['hgbr_oof_plan']['mean_total_wait_min']:.2f}m ({imp_g['mean_total_wait_pct']:+.2f}% vs Global) | "
            f"CVaR95_wait: {bv['global_mean_plan']['cvar95_total_wait_min']:.2f} -> "
            f"{bv['hgbr_oof_plan']['cvar95_total_wait_min']:.2f}m ({imp_g['cvar95_total_wait_pct']:+.2f}% vs Global, {imp_c['cvar95_total_wait_pct']:+.2f}% vs Caster) | "
            f"BreakProb: {bv['global_mean_plan']['cast_break_prob']*100:.2f}% -> "
            f"{bv['hgbr_oof_plan']['cast_break_prob']*100:.2f}% ({imp_g['cast_break_prob_rel_pct']:+.2f}% rel / {imp_c['cast_break_prob_rel_pct']:+.2f}% vs Caster)"
        )

    elapsed = time.perf_counter() - t0
    out = {
        "meta": {
            "seed": SEED,
            "time_unit": "minute",
            "n_samples": int(len(y)),
            "features_used": list(X.columns),
            "elapsed_sec": round(elapsed, 2),
        },
        "oof_prediction_performance": cv_metrics,
        "closed_loop_simulation_benefit": closed_loop,
    }

    with open(OUT_E4_PATH, "w", encoding="utf-8") as f:
        json.dump(q2.to_jsonable(out), f, ensure_ascii=False, indent=2)
    print(f"=== E4 完成 ({elapsed:.2f}s)! 结果已写入 {OUT_E4_PATH} ===")


if __name__ == "__main__":
    main()
