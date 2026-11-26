# -*- coding: utf-8 -*-
"""
Q0: 数据清洗底座、瓶颈实证诊断与工况工期预测 (exp_q0_clean.py)
严格遵循:
1. 所有 sec() / 时长文本解析先 / 60.0 转成分钟后再做任何 clip() 或汇总；
2. 前向因果原则（禁止未来信息泄露，70%/30% 严格时间切分）；
3. 核清 EF 跨主线 3 台 450T 重车 (4#450 < 3#450 < 5#450) 与 GH 跨/150T 辅助天车分工；
4. 输出唯一基准数据 work/clean_heats.parquet 及汇总指标 work/q0_metrics.json, work/q0_cache.json。
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "附数据文件"
CLEAN_DIR = BASE_DIR / "cleaned_data"
WORK_DIR = BASE_DIR / "work"
WORK_DIR.mkdir(parents=True, exist_ok=True)

EF_450_CRANES = {"4#450", "3#450", "5#450"}
EF_ALL_CRANES = {"2#150", "4#450", "3#450", "5#450", "1#150"}
GH_450_CRANES = {"1#450", "2#450"}
AUX_150_CRANES = {"1#150", "2#150", "3#150", "5#150", "6#150"}

CAUSAL_TIME_CHAIN = [
    "空罐放到转炉钢包车时间",
    "出钢开始时间",
    "出钢结束时间",
    "重罐吊起时间",
    "重罐落到LF待机位时间",
    "LF进处理位时间",
    "LF出处理位时间",
    "LF重罐吊起时间",
    "RH处理开始时间",
    "RH处理结束时间",
    "RH吊起时间",
    "吊至连铸机时间",
    "开浇时间",
    "停浇时间",
    "空包在连铸位吊起时间",
    "翻渣开始时间",
    "翻渣结束时间",
    "空罐放下过渡平车时间",
    "空罐放置热修位时间",
    "从热修位吊起时间",
]


def sec_to_min(seconds: float | pd.Series) -> float | pd.Series:
    """所有秒数必须先 / 60.0 转成分钟，再进行任何 clip 或汇总。"""
    return seconds / 60.0


def parse_duration_text_to_min(val: Any) -> float:
    """解析中文时长文本 (如 '24分钟1秒', '\\t-1分钟\\t-44秒', '3小时15分钟51秒') -> 先算总秒数再 / 60.0 转分钟。"""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(sec_to_min(float(val)))
    txt = str(val).strip()
    if not txt:
        return np.nan
    try:
        return float(sec_to_min(float(txt)))
    except ValueError:
        pass
    mh = re.search(r"(-?\d+(?:\.\d+)?)\s*小时", txt)
    mm = re.search(r"(-?\d+(?:\.\d+)?)\s*分钟", txt)
    ms = re.search(r"(-?\d+(?:\.\d+)?)\s*秒", txt)
    if not (mh or mm or ms):
        return np.nan
    total_sec = (
        (float(mh.group(1)) * 3600.0 if mh else 0.0)
        + (float(mm.group(1)) * 60.0 if mm else 0.0)
        + (float(ms.group(1)) if ms else 0.0)
    )
    return float(sec_to_min(total_sec))


def read_excel_clean(path: Path) -> pd.DataFrame:
    engine = "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"
    df = pd.read_excel(path, engine=engine)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def diff_min(
    df: pd.DataFrame,
    start_col: str,
    end_col: str,
    lo: float | None = None,
    hi: float | None = None,
) -> pd.Series:
    """先 / 60.0 转成分钟后再过滤有效区间 [lo, hi]。"""
    if start_col not in df.columns or end_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    s_min = sec_to_min((df[end_col] - df[start_col]).dt.total_seconds())
    if lo is not None:
        s_min = s_min.where(s_min >= lo)
    if hi is not None:
        s_min = s_min.where(s_min <= hi)
    return s_min


def load_all_raw_tables() -> dict[str, pd.DataFrame]:
    """读取附数据文件下全部 12 张原始表。"""
    plan_raw = read_excel_clean(RAW_DIR / "出钢计划表单.xls")
    main_raw = read_excel_clean(RAW_DIR / "工序时间信息.xlsx")

    bof_frames = []
    for fn in ["A炉.xlsx", "B炉.xlsx", "C炉.xlsx"]:
        d = read_excel_clean(RAW_DIR / fn)
        d["来源转炉表"] = fn.replace(".xlsx", "")
        bof_frames.append(d)
    df_bof = pd.concat(bof_frames, ignore_index=True)

    lf_frames = []
    for fn in ["1#LF.xlsx", "3#LF.xlsx"]:
        d = read_excel_clean(RAW_DIR / fn)
        d["来源LF表"] = fn.replace(".xlsx", "")
        lf_frames.append(d)
    df_lf = pd.concat(lf_frames, ignore_index=True)

    rh_frames = []
    for fn in ["1#RH.xlsx", "2#RH.xlsx"]:
        d = read_excel_clean(RAW_DIR / fn)
        d["来源RH表"] = fn.replace(".xlsx", "")
        rh_frames.append(d)
    df_rh = pd.concat(rh_frames, ignore_index=True)

    cc_frames = []
    for fn in ["1#连铸.xlsx", "2#连铸.xlsx", "3#连铸.xlsx"]:
        d = read_excel_clean(RAW_DIR / fn)
        d["来源连铸表"] = fn.replace(".xlsx", "")
        cc_frames.append(d)
    df_cc = pd.concat(cc_frames, ignore_index=True)

    return {
        "plan_raw": plan_raw,
        "main_raw": main_raw,
        "bof": df_bof,
        "lf": df_lf,
        "rh": df_rh,
        "cc": df_cc,
    }


def _dedup_device_by_heat(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["熔炼号"] = out["熔炼号"].astype(str).str.strip()
    out = out[out["熔炼号"].notna() & (out["熔炼号"] != "") & (out["熔炼号"].str.lower() != "nan")].copy()
    out["_nn"] = out.notna().sum(axis=1)
    out = out.sort_values("_nn", ascending=False).drop_duplicates("熔炼号", keep="first").drop(columns=["_nn"])
    return out


def verify_crane_roles(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """核清物理跨区与天车角色分布。"""
    def vc_dict(s: pd.Series) -> dict[str, int]:
        vc = s.dropna().astype(str).str.strip().value_counts()
        return {str(k): int(v) for k, v in vc.items()}

    bof = tables["bof"]
    lf = tables["lf"]
    rh = tables["rh"]
    cc = tables["cc"]

    roles = {
        "GH_hot_metal_crane": vc_dict(bof["兑铁天车"]),
        "BOF_AB_place_crane": vc_dict(bof[bof["来源转炉表"].isin(["A炉", "B炉"])]["炉后放包天车"]),
        "BOF_C_place_crane": vc_dict(bof[bof["来源转炉表"] == "C炉"]["炉后放包天车"]),
        "BOF_lift_crane": vc_dict(bof["炉后吊包天车"]),
        "BOF_slag_crane": vc_dict(bof["翻渣天车1"]),
        "BOF_remnant_crane": vc_dict(bof["铸余倒出天车1"]),
        "LF_place_crane": vc_dict(lf["放包天车"]),
        "LF_lift_crane": vc_dict(lf["吊包天车"]),
        "RH_place_crane": vc_dict(rh["放包天车"]),
        "RH_lift_crane": vc_dict(rh["吊包天车"]),
        "CC_place_crane": vc_dict(cc["放包天车"]),
        "CC_lift_crane": vc_dict(cc["吊包天车"]),
    }

    ef_main_counts = {"4#450": 0, "3#450": 0, "5#450": 0}
    other_in_ef_main = {}
    for key in [
        "BOF_C_place_crane",
        "BOF_lift_crane",
        "BOF_slag_crane",
        "BOF_remnant_crane",
        "LF_place_crane",
        "LF_lift_crane",
        "RH_place_crane",
        "RH_lift_crane",
        "CC_place_crane",
        "CC_lift_crane",
    ]:
        for k, v in roles[key].items():
            if k in ef_main_counts:
                ef_main_counts[k] += v
            else:
                other_in_ef_main[k] = other_in_ef_main.get(k, 0) + v

    return {
        "ef_450_order_west_to_east": ["4#450", "3#450", "5#450"],
        "gh_450_cranes": sorted(GH_450_CRANES),
        "aux_150_cranes": sorted(AUX_150_CRANES),
        "ef_main_operation_counts": ef_main_counts,
        "other_cranes_in_ef_main": other_in_ef_main,
        "by_table_column": roles,
    }


def _infer_route(row: pd.Series, lf_cols: list[str], rh_cols: list[str]) -> tuple[str, list[str]]:
    lf_times = [row[c] for c in lf_cols if pd.notna(row[c])]
    rh_times = [row[c] for c in rh_cols if pd.notna(row[c])]
    if lf_times and rh_times:
        if min(rh_times) < min(lf_times):
            return "RH->LF", rh_cols + lf_cols
        return "LF->RH", lf_cols + rh_cols
    if lf_times:
        return "仅LF", lf_cols
    if rh_times:
        return "仅RH", rh_cols
    return "无精炼记录", []


def check_monotonic_flags(df: pd.DataFrame) -> pd.DataFrame:
    """检查 4 锚点单调口径、8 事件严口径、全链因果口径。"""
    bof_cols = ["空罐放到转炉钢包车时间", "出钢开始时间", "出钢结束时间", "重罐吊起时间"]
    lf_cols = ["重罐落到LF待机位时间", "LF进处理位时间", "LF出处理位时间", "LF重罐吊起时间"]
    rh_cols = ["RH处理开始时间", "RH处理结束时间", "RH吊起时间"]
    tail_cols = [
        "吊至连铸机时间",
        "开浇时间",
        "停浇时间",
        "空包在连铸位吊起时间",
        "翻渣开始时间",
        "翻渣结束时间",
        "空罐放下过渡平车时间",
        "空罐放置热修位时间",
        "从热修位吊起时间",
    ]

    routes = []
    mono4_list = []
    strict8_list = []
    full_causal_list = []

    for _, row in df.iterrows():
        route, ref_cols = _infer_route(row, lf_cols, rh_cols)
        routes.append(route)

        # 精炼起止锚点
        lf_ok = pd.notna(row["LF进处理位时间"]) and pd.notna(row["LF出处理位时间"])
        rh_ok = pd.notna(row["RH处理开始时间"]) and pd.notna(row["RH处理结束时间"])
        if route == "LF->RH" and lf_ok and rh_ok:
            ref_s, ref_e = row["LF进处理位时间"], row["RH处理结束时间"]
        elif route == "RH->LF" and lf_ok and rh_ok:
            ref_s, ref_e = row["RH处理开始时间"], row["LF出处理位时间"]
        elif route == "仅LF" and lf_ok:
            ref_s, ref_e = row["LF进处理位时间"], row["LF出处理位时间"]
        elif route == "仅RH" and rh_ok:
            ref_s, ref_e = row["RH处理开始时间"], row["RH处理结束时间"]
        else:
            ref_s, ref_e = pd.NaT, pd.NaT

        # 4 锚点单调: 出钢结束 <= 精炼开始 <= 精炼结束 <= 开浇 <= 停浇
        a4 = [row["出钢结束时间"], ref_s, ref_e, row["开浇时间"], row["停浇时间"]]
        m4 = (not any(pd.isna(x) for x in a4)) and all(a4[i] <= a4[i + 1] for i in range(len(a4) - 1))
        mono4_list.append(bool(m4))

        # 8 事件严口径: 出钢开始, 出钢结束, 重罐吊起, 精炼开始, 精炼结束, 吊至连铸机, 开浇, 停浇
        ev8 = [
            row["出钢开始时间"],
            row["出钢结束时间"],
            row["重罐吊起时间"],
            ref_s,
            ref_e,
            row["吊至连铸机时间"],
            row["开浇时间"],
            row["停浇时间"],
        ]
        s8 = (not any(pd.isna(x) for x in ev8)) and all(ev8[i] <= ev8[i + 1] for i in range(len(ev8) - 1))
        strict8_list.append(bool(s8))

        # 全链前向因果口径
        ordered_cols = [c for c in bof_cols + ref_cols + tail_cols if c in df.columns]
        prev_t = None
        bad = False
        for c in ordered_cols:
            t = row[c]
            if pd.notna(t):
                if prev_t is not None and t < prev_t:
                    bad = True
                    break
                prev_t = t
        has_core = pd.notna(row["出钢开始时间"]) and pd.notna(row["停浇时间"])
        full_causal_list.append(bool(has_core and not bad))

    return pd.DataFrame(
        {
            "route": routes,
            "mono4": mono4_list,
            "strict8": strict8_list,
            "full_causal": full_causal_list,
        },
        index=df.index,
    )


def repair_clock_skew(df: pd.DataFrame, max_skew_min: float = 3.0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """对 <= 3 分钟跨系统钟差向前微调并保留原始时间戳列。"""
    bof_cols = ["空罐放到转炉钢包车时间", "出钢开始时间", "出钢结束时间", "重罐吊起时间"]
    lf_cols = ["重罐落到LF待机位时间", "LF进处理位时间", "LF出处理位时间", "LF重罐吊起时间"]
    rh_cols = ["RH处理开始时间", "RH处理结束时间", "RH吊起时间"]
    tail_cols = [
        "吊至连铸机时间",
        "开浇时间",
        "停浇时间",
        "空包在连铸位吊起时间",
        "翻渣开始时间",
        "翻渣结束时间",
        "空罐放下过渡平车时间",
        "空罐放置热修位时间",
        "从热修位吊起时间",
    ]
    out = df.copy()
    max_skew_sec = max_skew_min * 60.0
    flags = []
    counts = []
    for idx, row in out.iterrows():
        _, ref_cols = _infer_route(row, lf_cols, rh_cols)
        ordered = [c for c in bof_cols + ref_cols + tail_cols if c in out.columns]
        prev_t = None
        cnt = 0
        for c in ordered:
            t = out.at[idx, c]
            if pd.notna(t):
                if prev_t is not None and t < prev_t:
                    diff_s = (prev_t - t).total_seconds()
                    if diff_s <= max_skew_sec:
                        out.at[idx, c] = prev_t
                        t = prev_t
                        cnt += 1
                prev_t = t
        flags.append(cnt > 0)
        counts.append(cnt)
    return out, pd.Series(flags, index=df.index), pd.Series(counts, index=df.index)


def build_clean_heats_dataset(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """从 12 张原始表重新核验构建统一基准数据 clean_heats。"""
    plan_raw = tables["plan_raw"].copy()
    mask_ph = plan_raw.apply(lambda col: col.astype(str).str.strip().eq("-2")).any(axis=1)
    plan = plan_raw[~mask_ph].copy()
    plan["熔炼号"] = plan["熔炼号"].astype(str).str.strip()
    plan = plan.drop_duplicates("熔炼号", keep="first")

    # 综合主表按熔炼号去重 (1355 -> 1278)
    main_raw = tables["main_raw"].copy()
    main_raw["熔炼号"] = main_raw["熔炼号"].astype(str).str.strip()
    main_raw = main_raw[
        main_raw["熔炼号"].notna() & (main_raw["熔炼号"] != "") & (main_raw["熔炼号"].str.lower() != "nan")
    ].copy()
    ts_all = [
        c
        for c in CAUSAL_TIME_CHAIN
        + [
            "重罐吊起至RH旋转位时间",
            "天车将包放置在过渡平车时间",
            "在吊罐位起吊时间",
            "抵达C炉台车时间",
            "过渡平车到EF跨吊罐位时间",
            "过渡平车至整备跨时间",
            "铸余渣回收开始时间",
            "铸余渣回收结束时间",
        ]
        if c in main_raw.columns
    ]
    ts_parsed = pd.DataFrame({c: pd.to_datetime(main_raw[c], errors="coerce") for c in ts_all}, index=main_raw.index)
    main_raw["_core_ts_cnt"] = ts_parsed[[c for c in CAUSAL_TIME_CHAIN if c in ts_parsed.columns]].notna().sum(axis=1)
    main_raw["_latest_ts"] = ts_parsed.max(axis=1)
    main_raw["_nn"] = main_raw.notna().sum(axis=1)
    main = (
        main_raw.sort_values(["_core_ts_cnt", "_latest_ts", "_nn"], ascending=[False, False, False], na_position="last")
        .drop_duplicates("熔炼号", keep="first")
        .drop(columns=["_core_ts_cnt", "_latest_ts", "_nn"])
        .reset_index(drop=True)
    )
    for c in ts_all:
        main[c] = pd.to_datetime(main[c], errors="coerce")

    # 合并分表物理特征与天车信息
    bof = _dedup_device_by_heat(tables["bof"])
    lf = _dedup_device_by_heat(tables["lf"])
    rh = _dedup_device_by_heat(tables["rh"])
    cc = _dedup_device_by_heat(tables["cc"])

    # 从连铸分表回填主表缺失回程字段
    cc_backfill_map = {
        "翻渣开始时间1": "翻渣开始时间",
        "翻渣结束时间1": "翻渣结束时间",
        "翻渣后重量1": "翻渣作业后空包重量",
        "翻渣设备号1": "翻渣设备号",
        "空罐放下过渡平车时间": "空罐放下过渡平车时间",
    }
    for src, dst in cc_backfill_map.items():
        if src in cc.columns:
            m = cc.set_index("熔炼号")[src]
            mapped = main["熔炼号"].map(m)
            if dst not in main.columns:
                main[dst] = mapped
            else:
                if "时间" in dst:
                    mapped = pd.to_datetime(mapped, errors="coerce")
                mask = main[dst].isna() & mapped.notna()
                main.loc[mask, dst] = mapped.loc[mask]

    # 实体对齐 (钢包号 / pes罐号 / 临时罐号 / 连连浇号)
    def filter_crane(series: pd.Series, allowed: set[str]) -> pd.Series:
        s = series.astype(str).str.strip()
        return s.where(s.isin(allowed), np.nan)

    bof_sub = bof[
        [
            "熔炼号",
            "钢水罐号",
            "pes罐号",
            "钢水罐临时罐号",
            "铁水装入量",
            "炉龄",
            "班次",
            "钢水罐空罐重量",
            "钢水罐出钢重量",
            "吹炼开始时间",
            "吹炼结束时间",
            "兑铁天车",
            "炉后放包天车",
            "炉后吊包天车",
            "翻渣天车1",
            "铸余倒出天车1",
            "翻渣设备号1",
        ]
    ].rename(
        columns={
            "钢水罐号": "bof_ladle",
            "钢水罐临时罐号": "bof_temp_ladle",
            "班次": "bof_shift",
            "吹炼开始时间": "转炉吹炼开始时间",
            "吹炼结束时间": "转炉吹炼结束时间",
            "兑铁天车": "兑铁天车_GH",
            "炉后放包天车": "转炉放包天车_原",
            "炉后吊包天车": "转炉吊包天车_原",
            "翻渣天车1": "bof_slag_crane",
            "铸余倒出天车1": "铸余倒出天车_原",
            "翻渣设备号1": "bof_slag_pos",
        }
    )
    bof_sub["转炉吹炼开始时间"] = pd.to_datetime(bof_sub["转炉吹炼开始时间"], errors="coerce")
    bof_sub["转炉吹炼结束时间"] = pd.to_datetime(bof_sub["转炉吹炼结束时间"], errors="coerce")

    lf_sub = lf[
        ["熔炼号", "钢包号", "临时罐号", "进入重量", "进站温度", "出站温度", "加热时间", "净吹时间", "放包天车", "吊包天车", "班次"]
    ].rename(
        columns={
            "钢包号": "lf_ladle",
            "临时罐号": "lf_temp_ladle",
            "进入重量": "lf_enter_weight",
            "进站温度": "lf_enter_temp",
            "出站温度": "lf_exit_temp",
            "加热时间": "lf_heat_min",
            "净吹时间": "lf_blow_min",
            "放包天车": "LF放包天车_原",
            "吊包天车": "LF吊包天车_原",
            "班次": "lf_shift",
        }
    )

    rh_sub = rh[
        ["熔炼号", "钢包号", "临时罐号", "进入重量", "进站温度", "出站温度", "RH处理模式", "放包天车", "吊包天车", "班次"]
    ].rename(
        columns={
            "钢包号": "rh_ladle",
            "临时罐号": "rh_temp_ladle",
            "进入重量": "rh_enter_weight",
            "进站温度": "rh_enter_temp",
            "出站温度": "rh_exit_temp",
            "RH处理模式": "rh_mode",
            "放包天车": "RH放包天车_原",
            "吊包天车": "RH吊包天车_原",
            "班次": "rh_shift",
        }
    )

    cc_sub = cc[
        ["熔炼号", "钢包号", "临时罐号", "连连浇号", "奇流拉速", "奇流断面宽", "偶流拉速", "偶流断面宽", "纯钢水量", "放包天车", "吊包天车", "班次"]
    ].rename(
        columns={
            "钢包号": "cc_ladle",
            "临时罐号": "cc_temp_ladle",
            "奇流拉速": "cc_speed",
            "奇流断面宽": "cc_width",
            "偶流拉速": "cc_speed_even",
            "偶流断面宽": "cc_width_even",
            "纯钢水量": "cc_steel_weight",
            "放包天车": "连铸放包天车_原",
            "吊包天车": "连铸吊包天车_原",
            "班次": "cc_shift",
        }
    )

    plan_sub = plan[
        ["熔炼号", "计划号", "连连浇号", "转炉设备号", "连铸机号", "精炼路径", "铸坯规格", "牌号", "转炉开始时间", "转炉结束时间", "浇铸开始时间", "浇铸结束时间"]
    ].rename(
        columns={
            "连连浇号": "plan_cast_seq",
            "转炉设备号": "plan_bof",
            "连铸机号": "plan_cc",
            "精炼路径": "精炼路径_计划",
            "转炉开始时间": "计划转炉开始时间",
            "转炉结束时间": "计划转炉结束时间",
            "浇铸开始时间": "计划浇铸开始时间",
            "浇铸结束时间": "计划浇铸结束时间",
        }
    )
    for c in ["计划转炉开始时间", "计划转炉结束时间", "计划浇铸开始时间", "计划浇铸结束时间"]:
        plan_sub[c] = pd.to_datetime(plan_sub[c], errors="coerce")

    df = (
        main.merge(bof_sub, on="熔炼号", how="left")
        .merge(lf_sub, on="熔炼号", how="left")
        .merge(rh_sub, on="熔炼号", how="left")
        .merge(cc_sub, on="熔炼号", how="left")
        .merge(plan_sub, on="熔炼号", how="left")
    )

    # 钢包号对齐 (保持 26 个循环钢包)
    df["钢包号_对齐"] = df["钢包号"].combine_first(df["bof_ladle"]).combine_first(df["lf_ladle"]).combine_first(df["rh_ladle"]).combine_first(df["cc_ladle"])
    df["临时罐号_对齐"] = df["bof_temp_ladle"].combine_first(df["lf_temp_ladle"]).combine_first(df["rh_temp_ladle"]).combine_first(df["cc_temp_ladle"])
    df["连连浇号_对齐"] = df["连连浇号"].combine_first(df["plan_cast_seq"])
    if "翻渣设备号" not in df.columns:
        df["翻渣设备号"] = np.nan
    df["翻渣设备号"] = df["翻渣设备号"].combine_first(df["bof_slag_pos"])
    df["班次"] = df["bof_shift"].combine_first(df["lf_shift"]).combine_first(df["rh_shift"]).combine_first(df["cc_shift"])

    # EF 450T 主线天车过滤 (4#450, 3#450, 5#450)
    df["转炉放包天车_EF"] = filter_crane(df["转炉放包天车_原"], EF_450_CRANES)
    df["转炉吊包天车_EF"] = filter_crane(df["转炉吊包天车_原"], EF_450_CRANES)
    df["LF放包天车_EF"] = filter_crane(df["LF放包天车_原"], EF_450_CRANES)
    df["LF吊包天车_EF"] = filter_crane(df["LF吊包天车_原"], EF_450_CRANES)
    df["RH放包天车_EF"] = filter_crane(df["RH放包天车_原"], EF_450_CRANES)
    df["RH吊包天车_EF"] = filter_crane(df["RH吊包天车_原"], EF_450_CRANES)
    df["连铸放包天车_EF"] = filter_crane(df["连铸放包天车_原"], EF_450_CRANES)
    df["连铸吊包天车_EF"] = filter_crane(df["连铸吊包天车_原"], EF_450_CRANES)
    df["翻渣天车_EF"] = filter_crane(df["bof_slag_crane"], EF_450_CRANES)
    df["铸余倒出天车_EF"] = filter_crane(df["铸余倒出天车_原"], EF_450_CRANES)

    # 清除传感器 0 值占位 (如温度 <= 100℃)
    for tc in ["lf_enter_temp", "lf_exit_temp", "rh_enter_temp", "rh_exit_temp"]:
        df.loc[df[tc] <= 100, tc] = np.nan
    for wc in ["钢包车上空包重量", "钢包车上重包重量", "钢水罐出钢重量", "lf_enter_weight", "rh_enter_weight", "cc_steel_weight"]:
        if wc in df.columns:
            df.loc[df[wc] <= 10, wc] = np.nan

    # 保存原始时间戳供口径对比
    raw_mono = check_monotonic_flags(df)
    df["精炼路线"] = raw_mono["route"]
    df["is_4anchor_mono_raw"] = raw_mono["mono4"]
    df["is_8event_strict_raw"] = raw_mono["strict8"]
    df["is_full_causal_raw"] = raw_mono["full_causal"]

    for c in ["出钢结束时间", "重罐吊起时间", "LF出处理位时间", "LF重罐吊起时间", "RH处理结束时间", "RH吊起时间", "吊至连铸机时间", "开浇时间", "停浇时间", "空包在连铸位吊起时间"]:
        df[f"{c}_raw"] = df[c]

    # 钟差容忍修复 (<= 3 min)
    df_rep, skew_flag, skew_cnt = repair_clock_skew(df, max_skew_min=3.0)
    rep_mono = check_monotonic_flags(df_rep)
    df_rep["is_4anchor_mono_repaired"] = rep_mono["mono4"]
    df_rep["is_8event_strict_repaired"] = rep_mono["strict8"]
    df_rep["is_full_causal_repaired"] = rep_mono["full_causal"]
    df_rep["clock_skew_repaired_flag"] = skew_flag
    df_rep["clock_skew_repaired_count"] = skew_cnt

    # 排序: 按物理开始时间升序
    df_rep["sort_time"] = (
        df_rep["空罐放到转炉钢包车时间"]
        .combine_first(df_rep["出钢开始时间"])
        .combine_first(df_rep["出钢结束时间"])
        .combine_first(df_rep["开浇时间"])
    )
    df_rep = df_rep.sort_values("sort_time", ascending=True, na_position="last").reset_index(drop=True)

    # ===== 全部时长先 / 60.0 转成分钟再做过滤/汇总 =====
    # 1. 工序加工耗时 (min)
    df_rep["bof_blow_min"] = diff_min(df_rep, "转炉吹炼开始时间", "转炉吹炼结束时间", 0.0, 120.0)
    df_rep["bof_tap_min"] = diff_min(df_rep, "出钢开始时间", "出钢结束时间", 0.0, 60.0)
    df_rep["lf_proc_min"] = diff_min(df_rep, "LF进处理位时间", "LF出处理位时间", 0.0, 180.0)
    df_rep["lf_stay_min"] = diff_min(df_rep, "重罐落到LF待机位时间", "LF重罐吊起时间", 0.0, 240.0)
    df_rep["rh_proc_min"] = diff_min(df_rep, "RH处理开始时间", "RH处理结束时间", 0.0, 180.0)
    df_rep["rh_stay_min"] = diff_min(df_rep, "RH处理开始时间", "RH吊起时间", 0.0, 240.0)
    df_rep["cc_cast_min"] = diff_min(df_rep, "开浇时间", "停浇时间", 0.0, 180.0)
    df_rep["slag_dump_min"] = diff_min(df_rep, "翻渣开始时间", "翻渣结束时间", 0.0, 60.0)
    df_rep["hot_repair_min"] = diff_min(df_rep, "空罐放置热修位时间", "从热修位吊起时间", 0.0, 240.0)
    df_rep["temp_drop_win_min"] = diff_min(df_rep, "出钢结束时间", "开浇时间", 0.0, 360.0)

    # 2. 7 环节等待耗时 (min, 基于修复后时间戳)
    df_rep["w_bof_seat_min"] = diff_min(df_rep, "空罐放到转炉钢包车时间", "出钢开始时间", 0.0, 240.0)
    df_rep["w_bof_lift_min"] = diff_min(df_rep, "出钢结束时间", "重罐吊起时间", 0.0, 240.0)
    df_rep["w_lf_standby_min"] = diff_min(df_rep, "重罐落到LF待机位时间", "LF进处理位时间", 0.0, 240.0)
    df_rep["w_lf_lift_min"] = diff_min(df_rep, "LF出处理位时间", "LF重罐吊起时间", 0.0, 240.0)
    df_rep["w_rh_lift_min"] = diff_min(df_rep, "RH处理结束时间", "RH吊起时间", 0.0, 240.0)
    df_rep["w_cc_wait_min"] = diff_min(df_rep, "吊至连铸机时间", "开浇时间", 0.0, 240.0)
    df_rep["w_cc_lift_min"] = diff_min(df_rep, "停浇时间", "空包在连铸位吊起时间", 0.0, 240.0)

    # 同时保留未修复 raw 时间戳计算的等待耗时 (供对照)
    df_rep["w_bof_lift_raw_min"] = diff_min(df_rep, "出钢结束时间_raw", "重罐吊起时间_raw", -120.0, 240.0)
    df_rep["raw_car_to_lift_min"] = df_rep["重罐钢车开至吊罐位到重罐吊起时间"].apply(parse_duration_text_to_min)

    # 3. 路线自适应纯转运耗时 (min, 补齐派生的 LF->连铸 转运)
    t_bof_ref = np.full(len(df_rep), np.nan)
    t_ref_ref = np.full(len(df_rep), np.nan)
    t_ref_cc = np.full(len(df_rep), np.nan)
    for i, r in df_rep.iterrows():
        rt = r["精炼路线"]
        # BOF -> Refine1
        if rt in ("仅LF", "LF->RH"):
            if pd.notna(r["重罐吊起时间"]) and pd.notna(r["重罐落到LF待机位时间"]):
                d = sec_to_min((r["重罐落到LF待机位时间"] - r["重罐吊起时间"]).total_seconds())
                if 0.0 <= d <= 60.0:
                    t_bof_ref[i] = d
        elif rt in ("仅RH", "RH->LF"):
            arr = r["重罐吊起至RH旋转位时间"] if pd.notna(r["重罐吊起至RH旋转位时间"]) else r["RH处理开始时间"]
            if pd.notna(r["重罐吊起时间"]) and pd.notna(arr):
                d = sec_to_min((arr - r["重罐吊起时间"]).total_seconds())
                if 0.0 <= d <= 60.0:
                    t_bof_ref[i] = d
        # Refine1 -> Refine2
        if rt == "LF->RH":
            arr = r["重罐吊起至RH旋转位时间"] if pd.notna(r["重罐吊起至RH旋转位时间"]) else r["RH处理开始时间"]
            if pd.notna(r["LF重罐吊起时间"]) and pd.notna(arr):
                d = sec_to_min((arr - r["LF重罐吊起时间"]).total_seconds())
                if 0.0 <= d <= 60.0:
                    t_ref_ref[i] = d
        elif rt == "RH->LF":
            if pd.notna(r["RH吊起时间"]) and pd.notna(r["重罐落到LF待机位时间"]):
                d = sec_to_min((r["重罐落到LF待机位时间"] - r["RH吊起时间"]).total_seconds())
                if 0.0 <= d <= 60.0:
                    t_ref_ref[i] = d
        # Refine_last -> CC (显式补齐 LF->连铸)
        if rt in ("仅LF", "RH->LF"):
            if pd.notna(r["LF重罐吊起时间"]) and pd.notna(r["吊至连铸机时间"]):
                d = sec_to_min((r["吊至连铸机时间"] - r["LF重罐吊起时间"]).total_seconds())
                if 0.0 <= d <= 60.0:
                    t_ref_cc[i] = d
        elif rt in ("仅RH", "LF->RH"):
            if pd.notna(r["RH吊起时间"]) and pd.notna(r["吊至连铸机时间"]):
                d = sec_to_min((r["吊至连铸机时间"] - r["RH吊起时间"]).total_seconds())
                if 0.0 <= d <= 60.0:
                    t_ref_cc[i] = d

    df_rep["t_bof_ref_min"] = t_bof_ref
    df_rep["t_ref_ref_min"] = t_ref_ref
    df_rep["t_ref_cc_min"] = t_ref_cc
    df_rep["t_cc_slag_min"] = diff_min(df_rep, "空包在连铸位吊起时间", "翻渣开始时间", 0.0, 60.0)
    df_rep["t_slag_car_min"] = diff_min(df_rep, "翻渣结束时间", "空罐放下过渡平车时间", 0.0, 60.0)
    df_rep["t_car_cbof_min"] = diff_min(df_rep, "在吊罐位起吊时间", "抵达C炉台车时间", 0.0, 60.0)

    # 4. 计划-实际偏差 (min)
    df_rep["matched_plan_flag"] = df_rep["计划转炉开始时间"].notna() | df_rep["计划浇铸开始时间"].notna()
    df_rep["dev_bof_start_min"] = diff_min(df_rep, "计划转炉开始时间", "出钢开始时间")
    df_rep["dev_bof_end_min"] = diff_min(df_rep, "计划转炉结束时间", "出钢结束时间")
    df_rep["dev_cc_start_min"] = diff_min(df_rep, "计划浇铸开始时间", "开浇时间")
    df_rep["dev_cc_end_min"] = diff_min(df_rep, "计划浇铸结束时间", "停浇时间")

    # 5. 连续 8h 窗口切分 (2026-09-25 00:00 ~ 2026-10-12 08:00, 共 52 窗)
    w0 = pd.Timestamp("2026-09-25 00:00:00")
    ref_t = df_rep["出钢结束时间"].combine_first(df_rep["sort_time"])
    win_idx = np.floor((ref_t - w0).dt.total_seconds() / (8 * 3600.0))
    df_rep["window_8h_id"] = win_idx.where((win_idx >= 0) & (win_idx < 52)).astype("Int64")

    # 剔除临时 raw 对比列前的统计信息
    meta = {
        "n_plan_raw": int(len(plan_raw)),
        "n_plan_valid": int(len(plan)),
        "n_main_raw": int(len(tables["main_raw"])),
        "n_unique_heats": int(len(df_rep)),
        "n_matched_plan_in_heats": int(df_rep["matched_plan_flag"].sum()),
        "n_matched_plan_in_plan": int(plan["熔炼号"].isin(set(df_rep["熔炼号"])).sum()),
    }
    return df_rep, meta


def compute_bottleneck_and_crane_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """计算 EF 3 台 450T 占用率、全满占比、排队空闲比、空重冲突比、连铸早到错配比。"""
    tasks = []

    def add_task(crane, s, e, kind, hid, max_min=30.0, fallback_min=5.0):
        if crane not in EF_450_CRANES:
            return
        if pd.isna(s) and pd.isna(e):
            return
        if pd.isna(s):
            s = e - pd.Timedelta(minutes=fallback_min)
        if pd.isna(e):
            e = s + pd.Timedelta(minutes=fallback_min)
        dur = sec_to_min((e - s).total_seconds())
        if dur < 0.0 or dur > max_min:
            if -5.0 <= dur < 0.0:
                e = s + pd.Timedelta(minutes=fallback_min)
            else:
                return
        if e <= s:
            e = s + pd.Timedelta(minutes=1.0)
        tasks.append((crane, s, e, kind, hid))

    for _, r in df.iterrows():
        hid = r["熔炼号"]
        rt = r["精炼路线"]
        c_bof = r["转炉吊包天车_EF"]
        if rt in ("仅LF", "LF->RH"):
            c1 = c_bof if c_bof in EF_450_CRANES else r["LF放包天车_EF"]
            add_task(c1, r["重罐吊起时间"], r["重罐落到LF待机位时间"], "heavy", hid)
        elif rt in ("仅RH", "RH->LF"):
            arr = r["重罐吊起至RH旋转位时间"] if pd.notna(r["重罐吊起至RH旋转位时间"]) else r["RH处理开始时间"]
            c1 = c_bof if c_bof in EF_450_CRANES else r["RH放包天车_EF"]
            add_task(c1, r["重罐吊起时间"], arr, "heavy", hid)

        if rt == "LF->RH":
            clr = r["LF吊包天车_EF"] if r["LF吊包天车_EF"] in EF_450_CRANES else r["RH放包天车_EF"]
            arr = r["重罐吊起至RH旋转位时间"] if pd.notna(r["重罐吊起至RH旋转位时间"]) else r["RH处理开始时间"]
            add_task(clr, r["LF重罐吊起时间"], arr, "heavy", hid)
        elif rt == "RH->LF":
            crl = r["RH吊包天车_EF"] if r["RH吊包天车_EF"] in EF_450_CRANES else r["LF放包天车_EF"]
            add_task(crl, r["RH吊起时间"], r["重罐落到LF待机位时间"], "heavy", hid)

        c_cc = r["连铸放包天车_EF"]
        if rt in ("仅LF", "RH->LF"):
            clast = c_cc if c_cc in EF_450_CRANES else r["LF吊包天车_EF"]
            add_task(clast, r["LF重罐吊起时间"], r["吊至连铸机时间"], "heavy", hid)
        elif rt in ("仅RH", "LF->RH"):
            clast = c_cc if c_cc in EF_450_CRANES else r["RH吊包天车_EF"]
            add_task(clast, r["RH吊起时间"], r["吊至连铸机时间"], "heavy", hid)

        c_emp = r["连铸吊包天车_EF"] if r["连铸吊包天车_EF"] in EF_450_CRANES else r["翻渣天车_EF"]
        e_emp = r["空罐放下过渡平车时间"] if pd.notna(r["空罐放下过渡平车时间"]) else r["翻渣结束时间"]
        add_task(c_emp, r["空包在连铸位吊起时间"], e_emp, "empty", hid, max_min=40.0, fallback_min=8.0)

        if r["转炉设备号"] == "C" and r["转炉放包天车_EF"] in EF_450_CRANES:
            add_task(r["转炉放包天车_EF"], r["在吊罐位起吊时间"], r["抵达C炉台车时间"], "empty", hid, max_min=20.0, fallback_min=4.0)

        if r["铸余倒出天车_EF"] in EF_450_CRANES and pd.notna(r["铸余渣回收开始时间"]):
            add_task(r["铸余倒出天车_EF"], r["铸余渣回收开始时间"], r["铸余渣回收结束时间"], "empty", hid, max_min=20.0, fallback_min=3.0)

    tdf = pd.DataFrame(tasks, columns=["crane", "start", "end", "kind", "hid"])
    t0 = tdf["start"].min()
    t1 = tdf["end"].max()
    total_min = sec_to_min((t1 - t0).total_seconds())
    tdf["s_m"] = sec_to_min((tdf["start"] - t0).dt.total_seconds())
    tdf["e_m"] = sec_to_min((tdf["end"] - t0).dt.total_seconds())

    def merge_iv(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not ivs:
            return []
        ivs = sorted(ivs)
        res = [[ivs[0][0], ivs[0][1]]]
        for s, e in ivs[1:]:
            if s <= res[-1][1]:
                res[-1][1] = max(res[-1][1], e)
            else:
                res.append([s, e])
        return [(a, b) for a, b in res]

    crane_ivs = {}
    crane_util = {}
    for c in ["4#450", "3#450", "5#450"]:
        sub = tdf[tdf["crane"] == c]
        m = merge_iv(list(zip(sub["s_m"], sub["e_m"])))
        crane_ivs[c] = m
        busy_m = sum(b - a for a, b in m)
        crane_util[c] = round(busy_m / total_min * 100.0, 2)

    events = []
    for c, ivs in crane_ivs.items():
        for a, b in ivs:
            events.append((a, 1))
            events.append((b, -1))
    events.sort()
    cnt = 0
    prev = 0.0
    occ = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    for t, d in events:
        if t > prev:
            occ[cnt] = occ.get(cnt, 0.0) + (t - prev)
        cnt += d
        prev = t

    empty_ivs = merge_iv(list(zip(tdf[tdf["kind"] == "empty"]["s_m"], tdf[tdf["kind"] == "empty"]["e_m"])))

    def overlaps(iv_list: list[tuple[float, float]], s: float, e: float) -> bool:
        for a, b in iv_list:
            if a < e and b > s:
                return True
        return False

    q_specs = [
        ("BOF_lift", "出钢结束时间", "重罐吊起时间", True),
        ("LF_lift", "LF出处理位时间", "LF重罐吊起时间", True),
        ("RH_lift", "RH处理结束时间", "RH吊起时间", True),
        ("CC_empty_lift", "停浇时间", "空包在连铸位吊起时间", False),
    ]
    tot_q = 0
    idle_mid = 0
    idle_start = 0
    heavy_q = 0
    heavy_empty_overlap = 0
    stage_diag = {}
    for name, cs, ce, is_heavy in q_specs:
        sub = df[[cs, ce]].dropna()
        d = sec_to_min((sub[ce] - sub[cs]).dt.total_seconds())
        sub = sub[(d > 1.0) & (d <= 120.0)]
        n_mid = 0
        n_st = 0
        n_emp = 0
        for _, r in sub.iterrows():
            s = sec_to_min((r[cs] - t0).total_seconds())
            e = sec_to_min((r[ce] - t0).total_seconds())
            mid = 0.5 * (s + e)
            busy_mid = sum(1 for c in crane_ivs if overlaps(crane_ivs[c], mid - 0.01, mid + 0.01))
            busy_st = sum(1 for c in crane_ivs if overlaps(crane_ivs[c], s, s + 1.0))
            if busy_mid < 3:
                n_mid += 1
                idle_mid += 1
            if busy_st < 3:
                n_st += 1
                idle_start += 1
            tot_q += 1
            if is_heavy:
                heavy_q += 1
                if overlaps(empty_ivs, s, e):
                    n_emp += 1
                    heavy_empty_overlap += 1
        stage_diag[name] = {
            "count": int(len(sub)),
            "at_least_1_idle_mid_pct": round(n_mid / len(sub) * 100.0, 2) if len(sub) else 0.0,
            "at_least_1_idle_start_pct": round(n_st / len(sub) * 100.0, 2) if len(sub) else 0.0,
            "empty_conflict_pct": round(n_emp / len(sub) * 100.0, 2) if (is_heavy and len(sub)) else None,
        }

    # 连铸早到错配比例
    cc_df = df.dropna(subset=["连铸机设备号", "吊至连铸机时间", "开浇时间", "停浇时间"]).sort_values(["连铸机设备号", "开浇时间"]).copy()
    cc_df["wait_m"] = sec_to_min((cc_df["开浇时间"] - cc_df["吊至连铸机时间"]).dt.total_seconds())
    cc_df["prev_stop"] = cc_df.groupby("连铸机设备号")["停浇时间"].shift(1)
    cc_df["prev_seq"] = cc_df.groupby("连铸机设备号")["连连浇号_对齐"].shift(1)
    cc_df["early_arrival"] = cc_df["吊至连铸机时间"] < cc_df["prev_stop"]
    cc_gt2 = cc_df[(cc_df["wait_m"] > 2.0) & (cc_df["wait_m"] <= 240.0)]
    cc_gt0 = cc_df[(cc_df["wait_m"] > 0.0) & (cc_df["wait_m"] <= 240.0)]
    same_seq_gt2 = cc_gt2[cc_gt2["连连浇号_对齐"] == cc_gt2["prev_seq"]]

    return {
        "total_ef_crane_tasks": int(len(tdf)),
        "span_hours": round(total_min / 60.0, 2),
        "crane_utilization_pct": {
            **crane_util,
            "mean_3crane": round(float(np.mean(list(crane_util.values()))), 2),
        },
        "simultaneous_busy_pct": {
            "0_busy": round(occ[0] / total_min * 100.0, 2),
            "1_busy": round(occ[1] / total_min * 100.0, 2),
            "2_busy": round(occ[2] / total_min * 100.0, 2),
            "3_all_busy": round(occ[3] / total_min * 100.0, 2),
            "at_least_1_idle": round((total_min - occ[3]) / total_min * 100.0, 2),
        },
        "queue_while_idle": {
            "n_queue_events_gt1m": int(tot_q),
            "at_least_1_idle_mid_pct": round(idle_mid / tot_q * 100.0, 2) if tot_q else 0.0,
            "at_least_1_idle_start_pct": round(idle_start / tot_q * 100.0, 2) if tot_q else 0.0,
            "by_stage": stage_diag,
        },
        "empty_vs_heavy_conflict": {
            "n_heavy_queue_events_gt1m": int(heavy_q),
            "overlap_with_empty_return_pct": round(heavy_empty_overlap / heavy_q * 100.0, 2) if heavy_q else 0.0,
        },
        "cc_early_arrival_mismatch": {
            "n_cc_wait_gt2m": int(len(cc_gt2)),
            "early_arrival_gt2m_pct": round(float(cc_gt2["early_arrival"].fillna(False).mean() * 100.0), 2),
            "n_cc_wait_gt0m": int(len(cc_gt0)),
            "early_arrival_gt0m_pct": round(float(cc_gt0["early_arrival"].fillna(False).mean() * 100.0), 2),
            "n_same_seq_gt2m": int(len(same_seq_gt2)),
            "same_seq_early_arrival_pct": round(float(same_seq_gt2["early_arrival"].fillna(False).mean() * 100.0), 2),
        },
    }


def compute_wait_decomposition(df: pd.DataFrame) -> dict[str, Any]:
    """计算等待三分解 (工序内等待 / 行车排队 / 纯转运) 与 7 环节份额。"""
    seg7_defs = [
        ("bof_seat_wait", "转炉座罐待钢", "intra_process", "w_bof_seat_min"),
        ("bof_lift_queue", "转炉出钢后等吊", "crane_queue", "w_bof_lift_min"),
        ("lf_standby_wait", "LF待机位等待", "intra_process", "w_lf_standby_min"),
        ("lf_lift_queue", "LF出站等吊", "crane_queue", "w_lf_lift_min"),
        ("rh_lift_queue", "RH出站等吊", "crane_queue", "w_rh_lift_min"),
        ("cc_accept_wait", "连铸接受位等待", "intra_process", "w_cc_wait_min"),
        ("cc_empty_lift_queue", "连铸停浇等吊", "crane_queue", "w_cc_lift_min"),
    ]
    trans_defs = [
        ("bof_to_refine", "转炉->精炼", "t_bof_ref_min"),
        ("refine_to_refine", "精炼1->精炼2", "t_ref_ref_min"),
        ("refine_to_cc_incl_derived_lf_cc", "精炼->连铸(含派生LF->CC)", "t_ref_cc_min"),
        ("cc_empty_to_slag", "空包吊起->翻渣", "t_cc_slag_min"),
    ]

    def summarize(sub_df: pd.DataFrame) -> dict[str, Any]:
        seg7_res = {}
        intra_h = 0.0
        queue_h = 0.0
        for key, label, cat, col in seg7_defs:
            s = sub_df[col].dropna()
            hrs = float(s.sum() / 60.0)
            if cat == "intra_process":
                intra_h += hrs
            else:
                queue_h += hrs
            seg7_res[key] = {
                "label": label,
                "category": cat,
                "count": int(len(s)),
                "mean_min": round(float(s.mean()), 2) if len(s) else 0.0,
                "median_min": round(float(s.median()), 2) if len(s) else 0.0,
                "p90_min": round(float(s.quantile(0.90)), 2) if len(s) else 0.0,
                "total_hours": round(hrs, 2),
            }
        tot_wait_h = intra_h + queue_h
        for key in seg7_res:
            seg7_res[key]["share_of_wait_pct"] = round(seg7_res[key]["total_hours"] / tot_wait_h * 100.0, 2) if tot_wait_h else 0.0

        trans_res = {}
        trans_h = 0.0
        for key, label, col in trans_defs:
            s = sub_df[col].dropna()
            hrs = float(s.sum() / 60.0)
            trans_h += hrs
            trans_res[key] = {
                "label": label,
                "count": int(len(s)),
                "mean_min": round(float(s.mean()), 2) if len(s) else 0.0,
                "median_min": round(float(s.median()), 2) if len(s) else 0.0,
                "total_hours": round(hrs, 2),
            }

        tot_non_proc_h = intra_h + queue_h + trans_h
        for key in seg7_res:
            seg7_res[key]["share_of_total_nonproc_pct"] = round(seg7_res[key]["total_hours"] / tot_non_proc_h * 100.0, 2) if tot_non_proc_h else 0.0

        return {
            "three_way_breakdown": {
                "intra_process_wait_hours": round(intra_h, 2),
                "intra_process_wait_pct": round(intra_h / tot_non_proc_h * 100.0, 2) if tot_non_proc_h else 0.0,
                "crane_queue_hours": round(queue_h, 2),
                "crane_queue_pct": round(queue_h / tot_non_proc_h * 100.0, 2) if tot_non_proc_h else 0.0,
                "pure_transfer_hours": round(trans_h, 2),
                "pure_transfer_pct": round(trans_h / tot_non_proc_h * 100.0, 2) if tot_non_proc_h else 0.0,
                "total_non_process_hours": round(tot_non_proc_h, 2),
                "total_wait_hours": round(tot_wait_h, 2),
            },
            "seven_segments": seg7_res,
            "pure_transfer_segments": trans_res,
        }

    return {
        "all_unique_heats": summarize(df),
        "strict8_repaired_subset": summarize(df[df["is_8event_strict_repaired"]]),
    }


def run_exp_0_1(df: pd.DataFrame, meta: dict[str, Any]) -> dict[str, Any]:
    """实验 0.1：4 锚点单调口径 vs 8 事件严口径 vs 全链口径 + 出钢结束->吊起差值 + 计划-实际匹配率。"""
    win_valid = df[df["window_8h_id"].notna()]
    win_counts_all = win_valid.groupby("window_8h_id").size()
    win_counts_m4 = win_valid[win_valid["is_4anchor_mono_raw"]].groupby("window_8h_id").size()
    win_counts_s8 = win_valid[win_valid["is_8event_strict_repaired"]].groupby("window_8h_id").size()

    both = df[["w_bof_lift_raw_min", "raw_car_to_lift_min"]].dropna()
    both_pos = both[both["w_bof_lift_raw_min"] >= 0]

    n_all = len(df)
    return {
        "caliber_comparison": {
            "total_unique_heats": int(n_all),
            "4_anchor_monotonic_raw": {
                "count": int(df["is_4anchor_mono_raw"].sum()),
                "pct": round(float(df["is_4anchor_mono_raw"].mean() * 100.0), 2),
                "n_8h_windows": int((win_counts_m4 > 0).sum()),
                "heats_per_8h_win_mean": round(float(win_counts_m4.mean()), 2),
                "heats_per_8h_win_min": int(win_counts_m4.min()),
                "heats_per_8h_win_max": int(win_counts_m4.max()),
            },
            "8_event_strict_raw": {
                "count": int(df["is_8event_strict_raw"].sum()),
                "pct": round(float(df["is_8event_strict_raw"].mean() * 100.0), 2),
            },
            "8_event_strict_repaired_3m": {
                "count": int(df["is_8event_strict_repaired"].sum()),
                "pct": round(float(df["is_8event_strict_repaired"].mean() * 100.0), 2),
                "heats_per_8h_win_mean": round(float(win_counts_s8.mean()), 2),
            },
            "full_20event_causal_raw": {
                "count": int(df["is_full_causal_raw"].sum()),
                "pct": round(float(df["is_full_causal_raw"].mean() * 100.0), 2),
            },
            "full_20event_causal_repaired_3m": {
                "count": int(df["is_full_causal_repaired"].sum()),
                "pct": round(float(df["is_full_causal_repaired"].mean() * 100.0), 2),
                "recovered_by_3m_skew": int(df["is_full_causal_repaired"].sum() - df["is_full_causal_raw"].sum()),
            },
            "8h_window_summary": {
                "total_windows_17_5d": 52,
                "heats_per_win_all_mean": round(float(win_counts_all.mean()), 2),
                "heats_per_win_all_median": round(float(win_counts_all.median()), 2),
                "heats_per_win_all_min": int(win_counts_all.min()),
                "heats_per_win_all_max": int(win_counts_all.max()),
            },
        },
        "tap_end_to_lift_vs_raw_field": {
            "n_paired": int(len(both)),
            "ts_diff_mean_min": round(float(both["w_bof_lift_raw_min"].mean()), 2),
            "ts_diff_median_min": round(float(both["w_bof_lift_raw_min"].median()), 2),
            "ts_diff_pos_only_mean_min": round(float(both_pos["w_bof_lift_raw_min"].mean()), 2),
            "ts_diff_pos_only_median_min": round(float(both_pos["w_bof_lift_raw_min"].median()), 2),
            "raw_car_to_lift_mean_min": round(float(both["raw_car_to_lift_min"].mean()), 2),
            "raw_car_to_lift_median_min": round(float(both["raw_car_to_lift_min"].median()), 2),
            "mean_gap_raw_minus_ts_min": round(float((both["raw_car_to_lift_min"] - both["w_bof_lift_raw_min"]).mean()), 2),
            "median_gap_raw_minus_ts_min": round(float((both["raw_car_to_lift_min"] - both["w_bof_lift_raw_min"]).median()), 2),
        },
        "plan_actual_match": {
            "n_plan_raw": meta["n_plan_raw"],
            "n_plan_valid": meta["n_plan_valid"],
            "n_matched": meta["n_matched_plan_in_plan"],
            "match_rate_pct": round(meta["n_matched_plan_in_plan"] / meta["n_plan_valid"] * 100.0, 2),
            "n_unique_heats": meta["n_unique_heats"],
            "heats_with_plan_pct": round(meta["n_matched_plan_in_heats"] / meta["n_unique_heats"] * 100.0, 2),
        },
    }


def run_exp_0_2(df: pd.DataFrame) -> dict[str, Any]:
    """实验 0.2：按 4 条精炼路线分层统计各段加工、转运与出钢->开浇温降窗。"""
    cols = [
        ("bof_tap_min", "转炉出钢"),
        ("t_bof_ref_min", "转炉->精炼转运"),
        ("lf_proc_min", "LF处理"),
        ("lf_stay_min", "LF总停留"),
        ("rh_proc_min", "RH处理"),
        ("rh_stay_min", "RH总停留"),
        ("t_ref_ref_min", "精炼间转运"),
        ("t_ref_cc_min", "精炼->连铸转运"),
        ("cc_cast_min", "连铸浇铸"),
        ("temp_drop_win_min", "出钢结束->开浇温降窗"),
    ]
    out = {}
    for rt in ["仅LF", "仅RH", "LF->RH", "RH->LF"]:
        g = df[df["精炼路线"] == rt]
        rt_stats = {"count": int(len(g)), "share_pct": round(len(g) / len(df) * 100.0, 2), "metrics": {}}
        for col, label in cols:
            s = g[col].dropna()
            if len(s) >= 5:
                rt_stats["metrics"][col] = {
                    "label": label,
                    "n": int(len(s)),
                    "mean": round(float(s.mean()), 2),
                    "std": round(float(s.std()), 2),
                    "median": round(float(s.median()), 2),
                    "p10": round(float(s.quantile(0.10)), 2),
                    "p90": round(float(s.quantile(0.90)), 2),
                }
        out[rt] = rt_stats
    return out


def run_exp_0_3(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """实验 0.3：26 钢包并发验证 & 1#/2#/3# 过渡平车并发占用。"""
    unique_ladles = sorted(df["钢包号_对齐"].dropna().astype(str).unique().tolist())

    # 钢包周期: 空罐放到转炉钢包车 -> 从热修位吊起 (或回程结束)
    cyc = df.copy()
    cyc["c_start"] = cyc["空罐放到转炉钢包车时间"].combine_first(cyc["出钢开始时间"])
    cyc["c_end"] = (
        cyc["从热修位吊起时间"]
        .combine_first(cyc["空罐放置热修位时间"])
        .combine_first(cyc["空罐放下过渡平车时间"])
        .combine_first(cyc["停浇时间"] + pd.Timedelta(minutes=70))
    )
    cyc = cyc.dropna(subset=["钢包号_对齐", "c_start", "c_end"]).copy()
    dur_h = (cyc["c_end"] - cyc["c_start"]).dt.total_seconds() / 3600.0
    cyc.loc[(dur_h < 0) | (dur_h > 10), "c_end"] = cyc.loc[(dur_h < 0) | (dur_h > 10), "c_start"] + pd.Timedelta(hours=4.5)

    t0 = cyc["c_start"].min()
    t1 = cyc["c_end"].max()
    span_min = sec_to_min((t1 - t0).total_seconds())

    def sweep_concurrency(intervals: list[tuple[float, float]]) -> tuple[dict[int, float], float, int]:
        evs = []
        for s, e in intervals:
            evs.append((s, 1))
            evs.append((e, -1))
        evs.sort()
        cnt = 0
        prev = 0.0
        hist: dict[int, float] = {}
        for t, d in evs:
            if t > prev:
                hist[cnt] = hist.get(cnt, 0.0) + (t - prev)
            cnt += d
            prev = t
        mean_v = sum(k * v for k, v in hist.items()) / span_min
        max_v = max((k for k, v in hist.items() if v > 0), default=0)
        return hist, mean_v, max_v

    # 1) 在线热循环钢包并发 (BOF座罐 -> 从热修位吊起)
    hot_ivs = []
    for _, g in cyc.groupby("钢包号_对齐"):
        ivs = sorted((sec_to_min((r.c_start - t0).total_seconds()), sec_to_min((r.c_end - t0).total_seconds())) for _, r in g.iterrows())
        merged = [list(ivs[0])]
        for s, e in ivs[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        hot_ivs.extend((a, b) for a, b in merged)
    hot_hist, hot_mean, hot_max = sweep_concurrency(hot_ivs)
    ge24_hot = sum(v for k, v in hot_hist.items() if k >= 24) / span_min * 100.0

    # 2) 含站外整备/转运的循环钢包并发 (滚动 24h 活跃钢包数)
    ts_grid = pd.date_range(t0, t1, freq="1h")
    roll24_cnt = []
    hot_hourly = []
    for t in ts_grid:
        tm = sec_to_min((t - t0).total_seconds())
        hot_hourly.append(sum(1 for a, b in hot_ivs if a <= tm <= b))
        sub24 = cyc[(cyc["c_start"] >= t - pd.Timedelta(hours=24)) & (cyc["c_start"] <= t)]
        roll24_cnt.append(int(sub24["钢包号_对齐"].nunique()))

    # 3) 1#/2#/3# 过渡平车并发占用 (回程放下平车->进热修位 + 出整备跨->C炉起吊)
    car_ivs = []
    for _, r in df.iterrows():
        s1, e1 = r["空罐放下过渡平车时间"], r["空罐放置热修位时间"]
        if pd.notna(s1) and pd.notna(e1):
            d1 = sec_to_min((e1 - s1).total_seconds())
            if 0.0 < d1 <= 60.0:
                car_ivs.append((sec_to_min((s1 - t0).total_seconds()), sec_to_min((e1 - t0).total_seconds())))
        s2, e2 = r["天车将包放置在过渡平车时间"], r["在吊罐位起吊时间"]
        if pd.notna(s2) and pd.notna(e2):
            d2 = sec_to_min((e2 - s2).total_seconds())
            if 0.0 < d2 <= 60.0:
                car_ivs.append((sec_to_min((s2 - t0).total_seconds()), sec_to_min((e2 - t0).total_seconds())))

    car_hist, car_mean, car_max = sweep_concurrency(car_ivs)
    car_dist = {str(k): round(v / span_min * 100.0, 2) for k, v in sorted(car_hist.items())}

    metrics = {
        "total_unique_ladles_in_plant": int(len(unique_ladles)),
        "ladle_ids": unique_ladles,
        "hot_circulation_ladles": {
            "cycle_duration_median_h": round(float(dur_h[(dur_h >= 0) & (dur_h <= 10)].median()), 2),
            "concurrent_mean": round(float(hot_mean), 2),
            "concurrent_peak": int(hot_max),
            "ge_24_pct": round(float(ge24_hot), 2),
        },
        "rolling_24h_active_ladles": {
            "mean": round(float(np.mean(roll24_cnt)), 2),
            "peak": int(np.max(roll24_cnt)),
            "ge_24_pct": round(float(np.mean(np.array(roll24_cnt) >= 24) * 100.0), 2),
        },
        "transition_cars_1_2_3": {
            "n_recorded_car_trips": int(len(car_ivs)),
            "concurrent_mean": round(float(car_mean), 3),
            "concurrent_peak": int(car_max),
            "occupancy_dist_pct": car_dist,
            "ge_3_cars_busy_pct": round(sum(v for k, v in car_hist.items() if k >= 3) / span_min * 100.0, 2),
        },
    }
    cache = {
        "hourly_timestamps": [t.strftime("%Y-%m-%d %H:%M") for t in ts_grid],
        "hourly_hot_ladles": hot_hourly,
        "hourly_roll24_ladles": roll24_cnt,
    }
    return metrics, cache


def _pinball(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def run_exp_0_4(df: pd.DataFrame) -> dict[str, Any]:
    """
    实验 0.4：sklearn HistGradientBoostingRegressor 点预测 + 10%/50%/90% 分位数回归。
    严格时间切分：前 70% 训练，后 30% 测试（所有编码与基准均仅在 70% 训练集上拟合）。
    """
    work = df.copy()
    work["plan_hour"] = work["计划转炉开始时间"].dt.hour.astype(float)
    work["tap_delay_min"] = work["dev_bof_start_min"].where(work["dev_bof_start_min"].abs() <= 120.0)

    cat_maps_base = {
        "转炉设备号": {"A": 0.0, "B": 1.0, "C": 2.0},
        "精炼路线": {"仅LF": 0.0, "仅RH": 1.0, "LF->RH": 2.0, "RH->LF": 3.0},
        "班次": {"白": 0.0, "夜": 1.0},
    }
    for col, mp in cat_maps_base.items():
        work[f"{col}_id"] = work[col].map(mp).astype(float)

    base_bof_feats = [
        "转炉设备号_id",
        "精炼路线_id",
        "班次_id",
        "铁水装入量",
        "炉龄",
        "钢水罐空罐重量",
        "钢水罐出钢重量",
        "LF设备号",
        "RH设备号",
        "连铸机设备号",
    ]

    targets = [
        {
            "key": "lf_proc_min",
            "label": "LF处理时间(min)",
            "features": base_bof_feats + ["lf_enter_weight", "lf_enter_temp"],
        },
        {
            "key": "rh_proc_min",
            "label": "RH处理时间(min)",
            "features": base_bof_feats + ["rh_enter_weight", "rh_enter_temp", "rh_mode"],
        },
        {
            "key": "cc_cast_min",
            "label": "连铸浇铸时间(min)",
            "features": base_bof_feats + ["cc_speed", "cc_width", "cc_steel_weight", "lf_exit_temp", "rh_exit_temp"],
        },
        {
            "key": "tap_delay_min",
            "label": "出钢延迟风险(min)",
            "features": base_bof_feats + ["plan_hour"],
        },
    ]

    results = {}
    for spec in targets:
        tkey = spec["key"]
        sub = work.dropna(subset=[tkey, "sort_time"]).sort_values("sort_time").reset_index(drop=True)
        n = len(sub)
        n_train = int(np.floor(n * 0.70))
        train_df = sub.iloc[:n_train].copy()
        test_df = sub.iloc[n_train:].copy()

        # 仅在训练集上统计钢种 (出钢记号) 平滑目标均值编码 (严禁未来泄露)
        g_mean = float(train_df[tkey].mean())
        grade_stats = train_df.groupby("出钢记号")[tkey].agg(["count", "mean"])
        smooth = 10.0
        grade_enc_map = ((grade_stats["count"] * grade_stats["mean"] + smooth * g_mean) / (grade_stats["count"] + smooth)).to_dict()
        train_df["steel_grade_te"] = train_df["出钢记号"].map(grade_enc_map).fillna(g_mean)
        test_df["steel_grade_te"] = test_df["出钢记号"].map(grade_enc_map).fillna(g_mean)

        feat_cols = spec["features"] + ["steel_grade_te"]
        X_train = train_df[feat_cols].to_numpy(dtype=float)
        y_train = train_df[tkey].to_numpy(dtype=float)
        X_test = test_df[feat_cols].to_numpy(dtype=float)
        y_test = test_df[tkey].to_numpy(dtype=float)

        # 1) 全局常数均值
        g_q10 = float(np.quantile(y_train, 0.10))
        g_q50 = float(np.quantile(y_train, 0.50))
        g_q90 = float(np.quantile(y_train, 0.90))
        pred_g = np.full_like(y_test, g_mean)
        q10_g = np.full_like(y_test, g_q10)
        q90_g = np.full_like(y_test, g_q90)

        # 2) 路径分层均值
        r_stats = train_df.groupby("精炼路线")[tkey].agg(
            mean="mean",
            q10=lambda s: np.quantile(s, 0.10),
            q50=lambda s: np.quantile(s, 0.50),
            q90=lambda s: np.quantile(s, 0.90),
        )
        pred_r = test_df["精炼路线"].map(r_stats["mean"]).fillna(g_mean).to_numpy(dtype=float)
        q10_r = test_df["精炼路线"].map(r_stats["q10"]).fillna(g_q10).to_numpy(dtype=float)
        q90_r = test_df["精炼路线"].map(r_stats["q90"]).fillna(g_q90).to_numpy(dtype=float)

        # 3) HistGradientBoostingRegressor 点预测 + 10%/50%/90% 分位数回归 (正则化防小样本时序过拟合)
        hgbr_pt = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=80,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=30,
            l2_regularization=5.0,
            random_state=42,
        )
        hgbr_pt.fit(X_train, y_train)
        pred_h = hgbr_pt.predict(X_test)

        q_preds = {}
        for q in (0.10, 0.50, 0.90):
            m_q = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=80,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=30,
                l2_regularization=5.0,
                random_state=42,
            )
            m_q.fit(X_train, y_train)
            q_preds[q] = m_q.predict(X_test)

        # 保证分位数单调 q10 <= q50 <= q90
        q_stack = np.sort(np.vstack([q_preds[0.10], q_preds[0.50], q_preds[0.90]]), axis=0)
        q10_h, q50_h, q90_h = q_stack[0], q_stack[1], q_stack[2]

        def eval_metrics(y_t: np.ndarray, y_p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, float]:
            return {
                "mae": round(float(mean_absolute_error(y_t, y_p)), 3),
                "rmse": round(float(root_mean_squared_error(y_t, y_p)), 3),
                "coverage_pi80_q10_q90_pct": round(float(np.mean((y_t >= lo) & (y_t <= hi)) * 100.0), 2),
                "coverage_upper_q90_pct": round(float(np.mean(y_t <= hi) * 100.0), 2),
                "avg_interval_width_min": round(float(np.mean(hi - lo)), 2),
                "pinball_q90": round(_pinball(y_t, hi, 0.90), 3),
            }

        results[tkey] = {
            "label": spec["label"],
            "n_total": int(n),
            "n_train": int(n_train),
            "n_test": int(len(test_df)),
            "train_mean": round(g_mean, 2),
            "test_mean": round(float(y_test.mean()), 2),
            "global_mean_baseline": eval_metrics(y_test, pred_g, q10_g, q90_g),
            "route_stratified_baseline": eval_metrics(y_test, pred_r, q10_r, q90_r),
            "hgbr_conditional": {
                **eval_metrics(y_test, pred_h, q10_h, q90_h),
                "median_mae": round(float(mean_absolute_error(y_test, q50_h)), 3),
            },
        }
    return results


def main() -> None:
    print("=== Q0: 开始重新核验 12 张原始表并构建基准数据集 ===")
    tables = load_all_raw_tables()
    crane_roles = verify_crane_roles(tables)
    df_heats, meta = build_clean_heats_dataset(tables)

    bottleneck = compute_bottleneck_and_crane_metrics(df_heats)
    wait_decomp = compute_wait_decomposition(df_heats)
    exp01 = run_exp_0_1(df_heats, meta)
    exp02 = run_exp_0_2(df_heats)
    exp03, cache03 = run_exp_0_3(df_heats)
    exp04 = run_exp_0_4(df_heats)

    # 导出唯一基准数据集 work/clean_heats.parquet (统一 object 列为可空 string 避免 pyarrow 混合类型报错)
    df_out = df_heats.copy()
    for col in df_out.columns:
        if df_out[col].dtype == object:
            df_out[col] = df_out[col].apply(
                lambda x: None if pd.isna(x) else (str(int(x)) if isinstance(x, float) and x.is_integer() else str(x).strip())
            ).astype("string")
    parquet_path = WORK_DIR / "clean_heats.parquet"
    df_out.to_parquet(parquet_path, index=False)

    q0_metrics = {
        "dataset_summary": meta,
        "crane_roles_verified": crane_roles,
        "bottleneck_diagnostics": bottleneck,
        "waiting_decomposition": wait_decomp,
        "exp_0_1_calibers": exp01,
        "exp_0_2_routes": exp02,
        "exp_0_3_ladle_and_cars": exp03,
        "exp_0_4_hgbr_quantile": exp04,
    }
    metrics_path = WORK_DIR / "q0_metrics.json"
    metrics_path.write_text(json.dumps(q0_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # 供下游与 plot_all.py 使用的统计汇总缓存
    q0_cache = {
        "three_way_breakdown": wait_decomp["all_unique_heats"]["three_way_breakdown"],
        "seven_segments": wait_decomp["all_unique_heats"]["seven_segments"],
        "pure_transfer_segments": wait_decomp["all_unique_heats"]["pure_transfer_segments"],
        "crane_utilization_pct": bottleneck["crane_utilization_pct"],
        "simultaneous_busy_pct": bottleneck["simultaneous_busy_pct"],
        "queue_while_idle": bottleneck["queue_while_idle"],
        "empty_vs_heavy_conflict": bottleneck["empty_vs_heavy_conflict"],
        "cc_early_arrival_mismatch": bottleneck["cc_early_arrival_mismatch"],
        "route_summary": exp02,
        "ladle_concurrency_series": cache03,
        "transition_cars": exp03["transition_cars_1_2_3"],
        "hgbr_comparison": exp04,
    }
    cache_path = WORK_DIR / "q0_cache.json"
    cache_path.write_text(json.dumps(q0_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Q0 完成] clean_heats.parquet shape={df_heats.shape} -> {parquet_path}")
    print(f"  4锚点={exp01['caliber_comparison']['4_anchor_monotonic_raw']['count']} | 8事件严口径(修复)={exp01['caliber_comparison']['8_event_strict_repaired_3m']['count']} | 全链(修复)={exp01['caliber_comparison']['full_20event_causal_repaired_3m']['count']}")
    print(f"  3台450T利用率={bottleneck['crane_utilization_pct']} | 3车全满={bottleneck['simultaneous_busy_pct']['3_all_busy']}%")
    print(f"  排队时>=1车空闲={bottleneck['queue_while_idle']['at_least_1_idle_mid_pct']}% | 空重冲突={bottleneck['empty_vs_heavy_conflict']['overlap_with_empty_return_pct']}% | 连铸早到错配={bottleneck['cc_early_arrival_mismatch']['early_arrival_gt2m_pct']}%")
    tw = wait_decomp["all_unique_heats"]["three_way_breakdown"]
    print(f"  等待三分解: 工序内={tw['intra_process_wait_pct']}% ({tw['intra_process_wait_hours']}h) | 行车排队={tw['crane_queue_pct']}% ({tw['crane_queue_hours']}h) | 纯转运={tw['pure_transfer_pct']}% ({tw['pure_transfer_hours']}h)")
    print(f"  钢包并发(热循环): mean={exp03['hot_circulation_ladles']['concurrent_mean']}, max={exp03['hot_circulation_ladles']['concurrent_peak']} | 渡车并发: mean={exp03['transition_cars_1_2_3']['concurrent_mean']}, max={exp03['transition_cars_1_2_3']['concurrent_peak']}")


if __name__ == "__main__":
    main()
