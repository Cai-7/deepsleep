# -*- coding: utf-8 -*-
"""
B题：炼钢厂钢包周转与排产优化问题 —— 基于“前向因果”原则的数据清洗与实体对齐脚本

核心原则（前向因果 / Causal Forward-Only）：
1. 物理因果时序校验：同一炉次（熔炼号）沿“转炉 -> LF/RH -> 连铸 -> 空包回程”的时间戳必须满足单调递增，检测并标记时间倒挂异常。
2. 禁止未来信息泄露：
   - 缺失属性/耗时估计仅允许使用当前时刻 t 之前已完工的历史炉次统计量（滚动前向统计）或上游已发生工序的因果延续（carry-forward），绝不使用未来时刻或全局均值反填。
   - 在制未完工炉次（如导出截止时刻 10-12 刚开炉的记录）保留其截断状态，不强行用未来分布捏造完工时间。
3. 实体对齐与跨间过滤：
   - 统一以“熔炼号”为主键（出钢记号不唯一，不可作主键），对齐“钢包号 / pes罐号 / 临时罐号”。
   - 剔除出钢计划中的 `-2` 占位行。
   - 区分 E-F 跨行车（2#150, 4#450, 3#450, 5#450, 1#150）与 H-G 跨铁水行车（兑铁天车）。
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "附数据文件"
OUT_DIR = BASE_DIR / "cleaned_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# E-F 跨合法行车集合（由西向东：2#150 -> 4#450 -> 3#450 -> 5#450 -> 1#150）
EF_CRANES = {"2#150", "4#450", "3#450", "5#450", "1#150"}

# 工序时间信息.xlsx 中核心因果时间链（按工艺发生先后排列）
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


def safe_to_datetime(series: pd.Series) -> pd.Series:
    """将时间列安全转换为 datetime，非法值转为 NaT。"""
    return pd.to_datetime(series, errors="coerce")


def read_excel_auto(path: Path) -> pd.DataFrame:
    """读取 .xlsx 或 .xls 文件，并清理重复列名。"""
    if path.suffix.lower() == ".xls":
        df = pd.read_excel(path, engine="xlrd")
    else:
        df = pd.read_excel(path, engine="openpyxl")
    # 清理列名首尾空格
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_and_clean_plan() -> pd.DataFrame:
    """读取并清洗出钢计划表单.xls（剔除 -2 占位符）。"""
    plan_path = DATA_DIR / "出钢计划表单.xls"
    df = read_excel_auto(plan_path)
    raw_n = len(df)

    # 剔除任意关键字段为 -2 或全行含 -2 占位的无效计划
    mask_placeholder = df.apply(
        lambda col: col.astype(str).str.strip().eq("-2")
    ).any(axis=1)
    df_clean = df[~mask_placeholder].copy()
    print(f"[计划表] 原始 {raw_n} 条 -> 剔除 -2 占位后 {len(df_clean)} 条")
    return df_clean


def load_device_tables():
    """读取转炉、LF、RH、连铸分表并提取 E-F 跨行车与身份别名映射。"""
    # 1. 转炉表
    bof_list = []
    for name in ["A炉.xlsx", "B炉.xlsx", "C炉.xlsx"]:
        p = DATA_DIR / name
        if p.exists():
            d = read_excel_auto(p)
            d["来源转炉表"] = name.replace(".xlsx", "")
            bof_list.append(d)
    df_bof = pd.concat(bof_list, ignore_index=True) if bof_list else pd.DataFrame()

    # 2. LF 表（1#LF, 3#LF）
    lf_list = []
    for name in ["1#LF.xlsx", "3#LF.xlsx"]:
        p = DATA_DIR / name
        if p.exists():
            d = read_excel_auto(p)
            d["来源LF表"] = name.replace(".xlsx", "")
            lf_list.append(d)
    df_lf = pd.concat(lf_list, ignore_index=True) if lf_list else pd.DataFrame()

    # 3. RH 表（1#RH, 2#RH）
    rh_list = []
    for name in ["1#RH.xlsx", "2#RH.xlsx"]:
        p = DATA_DIR / name
        if p.exists():
            d = read_excel_auto(p)
            d["来源RH表"] = name.replace(".xlsx", "")
            rh_list.append(d)
    df_rh = pd.concat(rh_list, ignore_index=True) if rh_list else pd.DataFrame()

    # 4. 连铸表（1#/2#/3#连铸）
    cc_list = []
    for name in ["1#连铸.xlsx", "2#连铸.xlsx", "3#连铸.xlsx"]:
        p = DATA_DIR / name
        if p.exists():
            d = read_excel_auto(p)
            d["来源连铸表"] = name.replace(".xlsx", "")
            cc_list.append(d)
    df_cc = pd.concat(cc_list, ignore_index=True) if cc_list else pd.DataFrame()

    return df_bof, df_lf, df_rh, df_cc


def build_causal_identity_map(
    df_bof: pd.DataFrame,
    df_lf: pd.DataFrame,
    df_rh: pd.DataFrame,
    df_cc: pd.DataFrame,
) -> pd.DataFrame:
    """
    按工艺上游 -> 下游的因果顺序，以 `熔炼号` 为唯一主键对齐实体身份：
    钢包号、pes罐号、临时罐号、连连浇号、E-F跨行车指派。
    """
    records = {}

    def ensure_key(heat_id: str):
        if heat_id not in records:
            records[heat_id] = {
                "熔炼号": heat_id,
                "钢包号_对齐": np.nan,
                "pes罐号": np.nan,
                "临时罐号": np.nan,
                "连连浇号": np.nan,
                "转炉放包天车_EF": np.nan,
                "转炉吊包天车_EF": np.nan,
                "LF放包天车_EF": np.nan,
                "LF吊包天车_EF": np.nan,
                "RH放包天车_EF": np.nan,
                "RH吊包天车_EF": np.nan,
                "连铸放包天车_EF": np.nan,
                "连铸吊包天车_EF": np.nan,
            }

    def filter_ef_crane(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        return s if s in EF_CRANES else np.nan

    # 上游 1：转炉
    for _, row in df_bof.iterrows():
        hid = str(row.get("熔炼号", "")).strip()
        if not hid or hid == "nan":
            continue
        ensure_key(hid)
        rec = records[hid]
        if pd.isna(rec["钢包号_对齐"]) and pd.notna(row.get("钢水罐号")):
            rec["钢包号_对齐"] = row.get("钢水罐号")
        if pd.isna(rec["pes罐号"]) and pd.notna(row.get("pes罐号")):
            rec["pes罐号"] = row.get("pes罐号")
        if pd.isna(rec["临时罐号"]) and pd.notna(row.get("钢水罐临时罐号")):
            rec["临时罐号"] = row.get("钢水罐临时罐号")
        # 注意：跳过“兑铁天车”（属于 H-G 铁水跨），仅提取炉后 E-F 跨天车
        rec["转炉放包天车_EF"] = filter_ef_crane(row.get("炉后放包天车"))
        rec["转炉吊包天车_EF"] = filter_ef_crane(row.get("炉后吊包天车"))

    # 上游 2：LF
    for _, row in df_lf.iterrows():
        hid = str(row.get("熔炼号", "")).strip()
        if not hid or hid == "nan":
            continue
        ensure_key(hid)
        rec = records[hid]
        if pd.isna(rec["钢包号_对齐"]) and pd.notna(row.get("钢包号")):
            rec["钢包号_对齐"] = row.get("钢包号")
        if pd.isna(rec["临时罐号"]) and pd.notna(row.get("临时罐号")):
            rec["临时罐号"] = row.get("临时罐号")
        rec["LF放包天车_EF"] = filter_ef_crane(row.get("放包天车"))
        rec["LF吊包天车_EF"] = filter_ef_crane(row.get("吊包天车"))

    # 上游 3：RH
    for _, row in df_rh.iterrows():
        hid = str(row.get("熔炼号", "")).strip()
        if not hid or hid == "nan":
            continue
        ensure_key(hid)
        rec = records[hid]
        if pd.isna(rec["钢包号_对齐"]) and pd.notna(row.get("钢包号")):
            rec["钢包号_对齐"] = row.get("钢包号")
        if pd.isna(rec["临时罐号"]) and pd.notna(row.get("临时罐号")):
            rec["临时罐号"] = row.get("临时罐号")
        rec["RH放包天车_EF"] = filter_ef_crane(row.get("放包天车"))
        rec["RH吊包天车_EF"] = filter_ef_crane(row.get("吊包天车"))

    # 下游 4：连铸
    for _, row in df_cc.iterrows():
        hid = str(row.get("熔炼号", "")).strip()
        if not hid or hid == "nan":
            continue
        ensure_key(hid)
        rec = records[hid]
        if pd.isna(rec["钢包号_对齐"]) and pd.notna(row.get("钢包号")):
            rec["钢包号_对齐"] = row.get("钢包号")
        if pd.isna(rec["临时罐号"]) and pd.notna(row.get("临时罐号")):
            rec["临时罐号"] = row.get("临时罐号")
        if pd.notna(row.get("连连浇号")):
            rec["连连浇号"] = row.get("连连浇号")
        rec["连铸放包天车_EF"] = filter_ef_crane(row.get("放包天车"))
        rec["连铸吊包天车_EF"] = filter_ef_crane(row.get("吊包天车"))

    return pd.DataFrame(records.values())


def check_causal_monotonicity(df_main: pd.DataFrame) -> pd.DataFrame:
    """
    前向因果时序校验（支持 LF->RH 与 RH->LF 两种双向精炼路线）：
    检查每条炉次沿“转炉 -> 精炼块(按实际先后顺序) -> 连铸 -> 空包回程”的非空时间戳是否严格满足单调不减。
    """
    available_cols = [c for c in CAUSAL_TIME_CHAIN if c in df_main.columns]
    for c in available_cols:
        df_main[c] = safe_to_datetime(df_main[c])

    bof_cols = [c for c in ["空罐放到转炉钢包车时间", "出钢开始时间", "出钢结束时间", "重罐吊起时间"] if c in df_main.columns]
    lf_cols = [c for c in ["重罐落到LF待机位时间", "LF进处理位时间", "LF出处理位时间", "LF重罐吊起时间"] if c in df_main.columns]
    rh_cols = [c for c in ["RH处理开始时间", "RH处理结束时间", "RH吊起时间"] if c in df_main.columns]
    tail_cols = [c for c in [
        "吊至连铸机时间", "开浇时间", "停浇时间", "空包在连铸位吊起时间",
        "翻渣开始时间", "翻渣结束时间", "空罐放下过渡平车时间", "空罐放置热修位时间", "从热修位吊起时间"
    ] if c in df_main.columns]

    violations = []
    is_complete_chain = []
    routes = []

    for _, row in df_main.iterrows():
        lf_times = [row[c] for c in lf_cols if pd.notna(row[c])]
        rh_times = [row[c] for c in rh_cols if pd.notna(row[c])]

        if lf_times and rh_times:
            if min(rh_times) < min(lf_times):
                route = "RH->LF"
                refine_cols = rh_cols + lf_cols
            else:
                route = "LF->RH"
                refine_cols = lf_cols + rh_cols
        elif lf_times:
            route = "仅LF"
            refine_cols = lf_cols
        elif rh_times:
            route = "仅RH"
            refine_cols = rh_cols
        else:
            route = "无精炼记录"
            refine_cols = []
        routes.append(route)

        ordered_cols = bof_cols + refine_cols + tail_cols
        prev_t = None
        prev_col = None
        bad = []
        for c in ordered_cols:
            t = row[c]
            if pd.notna(t):
                if prev_t is not None and t < prev_t:
                    bad.append(f"{c}({t}) < {prev_col}({prev_t})")
                prev_t = t
                prev_col = c
        violations.append("; ".join(bad) if bad else "")
        has_core = pd.notna(row.get("出钢开始时间")) and pd.notna(row.get("停浇时间"))
        is_complete_chain.append(bool(has_core and len(bad) == 0))

    df_main["精炼路线推断"] = routes
    df_main["因果时序异常"] = violations
    df_main["核心流程完整且因果一致"] = is_complete_chain
    return df_main


def causal_rolling_imputation(df_main: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """
    前向因果缺失估计（严禁使用未来时刻值）：
    1. 按“空罐放到转炉钢包车时间”升序排列（真实物理发生顺序）。
    2. 对数值型工序耗时列，若某历史炉次局部缺失，仅用当前时刻之前最近 `window` 个
       同类设备/正常完工炉次的因果滚动中位数进行参考估计（并保留原始列与填补标志）。
    3. 对于导出截止时刻尚在进行的在制炉次（核心流程未完工），仅输出因果估计参考，不覆盖原始缺失。
    """
    sort_col = "空罐放到转炉钢包车时间"
    if sort_col in df_main.columns:
        df_main = df_main.sort_values(sort_col, ascending=True, na_position="first").reset_index(drop=True)

    # 计算关键工艺耗时（分钟）
    def diff_min(end_col, start_col):
        if end_col in df_main.columns and start_col in df_main.columns:
            return (df_main[end_col] - df_main[start_col]).dt.total_seconds() / 60.0
        return pd.Series(np.nan, index=df_main.index)

    df_main["转炉出钢耗时_分"] = diff_min("出钢结束时间", "出钢开始时间")
    df_main["LF纯停留耗时_分"] = diff_min("LF重罐吊起时间", "重罐落到LF待机位时间")
    df_main["RH纯停留耗时_分"] = diff_min("RH吊起时间", "RH处理开始时间")
    df_main["连铸浇铸耗时_分"] = diff_min("停浇时间", "开浇时间")
    df_main["连铸座包等待_分"] = diff_min("开浇时间", "吊至连铸机时间")

    # 剔除明显物理异常的负值耗时（标记为 NaN）
    duration_cols = [
        "转炉出钢耗时_分",
        "LF纯停留耗时_分",
        "RH纯停留耗时_分",
        "连铸浇铸耗时_分",
        "连铸座包等待_分",
    ]
    for col in duration_cols:
        df_main.loc[df_main[col] < 0, col] = np.nan
        # 严格前向因果滚动参考值：shift(1) 确保绝不包含当前及未来行
        df_main[f"{col}_因果前向参考"] = (
            df_main[col].shift(1).rolling(window=window, min_periods=5).median()
        )

    return df_main


def main():
    print("=== 开始执行 B 题前向因果数据清洗 ===")
    df_plan = load_and_clean_plan()
    df_bof, df_lf, df_rh, df_cc = load_device_tables()

    # 读取综合主表
    main_path = DATA_DIR / "工序时间信息.xlsx"
    df_main = read_excel_auto(main_path)
    df_main["熔炼号"] = df_main["熔炼号"].astype(str).str.strip()
    print(f"[主表] 工序时间信息共 {len(df_main)} 条")

    # 1. 因果实体对齐
    df_id = build_causal_identity_map(df_bof, df_lf, df_rh, df_cc)
    df_merged = df_main.merge(df_id, on="熔炼号", how="left")

    # 2. 前向因果时序校验
    df_checked = check_causal_monotonicity(df_merged)
    n_bad = (df_checked["因果时序异常"] != "").sum()
    n_ok = df_checked["核心流程完整且因果一致"].sum()
    print(f"[因果校验] 时序倒挂异常 {n_bad} 条 | 核心流程完整且因果一致 {n_ok} 条")

    # 3. 前向因果滚动耗时参考
    df_final = causal_rolling_imputation(df_checked, window=30)

    # 4. 导出清洗结果
    df_plan.to_csv(OUT_DIR / "clean_出钢计划.csv", index=False, encoding="utf-8-sig")
    df_final.to_csv(OUT_DIR / "clean_工序主表_全量.csv", index=False, encoding="utf-8-sig")
    df_final[df_final["核心流程完整且因果一致"]].to_csv(
        OUT_DIR / "clean_工序主表_完整因果链.csv", index=False, encoding="utf-8-sig"
    )
    print(f"=== 清洗完成！结果已保存至 {OUT_DIR} ===")


if __name__ == "__main__":
    main()
