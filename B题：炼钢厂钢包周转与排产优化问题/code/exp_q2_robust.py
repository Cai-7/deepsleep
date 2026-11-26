# -*- coding: utf-8 -*-
"""
Q2 运动学建模与随机鲁棒调度实验脚本 (code/exp_q2_robust.py)

严格遵循《编程手详细实验与建模计划.md》与单位红线（所有时长均先 /60.0 转成分钟）：
1. 实验 2.1：多维场景生成器对比（Bootstrap / 独立采样 / 多元高斯 / 高斯 Copula / 条件残差 MLP），
   评估 D1(延误三元)、D2(等待二元)、D3(核心多维) 上的标准化 Energy Distance、MMD、联合 CVaR(0.95) 误差及采样噪声地板倍数，
   并专项对比“独立采样 vs 高斯 Copula”以量化忽略负相关追赶效应导致的 CVaR 高估。
2. 实验 2.2：分段梯形/三角形速度剖面与无量纲群 Π = d * a / v_max^2 扫描，
   覆盖 v_max in [0.8, 1.8] m/s, a in [0.2, 0.9] m/s^2, eta in [0.5, 0.9]，产出 Π-等待曲线与龙卷风敏感性数据。
3. 实验 2.3：连铸接受位单边缓冲 b in {0, 3, 6, 9, 12, 15, 18, 22} min 的 200 次 Copula 联合蒙特卡洛寻优，
   记录 Mean Wait、CVaR(0.95)、断浇概率与温降超限率，输出 U 型权衡曲线与最优 b*。
4. 实验 2.4：EF 跨 3 台 450T 天车（4#450 < 3#450 < 5#450）避让优先区动态策略对比，
   对比“死等让车”与“预测前瞻让车（选次近空闲车避免跨区交叉）”的冲突等待削减效果。

输出：
- work/q2_metrics.json
- work/q2_cache.json
"""

from __future__ import annotations

import heapq
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# ==================== 全局配置与物理拓扑 ====================
SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = BASE_DIR / "work"
CLEANED_DIR = BASE_DIR / "cleaned_data"

PARQUET_PATH = WORK_DIR / "clean_heats.parquet"
Q0_METRICS_PATH = WORK_DIR / "q0_metrics.json"
DEV_CSV_PATH = CLEANED_DIR / "clean_计划实际偏差.csv"

OUT_METRICS_PATH = WORK_DIR / "q2_metrics.json"
OUT_CACHE_PATH = WORK_DIR / "q2_cache.json"

# 12 工位一维坐标（由西向东，与 Q0/Q1 严格一致）
STATION_COORDS: Dict[str, int] = {
    "3#LF": 0,
    "2#RH": 1,
    "1#RH": 2,
    "1#CC": 3,
    "2#CC": 4,
    "C": 5,
    "B": 6,
    "A": 7,
    "2#LF": 8,
    "1#LF": 9,
    "3#CC": 10,
    "SLAG": 11,
}

# 标准柱距（米/工位格），EF 主跨总长 11 * 18 = 198 m
STATION_PITCH_M = 18.0
# EF 跨 3 台 450T 重车（西 -> 中 -> 东）
CRANE_NAMES = ["4#450", "3#450", "5#450"]
DEFAULT_CRANE_HOME = [1.0, 5.5, 9.5]

# 默认 Q2 运动学标称参数
NOMINAL_V_MAX = 1.2       # m/s
NOMINAL_ACC = 0.5         # m/s^2
NOMINAL_ETA = 0.70        # 避让降速系数
NOMINAL_HOOK_MIN = 2.4    # 吊装/脱钩/微动对位时间（分钟）
CAST_BREAK_TOL_MIN = 2.0  # 同浇次连铸断浇容忍阈值（分钟）
THERMAL_LIMIT_MIN = 125.0 # 出钢结束->开浇温降上限窗口（分钟，超限需补吹/升温惩罚）


# ==================== 工具函数 ====================
def to_jsonable(obj):
    """递归将 numpy / pandas 对象转为标准 JSON 可序列化类型。"""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if pd.isna(obj) if not isinstance(obj, (str, bytes)) else False:
        return None
    return obj


def _resolve_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _parse_dt(df: pd.DataFrame, col: Optional[str]) -> pd.Series:
    if col is None or col not in df.columns:
        return pd.Series(pd.NaT, index=df.index)
    return pd.to_datetime(df[col], errors="coerce")


def _diff_min(end_s: pd.Series, start_s: pd.Series) -> pd.Series:
    """严格先 /60.0 转分钟再返回（不做提前 clip）。"""
    return (end_s - start_s).dt.total_seconds() / 60.0


def load_q2_data() -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    """加载 Q0 产出 clean_heats.parquet、q0_metrics.json 及计划-实际偏差表。"""
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Missing {PARQUET_PATH}; waiting for @q0-data.")
    df = pd.read_parquet(PARQUET_PATH)
    q0_metrics = {}
    if Q0_METRICS_PATH.exists():
        with open(Q0_METRICS_PATH, "r", encoding="utf-8") as f:
            q0_metrics = json.load(f)
    df_dev = pd.read_csv(DEV_CSV_PATH) if DEV_CSV_PATH.exists() else pd.DataFrame()
    return df, q0_metrics, df_dev


def prepare_joint_datasets(
    df: pd.DataFrame, df_dev: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, Tuple[np.ndarray, List[str]]]]:
    """
    构建并严格按时间排序的分钟级联合样本矩阵：
    - D1: 延误三元 (tap_end_delay, refine_catchup_dev, cast_dur_dev) [min]
    - D2: 等待二元 (upstream_wait, cc_wait) [min]
    - D3: 核心多维 5D (tap_dur, refine_stay, cc_wait, cc_cast, slag_return) [min]
    """
    work = df.copy()
    heat_col = _resolve_col(work, ["熔炼号", "heat_id"])
    if heat_col is None:
        raise ValueError("Cannot locate heat ID column in clean_heats.parquet")
    work["heat_id"] = work[heat_col].astype(str).str.strip()

    # 解析核心时间戳
    t_empty_bof = _parse_dt(work, _resolve_col(work, ["空罐放到转炉钢包车时间", "t_empty_bof"]))
    t_tap_s = _parse_dt(work, _resolve_col(work, ["出钢开始时间", "t_tap_start"]))
    t_tap_e = _parse_dt(work, _resolve_col(work, ["出钢结束时间", "t_tap_end"]))
    t_bof_hoist = _parse_dt(work, _resolve_col(work, ["重罐吊起时间", "t_bof_hoist"]))
    t_lf_arr = _parse_dt(work, _resolve_col(work, ["重罐落到LF待机位时间", "t_lf_arrive"]))
    t_lf_in = _parse_dt(work, _resolve_col(work, ["LF进处理位时间", "t_lf_in"]))
    t_lf_out = _parse_dt(work, _resolve_col(work, ["LF出处理位时间", "t_lf_out"]))
    t_lf_hoist = _parse_dt(work, _resolve_col(work, ["LF重罐吊起时间", "t_lf_hoist"]))
    t_rh_s = _parse_dt(work, _resolve_col(work, ["RH处理开始时间", "t_rh_start"]))
    t_rh_e = _parse_dt(work, _resolve_col(work, ["RH处理结束时间", "t_rh_end"]))
    t_rh_hoist = _parse_dt(work, _resolve_col(work, ["RH吊起时间", "t_rh_hoist"]))
    t_cc_arr = _parse_dt(work, _resolve_col(work, ["吊至连铸机时间", "t_cc_arrive"]))
    t_cast_s = _parse_dt(work, _resolve_col(work, ["开浇时间", "t_cast_start"]))
    t_cast_e = _parse_dt(work, _resolve_col(work, ["停浇时间", "t_cast_end"]))
    t_cc_hoist = _parse_dt(work, _resolve_col(work, ["空包在连铸位吊起时间", "t_cc_hoist"]))
    t_slag_e = _parse_dt(work, _resolve_col(work, ["翻渣结束时间", "t_slag_end"]))

    work["_sort_ts"] = t_tap_s.fillna(t_empty_bof).fillna(t_cast_s)
    work = work.sort_values("_sort_ts", ascending=True).reset_index(drop=True)

    # 重算或复用（确保先 /60.0 转分钟）
    t_empty_bof = _parse_dt(work, _resolve_col(work, ["空罐放到转炉钢包车时间", "t_empty_bof"]))
    t_tap_s = _parse_dt(work, _resolve_col(work, ["出钢开始时间", "t_tap_start"]))
    t_tap_e = _parse_dt(work, _resolve_col(work, ["出钢结束时间", "t_tap_end"]))
    t_bof_hoist = _parse_dt(work, _resolve_col(work, ["重罐吊起时间", "t_bof_hoist"]))
    t_lf_arr = _parse_dt(work, _resolve_col(work, ["重罐落到LF待机位时间", "t_lf_arrive"]))
    t_lf_in = _parse_dt(work, _resolve_col(work, ["LF进处理位时间", "t_lf_in"]))
    t_lf_out = _parse_dt(work, _resolve_col(work, ["LF出处理位时间", "t_lf_out"]))
    t_lf_hoist = _parse_dt(work, _resolve_col(work, ["LF重罐吊起时间", "t_lf_hoist"]))
    t_rh_s = _parse_dt(work, _resolve_col(work, ["RH处理开始时间", "t_rh_start"]))
    t_rh_e = _parse_dt(work, _resolve_col(work, ["RH处理结束时间", "t_rh_end"]))
    t_rh_hoist = _parse_dt(work, _resolve_col(work, ["RH吊起时间", "t_rh_hoist"]))
    t_cc_arr = _parse_dt(work, _resolve_col(work, ["吊至连铸机时间", "t_cc_arrive"]))
    t_cast_s = _parse_dt(work, _resolve_col(work, ["开浇时间", "t_cast_start"]))
    t_cast_e = _parse_dt(work, _resolve_col(work, ["停浇时间", "t_cast_end"]))
    t_cc_hoist = _parse_dt(work, _resolve_col(work, ["空包在连铸位吊起时间", "t_cc_hoist"]))
    t_slag_e = _parse_dt(work, _resolve_col(work, ["翻渣结束时间", "t_slag_end"]))

    work["tap_dur_min"] = _diff_min(t_tap_e, t_tap_s)
    work["bof_hoist_wait_min"] = _diff_min(t_bof_hoist, t_tap_e)
    work["lf_wait_min"] = _diff_min(t_lf_in, t_lf_arr)
    work["lf_proc_min"] = _diff_min(t_lf_out, t_lf_in)
    work["lf_post_wait_min"] = _diff_min(t_lf_hoist, t_lf_out)
    work["rh_proc_min"] = _diff_min(t_rh_e, t_rh_s)
    work["rh_post_wait_min"] = _diff_min(t_rh_hoist, t_rh_e)
    work["refine_stay_min"] = _diff_min(t_cc_arr, t_bof_hoist)
    work["cc_wait_min"] = _diff_min(t_cast_s, t_cc_arr)
    work["cc_cast_min"] = _diff_min(t_cast_e, t_cast_s)
    work["slag_ret_min"] = _diff_min(t_slag_e, t_cc_hoist)
    work["tap_to_cast_min"] = _diff_min(t_cast_s, t_tap_e)

    # 汇总上游非连铸等待（分）
    work["upstream_wait_min"] = (
        work["bof_hoist_wait_min"].fillna(0.0)
        + work["lf_wait_min"].fillna(0.0)
        + work["lf_post_wait_min"].fillna(0.0)
        + work["rh_post_wait_min"].fillna(0.0)
    )
    # 仅保留核心因果链完整记录用于统计与分布拟合
    causal_col = _resolve_col(work, ["is_full_causal_repaired", "核心流程完整且因果一致", "is_causal_valid", "causal_valid"])
    if causal_col is not None:
        causal_mask = work[causal_col].astype(bool)
    else:
        causal_mask = (
            work["tap_dur_min"].ge(0)
            & work["refine_stay_min"].ge(0)
            & work["cc_wait_min"].ge(0)
            & work["cc_cast_min"].ge(0)
        )
    df_causal = work[causal_mask].copy().reset_index(drop=True)

    # 合并计划偏差表构造 D1（延误三元）
    if not df_dev.empty:
        dev = df_dev.copy()
        dev["heat_id"] = dev["熔炼号"].astype(str).str.strip()
        for c in ["浇铸开始时间", "浇铸结束时间"]:
            if c in dev.columns:
                dev[c] = pd.to_datetime(dev[c], errors="coerce")
        if "浇铸开始时间" in dev.columns and "浇铸结束时间" in dev.columns:
            dev["plan_cast_dur_min"] = _diff_min(dev["浇铸结束时间"], dev["浇铸开始时间"])
        else:
            dev["plan_cast_dur_min"] = np.nan
        keep_dev = ["heat_id", "出钢结束偏差_分", "开浇偏差_分", "plan_cast_dur_min"]
        keep_dev = [c for c in keep_dev if c in dev.columns]
        m = df_causal.merge(dev[keep_dev], on="heat_id", how="inner")
        m["tap_end_delay_min"] = m["出钢结束偏差_分"]
        m["cast_start_delay_min"] = m["开浇偏差_分"]
        m["refine_catchup_dev_min"] = m["cast_start_delay_min"] - m["tap_end_delay_min"]
        m["cast_dur_dev_min"] = m["cc_cast_min"] - m["plan_cast_dur_min"]
        d1_df = m[["tap_end_delay_min", "refine_catchup_dev_min", "cast_dur_dev_min"]].dropna()
        # 剔除跨天改批极值（保留物理排产延迟 [-60, 120] min 窗口）
        d1_df = d1_df[
            d1_df["tap_end_delay_min"].between(-60.0, 120.0)
            & d1_df["refine_catchup_dev_min"].between(-60.0, 120.0)
            & d1_df["cast_dur_dev_min"].between(-30.0, 60.0)
        ]
    else:
        d1_df = pd.DataFrame(columns=["tap_end_delay_min", "refine_catchup_dev_min", "cast_dur_dev_min"])

    # D2: 等待二元 [bof_hoist_wait_min, cc_wait_min] 与 [upstream_wait_min, cc_wait_min]
    d2_df = df_causal[["bof_hoist_wait_min", "cc_wait_min"]].dropna()
    d2_df = d2_df[(d2_df["bof_hoist_wait_min"] >= 0) & (d2_df["cc_wait_min"] >= 0)]

    # D3: 核心 5 维 [tap_dur_min, refine_stay_min, cc_wait_min, cc_cast_min, slag_ret_min]
    d3_cols = ["tap_dur_min", "refine_stay_min", "cc_wait_min", "cc_cast_min", "slag_ret_min"]
    d3_df = df_causal[d3_cols].dropna()
    d3_df = d3_df[(d3_df >= 0).all(axis=1)]

    datasets = {
        "D1_delay_triad": (d1_df.to_numpy(dtype=float), list(d1_df.columns)),
        "D2_wait_dyad": (d2_df.to_numpy(dtype=float), list(d2_df.columns)),
        "D3_core_5d": (d3_df.to_numpy(dtype=float), list(d3_df.columns)),
    }
    return work, datasets


# ==================== 实验 2.1：场景生成器与度量 ====================
def _nearest_psd_corr(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, eps)
    proj = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(proj))
    corr = proj / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


class GaussianCopulaGenerator:
    """秩变换经验边缘 + 高斯 Copula 相关矩阵生成器。"""

    def __init__(self, seed: int = SEED):
        self.rng = np.random.default_rng(seed)
        self.sorted_cols: List[np.ndarray] = []
        self.corr: Optional[np.ndarray] = None
        self.dim = 0

    def fit(self, X: np.ndarray) -> "GaussianCopulaGenerator":
        n, d = X.shape
        self.dim = d
        self.sorted_cols = [np.sort(X[:, j]) for j in range(d)]
        Z = np.zeros_like(X, dtype=float)
        for j in range(d):
            ranks = stats.rankdata(X[:, j], method="average")
            u = np.clip(ranks / (n + 1.0), 1e-4, 1.0 - 1e-4)
            Z[:, j] = stats.norm.ppf(u)
        corr = np.corrcoef(Z, rowvar=False)
        if np.ndim(corr) == 0:
            corr = np.array([[1.0]])
        self.corr = _nearest_psd_corr(corr)
        return self

    def sample(self, n_samples: int) -> np.ndarray:
        assert self.corr is not None
        Z_sim = self.rng.multivariate_normal(
            mean=np.zeros(self.dim), cov=self.corr, size=n_samples
        )
        U_sim = stats.norm.cdf(Z_sim)
        X_sim = np.zeros((n_samples, self.dim), dtype=float)
        for j in range(self.dim):
            n_tr = len(self.sorted_cols[j])
            grid_u = (np.arange(1, n_tr + 1)) / (n_tr + 1.0)
            X_sim[:, j] = np.interp(U_sim[:, j], grid_u, self.sorted_cols[j])
        return X_sim


class ConditionalResidualMLPGenerator:
    """自回归条件残差神经网络生成器（sklearn MLPRegressor + 经验条件残差）。"""

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.col0_sorted: Optional[np.ndarray] = None
        self.models: List[Tuple[StandardScaler, MLPRegressor, np.ndarray]] = []
        self.dim = 0

    def fit(self, X: np.ndarray) -> "ConditionalResidualMLPGenerator":
        n, d = X.shape
        self.dim = d
        self.col0_sorted = np.sort(X[:, 0])
        self.models = []
        for j in range(1, d):
            scaler = StandardScaler()
            X_in = scaler.fit_transform(X[:, :j])
            y = X[:, j]
            mlp = MLPRegressor(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                alpha=1e-2,
                max_iter=1500,
                tol=1e-3,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=25,
                random_state=self.seed + j,
            )
            mlp.fit(X_in, y)
            resid = y - mlp.predict(X_in)
            self.models.append((scaler, mlp, resid))
        return self

    def sample(self, n_samples: int) -> np.ndarray:
        assert self.col0_sorted is not None
        X_sim = np.zeros((n_samples, self.dim), dtype=float)
        n_tr = len(self.col0_sorted)
        u0 = self.rng.uniform(0.0, 1.0, size=n_samples)
        grid_u = np.arange(1, n_tr + 1) / (n_tr + 1.0)
        X_sim[:, 0] = np.interp(u0, grid_u, self.col0_sorted)
        for idx, (scaler, mlp, resid) in enumerate(self.models):
            j = idx + 1
            X_in = scaler.transform(X_sim[:, :j])
            pred = mlp.predict(X_in)
            r_draw = self.rng.choice(resid, size=n_samples, replace=True)
            X_sim[:, j] = pred + r_draw
        return X_sim


def _sample_generator(name: str, X_train: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = X_train.shape
    if name == "Bootstrap":
        idx = rng.integers(0, n, size=n_samples)
        return X_train[idx].copy()
    if name == "Independent":
        out = np.zeros((n_samples, d), dtype=float)
        for j in range(d):
            idx = rng.integers(0, n, size=n_samples)
            out[:, j] = X_train[idx, j]
        return out
    if name == "Multivariate_Gaussian":
        mu = np.mean(X_train, axis=0)
        cov = np.cov(X_train, rowvar=False) + 1e-5 * np.eye(d)
        return rng.multivariate_normal(mu, cov, size=n_samples)
    if name == "Gaussian_Copula":
        gen = GaussianCopulaGenerator(seed=seed).fit(X_train)
        return gen.sample(n_samples)
    if name == "Conditional_Residual_MLP":
        gen = ConditionalResidualMLPGenerator(seed=seed).fit(X_train)
        return gen.sample(n_samples)
    raise ValueError(f"Unknown generator: {name}")


def compute_energy_distance(A: np.ndarray, B: np.ndarray) -> float:
    """无偏/标准多维 Energy Distance (L2)。"""
    d_ab = cdist(A, B, metric="euclidean").mean()
    d_aa = cdist(A, A, metric="euclidean")
    d_bb = cdist(B, B, metric="euclidean")
    na, nb = len(A), len(B)
    e_aa = d_aa.sum() / max(na * (na - 1), 1)
    e_bb = d_bb.sum() / max(nb * (nb - 1), 1)
    return float(max(0.0, 2.0 * d_ab - e_aa - e_bb))


def compute_mmd_rbf(A: np.ndarray, B: np.ndarray) -> float:
    """基于中位数启发带宽的 RBF MMD^2。"""
    sub_b = B[: min(len(B), 400)]
    dists = cdist(sub_b, sub_b, metric="sqeuclidean")
    med = np.median(dists[dists > 0]) if np.any(dists > 0) else 1.0
    gamma = 1.0 / max(2.0 * med, 1e-6)
    k_aa = np.exp(-gamma * cdist(A, A, metric="sqeuclidean"))
    k_bb = np.exp(-gamma * cdist(B, B, metric="sqeuclidean"))
    k_ab = np.exp(-gamma * cdist(A, B, metric="sqeuclidean"))
    na, nb = len(A), len(B)
    np.fill_diagonal(k_aa, 0.0)
    np.fill_diagonal(k_bb, 0.0)
    mmd2 = (
        k_aa.sum() / max(na * (na - 1), 1)
        + k_bb.sum() / max(nb * (nb - 1), 1)
        - 2.0 * k_ab.mean()
    )
    return float(max(0.0, mmd2))


def compute_cvar(x: np.ndarray, alpha: float = 0.95) -> float:
    q = np.quantile(x, alpha)
    tail = x[x >= q]
    return float(np.mean(tail)) if len(tail) > 0 else float(q)


def run_exp_2_1(datasets: Dict[str, Tuple[np.ndarray, List[str]]]) -> Tuple[dict, dict]:
    """实验 2.1：5 种场景生成器在 D1/D2/D3 上的严格时间切分对比与追赶效应揭示。"""
    gen_names = [
        "Bootstrap",
        "Independent",
        "Multivariate_Gaussian",
        "Gaussian_Copula",
        "Conditional_Residual_MLP",
    ]
    results = {}
    cache_rows = []

    for ds_name, (X, cols) in datasets.items():
        n = len(X)
        n_tr = int(0.70 * n)
        X_tr, X_te = X[:n_tr], X[n_tr:]
        mu_tr = np.mean(X_tr, axis=0)
        sd_tr = np.maximum(np.std(X_tr, axis=0), 1e-6)
        Z_te = (X_te - mu_tr) / sd_tr

        # 估计测试集采样噪声地板（30 次对半切分平均 ED）
        rng_nf = np.random.default_rng(SEED)
        nf_eds = []
        n_half = len(Z_te) // 2
        for _ in range(30):
            perm = rng_nf.permutation(len(Z_te))
            nf_eds.append(compute_energy_distance(Z_te[perm[:n_half]], Z_te[perm[n_half: 2 * n_half]]))
        noise_floor_ed = float(np.mean(nf_eds)) * math.sqrt(0.5)

        # 联合风险和变量（D1: 前两项和为开浇到达延误，总和为全链延误；D2/D3: 全维度总和）
        if ds_name == "D1_delay_triad":
            true_risk = X_te[:, 0] + X_te[:, 1]
            risk_label = "cast_arrival_delay_min (tap_end_delay + refine_catchup)"
        else:
            true_risk = np.sum(X_te, axis=1)
            risk_label = f"joint_sum_min ({'+'.join(cols)})"
        true_cvar95 = compute_cvar(true_risk, 0.95)
        true_var95 = float(np.quantile(true_risk, 0.95))
        corr_mat = np.corrcoef(X, rowvar=False)

        ds_res = {
            "n_total": int(n),
            "n_train": int(n_tr),
            "n_test": int(len(X_te)),
            "columns": cols,
            "risk_variable": risk_label,
            "true_test_var95": true_var95,
            "true_test_cvar95": true_cvar95,
            "empirical_corr_matrix": corr_mat.tolist(),
            "noise_floor_ed": noise_floor_ed,
            "generators": {},
        }

        for g_idx, g_name in enumerate(gen_names):
            ed_list, mmd_list, cvar_list, var_list = [], [], [], []
            for rep in range(5):
                X_gen = _sample_generator(g_name, X_tr, n_samples=1500, seed=SEED + 100 * g_idx + rep)
                Z_gen = (X_gen - mu_tr) / sd_tr
                # 为控制 O(N^2) 速度，抽样 600 点评估 ED/MMD
                ed_list.append(compute_energy_distance(Z_gen[:600], Z_te))
                mmd_list.append(compute_mmd_rbf(Z_gen[:600], Z_te))
                if ds_name == "D1_delay_triad":
                    gen_risk = X_gen[:, 0] + X_gen[:, 1]
                else:
                    gen_risk = np.sum(X_gen, axis=1)
                cvar_list.append(compute_cvar(gen_risk, 0.95))
                var_list.append(float(np.quantile(gen_risk, 0.95)))

            ed_mean = float(np.mean(ed_list))
            mmd_mean = float(np.mean(mmd_list))
            cvar_mean = float(np.mean(cvar_list))
            var_mean = float(np.mean(var_list))
            rel_err = abs(cvar_mean - true_cvar95) / max(abs(true_cvar95), 1e-6)
            signed_err_pct = (cvar_mean - true_cvar95) / max(abs(true_cvar95), 1e-6) * 100.0
            nf_mult = ed_mean / max(noise_floor_ed, 1e-6)

            g_dict = {
                "energy_distance_std": ed_mean,
                "mmd_rbf_std": mmd_mean,
                "noise_floor_multiple": nf_mult,
                "gen_var95": var_mean,
                "gen_cvar95": cvar_mean,
                "cvar95_rel_err": rel_err,
                "cvar95_signed_diff_pct": signed_err_pct,
            }
            ds_res["generators"][g_name] = g_dict
            cache_rows.append({"dataset": ds_name, "generator": g_name, **g_dict})

        results[ds_name] = ds_res

    # 专项对照：独立采样 vs 高斯 Copula 的负相关追赶效应揭示
    d1 = results["D1_delay_triad"]
    ind_cvar = d1["generators"]["Independent"]["gen_cvar95"]
    cop_cvar = d1["generators"]["Gaussian_Copula"]["gen_cvar95"]
    true_cvar = d1["true_test_cvar95"]
    d1_corr_01 = d1["empirical_corr_matrix"][0][1]
    ind_over_cop_min = ind_cvar - cop_cvar
    ind_over_cop_pct = (ind_cvar - cop_cvar) / max(abs(cop_cvar), 1e-6) * 100.0
    ind_over_true_pct = (ind_cvar - true_cvar) / max(abs(true_cvar), 1e-6) * 100.0

    # D3 负相关检验（cast vs slag）
    d3 = results["D3_core_5d"]
    d3_ind_cvar = d3["generators"]["Independent"]["gen_cvar95"]
    d3_cop_cvar = d3["generators"]["Gaussian_Copula"]["gen_cvar95"]

    catchup_contrast = {
        "D1_tap_vs_catchup_corr": float(d1_corr_01),
        "D1_true_test_cvar95_min": float(true_cvar),
        "D1_independent_cvar95_min": float(ind_cvar),
        "D1_gaussian_copula_cvar95_min": float(cop_cvar),
        "D1_independent_overestimation_vs_copula_min": float(ind_over_cop_min),
        "D1_independent_overestimation_vs_copula_pct": float(ind_over_cop_pct),
        "D1_independent_overestimation_vs_true_pct": float(ind_over_true_pct),
        "D3_independent_cvar95_min": float(d3_ind_cvar),
        "D3_gaussian_copula_cvar95_min": float(d3_cop_cvar),
        "D3_independent_vs_copula_diff_min": float(d3_ind_cvar - d3_cop_cvar),
    }

    return {
        "datasets": results,
        "catchup_negative_corr_contrast": catchup_contrast,
    }, {
        "generator_comparison_table": cache_rows,
        "catchup_contrast": catchup_contrast,
    }


# ==================== 分段梯形运动学与 3 车单轨离散事件仿真器 ====================
def kinematic_travel_time_min(
    dist_m: float,
    v_max: float = NOMINAL_V_MAX,
    acc: float = NOMINAL_ACC,
    eta: float = NOMINAL_ETA,
    avoid_active: bool = False,
    gear_factor: float = 1.0,
    hook_min: float = NOMINAL_HOOK_MIN,
) -> Tuple[float, float, str]:
    """
    分段梯形/三角形速度剖面运动学模型（严格返回分钟！）：
    - 无量纲群 Pi = dist_m * acc / v_eff^2
    - Pi < 1: 三角形剖面（未达最高速即减速）
    - Pi >= 1: 梯形剖面（匀加速 -> 多档位匀速 -> 避让区降速至 eta*v_eff -> 匀减速）
    返回: (total_time_min, Pi, profile_type)
    """
    if dist_m <= 1e-6:
        return float(hook_min), 0.0, "stationary"

    v_eff = max(0.1, v_max * gear_factor)
    pi_val = (dist_m * acc) / (v_eff ** 2)

    if pi_val < 1.0:
        profile = "triangular"
        t_move_sec = 2.0 * math.sqrt(dist_m / acc)
        if avoid_active:
            # 避让区降低峰值加速度/巡航速率
            t_move_sec *= 1.0 + 0.25 * (1.0 / max(eta, 0.3) - 1.0)
    else:
        profile = "trapezoidal"
        if not avoid_active:
            t_move_sec = dist_m / v_eff + v_eff / acc
        else:
            alpha_avoid = 0.25
            d_trans = (v_eff ** 2) * (1.0 - eta ** 2) / acc
            d_crit = (v_eff ** 2) / acc
            if dist_m >= d_crit + d_trans:
                t_move_sec = (
                    ((1.0 - alpha_avoid) * dist_m) / v_eff
                    + (alpha_avoid * dist_m) / (eta * v_eff)
                    + v_eff / acc
                    + (v_eff * ((1.0 - eta) ** 2)) / (eta * acc)
                )
            else:
                t_move_sec = (
                    ((1.0 - alpha_avoid) * dist_m) / v_eff
                    + (alpha_avoid * dist_m) / (eta * v_eff)
                    + v_eff / acc
                )

    t_move_min = t_move_sec / 60.0
    return float(t_move_min + hook_min), float(pi_val), profile


def _normalize_device_name(val, kind: str) -> str:
    if pd.isna(val):
        return {"BOF": "B", "LF": "1#LF", "RH": "1#RH", "CC": "2#CC"}[kind]
    s = str(val).strip()
    if kind == "BOF":
        for k in ["A", "B", "C"]:
            if k in s.upper():
                return k
        return "B"
    if kind == "LF":
        return "3#LF" if "3" in s else "1#LF"
    if kind == "RH":
        return "2#RH" if "2" in s else "1#RH"
    if kind == "CC":
        if "1" in s:
            return "1#CC"
        if "3" in s:
            return "3#CC"
        return "2#CC"
    return s


def extract_representative_windows(df: pd.DataFrame, n_windows: int = 5) -> List[List[dict]]:
    """从清洗后的真实数据中切取 n_windows 个高负荷典型 8 小时真实窗口（时间单位：分钟）。"""
    work = df.copy()
    t_tap_s = _parse_dt(work, _resolve_col(work, ["出钢开始时间", "t_tap_start"]))
    t_tap_e = _parse_dt(work, _resolve_col(work, ["出钢结束时间", "t_tap_end"]))
    t_cast_s = _parse_dt(work, _resolve_col(work, ["开浇时间", "t_cast_start"]))
    t_cast_e = _parse_dt(work, _resolve_col(work, ["停浇时间", "t_cast_end"]))

    work["_ts"] = t_tap_e.fillna(t_tap_s)
    work = work[work["_ts"].notna() & t_cast_s.notna() & t_cast_e.notna()].sort_values("_ts").reset_index(drop=True)

    # 基础参数按分钟提取
    work["tap_dur"] = _diff_min(t_tap_e.loc[work.index], t_tap_s.loc[work.index]).clip(lower=2.0, upper=15.0).fillna(5.5)
    work["cc_dur"] = _diff_min(t_cast_e.loc[work.index], t_cast_s.loc[work.index]).clip(lower=28.0, upper=75.0).fillna(41.5)

    # 切分不重叠的 8 小时窗口，选取炉次数在 20~25（接近全厂 21.9 炉/窗均值）的典型满负荷窗口
    t0 = work["_ts"].min()
    if "window_8h_id" in work.columns:
        work = work[work["window_8h_id"].notna()].copy()
        work["win_id"] = work["window_8h_id"].astype(int)
    else:
        work["win_id"] = ((work["_ts"] - t0).dt.total_seconds() / 60.0 // 480.0).astype(int)
    counts = work.groupby("win_id").size()
    valid_wins = counts[(counts >= 20) & (counts <= 26)].sort_values(ascending=False).index.tolist()
    if len(valid_wins) < n_windows:
        valid_wins = counts[counts >= 18].sort_values(ascending=False).index.tolist()
    chosen_wins = sorted(valid_wins[:n_windows])

    route_col = _resolve_col(work, ["精炼路线", "精炼路线推断", "refine_route"])
    bof_col = _resolve_col(work, ["转炉设备号", "bof_id"])
    lf_col = _resolve_col(work, ["LF设备号", "lf_id"])
    rh_col = _resolve_col(work, ["RH设备号", "rh_id"])
    cc_col = _resolve_col(work, ["连铸机设备号", "cc_id"])
    cast_seq_col = _resolve_col(work, ["连连浇号_对齐", "连连浇号", "cast_seq_id"])

    windows = []
    for wid in chosen_wins:
        sub = work[work["win_id"] == wid].sort_values("_ts").reset_index(drop=True)
        w_start = sub["_ts"].min()
        heats = []
        for idx, row in sub.iterrows():
            route = str(row[route_col]) if route_col and pd.notna(row[route_col]) else "仅LF"
            if route not in {"仅LF", "仅RH", "LF->RH", "RH->LF"}:
                route = "仅LF"
            lf_id = _normalize_device_name(row[lf_col] if lf_col else None, "LF")
            rh_id = _normalize_device_name(row[rh_col] if rh_col else None, "RH")
            cc_id = _normalize_device_name(row[cc_col] if cc_col else None, "CC")
            bof_id = _normalize_device_name(row[bof_col] if bof_col else None, "BOF")
            cseq = str(row[cast_seq_col]).strip() if cast_seq_col and pd.notna(row[cast_seq_col]) else f"SEQ_{cc_id}"

            lf_proc = float(row["lf_proc_min"]) if "lf_proc_min" in row and pd.notna(row["lf_proc_min"]) and 15 <= row["lf_proc_min"] <= 110 else 36.5
            rh_proc = float(row["rh_proc_min"]) if "rh_proc_min" in row and pd.notna(row["rh_proc_min"]) and 15 <= row["rh_proc_min"] <= 90 else 38.0
            if route in {"LF->RH", "RH->LF"}:
                lf_proc = min(lf_proc, 34.0)
                rh_proc = min(rh_proc, 35.0)

            heats.append({
                "idx": int(idx),
                "heat_id": str(row.get("熔炼号", f"H{idx}")),
                "bof": bof_id,
                "route": route,
                "lf": lf_id,
                "rh": rh_id,
                "cc": cc_id,
                "cast_seq": cseq,
                "tap_end_nom": float((row["_ts"] - w_start).total_seconds() / 60.0),
                "tap_dur_nom": float(row["tap_dur"]),
                "lf_proc_nom": float(lf_proc),
                "rh_proc_nom": float(rh_proc),
                "cc_dur_nom": float(row["cc_dur"]),
                "slag_dur_nom": 6.5,
            })
        windows.append(heats)
    return windows


def _crane_corridor_blocked(crane_pos: List[float], c_idx: int, target_lo: float, target_hi: float) -> Optional[int]:
    """检查目标区间内是否存在相邻天车阻挡（单轨不可越车 4#450 <= 3#450 <= 5#450）。"""
    lo, hi = min(target_lo, target_hi), max(target_lo, target_hi)
    for other in range(3):
        if other == c_idx:
            continue
        pos = crane_pos[other]
        if (other < c_idx and pos > lo - 0.5) or (other > c_idx and pos < hi + 0.5):
            return other
    return None


def simulate_window(
    heats: List[dict],
    v_max: float = NOMINAL_V_MAX,
    acc: float = NOMINAL_ACC,
    eta: float = NOMINAL_ETA,
    buffer_b: float = 9.0,
    policy: str = "lookahead",
    stochastic_sample: Optional[dict] = None,
    use_uniform_approx: bool = False,
) -> dict:
    """
    EF 跨 3 台 450T 天车单轨不越车 + 精炼 + 连铸连续浇铸事件驱动仿真器（严格按事件时间顺序推进，分钟为单位）。
    - stochastic_sample: 若传入随机扰动字典（来自 Copula/Independent），覆盖出钢延误、精炼波动、浇铸波动。
    - buffer_b: 单边提前缓冲（min），要求理论到达连铸接受位 <= 上一炉预期停浇时刻 - buffer_b。
    - policy: "dead_wait"（就近派车 + 冲突死等）或 "lookahead"（预测前瞻让车 + 重包优先 + 选次近无交叉空闲车）。
    """
    n_h = len(heats)
    machine_free = {"1#LF": 0.0, "3#LF": 0.0, "1#RH": 0.0, "2#RH": 0.0}
    cc_last_end: Dict[str, Optional[float]] = {"1#CC": None, "2#CC": None, "3#CC": None}
    cc_last_seq: Dict[str, Optional[str]] = {"1#CC": None, "2#CC": None, "3#CC": None}

    crane_free = [0.0, 0.0, 0.0]
    crane_pos = list(DEFAULT_CRANE_HOME)

    # 先基于连铸机上一炉理论停浇时刻计算单边缓冲 b 对应的基准 JIT 放行计划（含并行机均衡与迭代消解确定性晚点）
    planned_tap_end = np.zeros(n_h, dtype=float)
    cc_sim_end: Dict[str, Optional[float]] = {"1#CC": None, "2#CC": None, "3#CC": None}
    for i, h in enumerate(heats):
        cc = h["cc"]
        route = h["route"]
        t1 = kinematic_travel_time_min(
            abs(STATION_COORDS[h["bof"]] - STATION_COORDS[h["lf"] if "LF" in route else h["rh"]]) * STATION_PITCH_M,
            v_max=v_max, acc=acc, eta=eta, avoid_active=False, hook_min=NOMINAL_HOOK_MIN
        )[0]
        if route == "仅LF":
            lead_time = t1 + h["lf_proc_nom"] + kinematic_travel_time_min(
                abs(STATION_COORDS[h["lf"]] - STATION_COORDS[cc]) * STATION_PITCH_M,
                v_max=v_max, acc=acc, eta=eta, avoid_active=False, hook_min=NOMINAL_HOOK_MIN
            )[0]
        elif route == "仅RH":
            lead_time = t1 + h["rh_proc_nom"] + kinematic_travel_time_min(
                abs(STATION_COORDS[h["rh"]] - STATION_COORDS[cc]) * STATION_PITCH_M,
                v_max=v_max, acc=acc, eta=eta, avoid_active=False, hook_min=NOMINAL_HOOK_MIN
            )[0]
        elif route == "LF->RH":
            t2 = kinematic_travel_time_min(
                abs(STATION_COORDS[h["lf"]] - STATION_COORDS[h["rh"]]) * STATION_PITCH_M,
                v_max=v_max, acc=acc, eta=eta, avoid_active=False, hook_min=NOMINAL_HOOK_MIN
            )[0]
            t3 = kinematic_travel_time_min(
                abs(STATION_COORDS[h["rh"]] - STATION_COORDS[cc]) * STATION_PITCH_M,
                v_max=v_max, acc=acc, eta=eta, avoid_active=False, hook_min=NOMINAL_HOOK_MIN
            )[0]
            lead_time = t1 + h["lf_proc_nom"] + t2 + h["rh_proc_nom"] + t3
        else:
            t2 = kinematic_travel_time_min(
                abs(STATION_COORDS[h["rh"]] - STATION_COORDS[h["lf"]]) * STATION_PITCH_M,
                v_max=v_max, acc=acc, eta=eta, avoid_active=False, hook_min=NOMINAL_HOOK_MIN
            )[0]
            t3 = kinematic_travel_time_min(
                abs(STATION_COORDS[h["lf"]] - STATION_COORDS[cc]) * STATION_PITCH_M,
                v_max=v_max, acc=acc, eta=eta, avoid_active=False, hook_min=NOMINAL_HOOK_MIN
            )[0]
            lead_time = t1 + h["rh_proc_nom"] + t2 + h["lf_proc_nom"] + t3

        if cc_sim_end[cc] is None:
            planned_tap_end[i] = h["tap_end_nom"]
            cc_sim_end[cc] = planned_tap_end[i] + lead_time + h["cc_dur_nom"]
        else:
            planned_tap_end[i] = cc_sim_end[cc] - buffer_b - lead_time
            est_arr = planned_tap_end[i] + lead_time
            est_cast_start = max(est_arr, cc_sim_end[cc])
            cc_sim_end[cc] = est_cast_start + h["cc_dur_nom"]

    # 轻量迭代均衡精炼机台并将确定性干扰校准至 0 断浇基准（保持与 buffer_b 对齐）
    if stochastic_sample is None:
        pass
    # 先对固定名义计划跑一次前向校零（仅依据名义设备/天车延迟修正确定性晚点）
    nom_lf_free = {"1#LF": -1e6, "3#LF": -1e6}
    nom_rh_free = {"1#RH": -1e6, "2#RH": -1e6}
    balanced_lf: List[str] = []
    balanced_rh: List[str] = []
    for i, h in enumerate(heats):
        route = h["route"]
        t_cur = planned_tap_end[i] + 4.0
        if route == "仅LF":
            lf_c = "1#LF" if nom_lf_free["1#LF"] <= nom_lf_free["3#LF"] else "3#LF"
            s = max(t_cur, nom_lf_free[lf_c])
            # 若名义机台拥堵，轻微提前转炉放行使到达连铸仍满足 buffer_b
            wait_m = max(0.0, s - t_cur)
            planned_tap_end[i] -= wait_m
            nom_lf_free[lf_c] = t_cur + h["lf_proc_nom"]
            balanced_lf.append(lf_c)
            balanced_rh.append(h["rh"])
        elif route == "仅RH":
            rh_c = "1#RH" if nom_rh_free["1#RH"] <= nom_rh_free["2#RH"] else "2#RH"
            s = max(t_cur, nom_rh_free[rh_c])
            wait_m = max(0.0, s - t_cur)
            planned_tap_end[i] -= wait_m
            nom_rh_free[rh_c] = t_cur + h["rh_proc_nom"]
            balanced_lf.append(h["lf"])
            balanced_rh.append(rh_c)
        elif route == "LF->RH":
            lf_c = "1#LF" if nom_lf_free["1#LF"] <= nom_lf_free["3#LF"] else "3#LF"
            rh_c = "1#RH" if nom_rh_free["1#RH"] <= nom_rh_free["2#RH"] else "2#RH"
            s1 = max(t_cur, nom_lf_free[lf_c])
            wait1 = max(0.0, s1 - t_cur)
            t2_arr = t_cur + h["lf_proc_nom"] + 4.0
            s2 = max(t2_arr, nom_rh_free[rh_c])
            wait2 = max(0.0, s2 - t2_arr)
            planned_tap_end[i] -= (wait1 + wait2)
            nom_lf_free[lf_c] = t_cur + h["lf_proc_nom"]
            nom_rh_free[rh_c] = t2_arr + h["rh_proc_nom"]
            balanced_lf.append(lf_c)
            balanced_rh.append(rh_c)
        else:
            rh_c = "1#RH" if nom_rh_free["1#RH"] <= nom_rh_free["2#RH"] else "2#RH"
            lf_c = "1#LF" if nom_lf_free["1#LF"] <= nom_lf_free["3#LF"] else "3#LF"
            s1 = max(t_cur, nom_rh_free[rh_c])
            wait1 = max(0.0, s1 - t_cur)
            t2_arr = t_cur + h["rh_proc_nom"] + 4.0
            s2 = max(t2_arr, nom_lf_free[lf_c])
            wait2 = max(0.0, s2 - t2_arr)
            planned_tap_end[i] -= (wait1 + wait2)
            nom_rh_free[rh_c] = t_cur + h["rh_proc_nom"]
            nom_lf_free[lf_c] = t2_arr + h["lf_proc_nom"]
            balanced_lf.append(lf_c)
            balanced_rh.append(rh_c)

    # 整体平移使基准时刻非负
    min_tap = float(np.min(planned_tap_end)) if n_h > 0 else 0.0
    if min_tap < 0.0:
        planned_tap_end = planned_tap_end - min_tap

    if stochastic_sample is not None:
        tap_delays = stochastic_sample["tap_delay"]
        catchup_devs = stochastic_sample["catchup_dev"]
        cast_devs = stochastic_sample["cast_dev"]
    else:
        tap_delays = np.zeros(n_h)
        catchup_devs = np.zeros(n_h)
        cast_devs = np.zeros(n_h)

    # 每炉工艺步骤序列
    heat_steps: List[List[Tuple[str, float]]] = []
    heat_tap_time = np.zeros(n_h, dtype=float)
    heat_crane_wait = np.zeros(n_h, dtype=float)
    heat_conflict_wait = np.zeros(n_h, dtype=float)
    heat_mach_wait = np.zeros(n_h, dtype=float)
    cc_waits = []
    tap_to_cast_list = []
    cast_breaks = 0
    cast_transitions = 0
    temp_violations = 0
    conflict_events = 0
    avoid_slowdowns = 0

    event_heap = []
    seq_counter = 0

    def push_event(t: float, etype: str, payload):
        nonlocal seq_counter
        seq_counter += 1
        heapq.heappush(event_heap, (float(t), seq_counter, etype, payload))

    for i, h in enumerate(heats):
        catchup = float(catchup_devs[i])
        route = h["route"]
        if route == "仅LF":
            steps = [(balanced_lf[i], max(15.0, h["lf_proc_nom"] + catchup))]
        elif route == "仅RH":
            steps = [(balanced_rh[i], max(15.0, h["rh_proc_nom"] + catchup))]
        elif route == "LF->RH":
            steps = [
                (balanced_lf[i], max(14.0, h["lf_proc_nom"] + 0.5 * catchup)),
                (balanced_rh[i], max(14.0, h["rh_proc_nom"] + 0.5 * catchup)),
            ]
        else:
            steps = [
                (balanced_rh[i], max(14.0, h["rh_proc_nom"] + 0.5 * catchup)),
                (balanced_lf[i], max(14.0, h["lf_proc_nom"] + 0.5 * catchup)),
            ]
        heat_steps.append(steps)
        t_tap = max(0.0, float(planned_tap_end[i] + tap_delays[i]))
        heat_tap_time[i] = t_tap
        push_event(t_tap, "REQ_CRANE", (i, 0, h["bof"], steps[0][0], True))

    # 等待队列: [req_time, priority(0重/1空), seq, heat_idx, step_idx, src, dst, is_heavy]
    pending_crane_tasks: List[list] = []

    def try_dispatch(now: float):
        nonlocal conflict_events, avoid_slowdowns, seq_counter
        while pending_crane_tasks:
            idle_cranes = [c for c in range(3) if crane_free[c] <= now + 1e-9]
            if not idle_cranes:
                break

            if policy == "dead_wait":
                pending_crane_tasks.sort(key=lambda x: (x[0], x[2]))
            else:
                # 重包优先于空包回程
                pending_crane_tasks.sort(key=lambda x: (x[1], x[0], x[2]))

            task = pending_crane_tasks[0]
            req_t, _, _, h_idx, step_idx, src_name, dst_name, is_heavy = task
            src = float(STATION_COORDS[src_name])
            dst = float(STATION_COORDS[dst_name])

            if policy == "dead_wait":
                # 死等策略：按当前空间位置找全局最近天车；若正忙或通道被占用车阻挡则死等
                nearest = min(range(3), key=lambda c: (abs(crane_pos[c] - src), c))
                blocker = _crane_corridor_blocked(crane_pos, nearest, min(crane_pos[nearest], src, dst), max(crane_pos[nearest], src, dst))
                if crane_free[nearest] > now + 1e-9:
                    # 最近车仍在忙，死等至其空闲再重试
                    break
                if blocker is not None and crane_free[blocker] > now + 1e-9:
                    # 通道被忙车阻挡，死等至阻挡车结束
                    break
                chosen = nearest
                avoid_flag = blocker is not None
                blk_penalty = 1.2 if avoid_flag else 0.0
            else:
                # 前瞻策略：评估所有空闲天车，避免跨区交叉并优先选无冲突车或次近空闲车
                best_opt = None
                for c in idle_cranes:
                    blocker = _crane_corridor_blocked(crane_pos, c, min(crane_pos[c], src, dst), max(crane_pos[c], src, dst))
                    # 若阻挡车正忙且不可让行，跳过改选次近无交叉空闲车
                    if blocker is not None and crane_free[blocker] > now + 1e-9:
                        continue
                    avoid_flag = blocker is not None
                    # 空闲邻车可提前协同退避，仅有轻微降速惩罚
                    blk_penalty = 0.25 if avoid_flag else 0.0
                    dist_empty = abs(crane_pos[c] - src) * STATION_PITCH_M
                    dist_load = abs(dst - src) * STATION_PITCH_M
                    if use_uniform_approx:
                        te = (dist_empty / max(v_max, 0.1)) / 60.0
                        tl = (dist_load / max(v_max, 0.1)) / 60.0 + NOMINAL_HOOK_MIN
                    else:
                        te = kinematic_travel_time_min(dist_empty, v_max, acc, eta, False, 1.0, 0.0)[0]
                        tl = kinematic_travel_time_min(dist_load, v_max, acc, eta, avoid_flag, 1.0, NOMINAL_HOOK_MIN)[0]
                    arr_est = now + blk_penalty + te + tl
                    score = (arr_est, abs(crane_pos[c] - src))
                    if best_opt is None or score < best_opt[0]:
                        best_opt = (score, c, te, tl, avoid_flag, blk_penalty)

                if best_opt is None:
                    # 所有空闲车均被活跃忙车阻挡，等待下一次 CRANE_DONE
                    break
                _, chosen, t_empty_min, t_load_min, avoid_flag, blk_penalty = best_opt

            if policy == "dead_wait":
                dist_empty = abs(crane_pos[chosen] - src) * STATION_PITCH_M
                dist_load = abs(dst - src) * STATION_PITCH_M
                if use_uniform_approx:
                    t_empty_min = (dist_empty / max(v_max, 0.1)) / 60.0
                    t_load_min = (dist_load / max(v_max, 0.1)) / 60.0 + NOMINAL_HOOK_MIN
                else:
                    t_empty_min = kinematic_travel_time_min(dist_empty, v_max, acc, eta, False, 1.0, 0.0)[0]
                    t_load_min = kinematic_travel_time_min(dist_load, v_max, acc, eta, avoid_flag, 1.0, NOMINAL_HOOK_MIN)[0]

            pending_crane_tasks.pop(0)
            wait_total = max(0.0, now - req_t) + blk_penalty
            cfw = blk_penalty + (max(0.0, now - req_t) if avoid_flag else 0.0)
            if avoid_flag or wait_total > 0.2:
                conflict_events += 1
            if avoid_flag:
                avoid_slowdowns += 1

            if is_heavy:
                heat_crane_wait[h_idx] += wait_total
                heat_conflict_wait[h_idx] += cfw

            arr_dst = now + blk_penalty + t_empty_min + t_load_min
            crane_free[chosen] = arr_dst
            crane_pos[chosen] = dst
            # 维护 EF 单轨不越车坐标序 4#450 <= 3#450 <= 5#450
            if chosen == 0:
                crane_pos[1] = max(crane_pos[1], crane_pos[0] + 0.5)
                crane_pos[2] = max(crane_pos[2], crane_pos[1] + 0.5)
            elif chosen == 1:
                crane_pos[0] = min(crane_pos[0], crane_pos[1] - 0.5)
                crane_pos[2] = max(crane_pos[2], crane_pos[1] + 0.5)
            else:
                crane_pos[1] = min(crane_pos[1], crane_pos[2] - 0.5)
                crane_pos[0] = min(crane_pos[0], crane_pos[1] - 0.5)
            for k in range(3):
                crane_pos[k] = float(np.clip(crane_pos[k], 0.0, 11.0))

            push_event(arr_dst, "CRANE_DONE", (chosen, h_idx, step_idx, dst_name, is_heavy))

    # 主事件循环
    while event_heap:
        now, _, etype, payload = heapq.heappop(event_heap)
        if etype == "REQ_CRANE":
            h_idx, step_idx, src_name, dst_name, is_heavy = payload
            seq_counter += 1
            prio = 0 if is_heavy else 1
            pending_crane_tasks.append([now, prio, seq_counter, h_idx, step_idx, src_name, dst_name, is_heavy])
            try_dispatch(now)
        elif etype == "CRANE_DONE":
            chosen, h_idx, step_idx, loc_name, is_heavy = payload
            if not is_heavy:
                # 空包到达倒渣位
                try_dispatch(now)
                continue
            steps = heat_steps[h_idx]
            if step_idx < len(steps):
                # 到达精炼设备
                m_name, proc_dur = steps[step_idx]
                m_start = max(now, machine_free[m_name])
                heat_mach_wait[h_idx] += max(0.0, m_start - now)
                m_end = m_start + proc_dur
                machine_free[m_name] = m_end
                if step_idx + 1 < len(steps):
                    next_loc = steps[step_idx + 1][0]
                    push_event(m_end, "REQ_CRANE", (h_idx, step_idx + 1, m_name, next_loc, True))
                else:
                    push_event(m_end, "REQ_CRANE", (h_idx, step_idx + 1, m_name, heats[h_idx]["cc"], True))
            else:
                # 重包到达连铸接受位
                h = heats[h_idx]
                cc_name = h["cc"]
                prev_end = cc_last_end[cc_name]
                prev_seq = cc_last_seq[cc_name]
                if prev_end is None:
                    cast_start = now
                    cc_w = 0.0
                else:
                    if prev_seq == h["cast_seq"]:
                        cast_transitions += 1
                        if now > prev_end + CAST_BREAK_TOL_MIN:
                            cast_breaks += 1
                    cast_start = max(now, prev_end)
                    cc_w = max(0.0, prev_end - now)

                cast_dur = max(25.0, h["cc_dur_nom"] + float(cast_devs[h_idx]))
                cast_end = cast_start + cast_dur
                cc_last_end[cc_name] = cast_end
                cc_last_seq[cc_name] = h["cast_seq"]

                cc_waits.append(cc_w)
                tap_to_cast_list.append(cast_start - heat_tap_time[h_idx])
                if (cast_start - heat_tap_time[h_idx]) > THERMAL_LIMIT_MIN:
                    temp_violations += 1

                # 停浇后空包回程请求
                push_event(cast_end + 2.0, "REQ_CRANE", (h_idx, 99, cc_name, "SLAG", False))

            try_dispatch(now)

    total_waits = np.array(cc_waits) + heat_mach_wait + heat_crane_wait
    mean_cc_wait = float(np.mean(cc_waits)) if cc_waits else 0.0
    mean_crane_wait = float(np.mean(heat_crane_wait)) if n_h > 0 else 0.0
    mean_conflict_wait = float(np.mean(heat_conflict_wait)) if n_h > 0 else 0.0
    mean_total_wait = float(np.mean(total_waits)) if len(total_waits) > 0 else 0.0
    break_rate = float(cast_breaks / max(cast_transitions, 1))
    temp_viol_rate = float(temp_violations / max(n_h, 1))

    return {
        "n_heats": n_h,
        "mean_cc_wait_min": mean_cc_wait,
        "mean_crane_wait_min": mean_crane_wait,
        "mean_conflict_wait_min": mean_conflict_wait,
        "total_conflict_wait_min": float(np.sum(heat_conflict_wait)),
        "mean_total_wait_min": mean_total_wait,
        "p95_total_wait_min": float(np.quantile(total_waits, 0.95)) if len(total_waits) > 0 else 0.0,
        "cast_breaks": int(cast_breaks),
        "cast_transitions": int(cast_transitions),
        "cast_break_rate": break_rate,
        "has_cast_break": int(cast_breaks > 0),
        "temp_violations": int(temp_violations),
        "temp_violation_rate": temp_viol_rate,
        "mean_tap_to_cast_min": float(np.mean(tap_to_cast_list)) if tap_to_cast_list else 0.0,
        "conflict_events": int(conflict_events),
        "avoid_slowdowns": int(avoid_slowdowns),
    }


# ==================== 实验 2.2：Π 扫描与龙卷风敏感性 ====================
def run_exp_2_2(
    windows: List[List[dict]],
    copula_d1: GaussianCopulaGenerator,
) -> Tuple[dict, dict]:
    """
    实验 2.2：分段梯形/三角形速度剖面、无量纲群 Π = d*a / v_max^2 扫描、
    多参数网格扫描与龙卷风敏感性分析。
    """
    # 1. 理论无量纲群 Π 曲线（覆盖三角形 Π < 1 与梯形 Π >= 1）
    pi_grid = np.array([0.15, 0.25, 0.4, 0.6, 0.8, 0.99, 1.0, 1.25, 1.6, 2.2, 3.2, 4.8, 7.0, 10.0])
    d_ref = 36.0  # 参考 2 工位跨距 = 36 m
    v_ref = NOMINAL_V_MAX
    pi_curve = []
    for pi_val in pi_grid:
        a_eff = pi_val * (v_ref ** 2) / d_ref
        t_kin_no_hook, _, prof = kinematic_travel_time_min(
            d_ref, v_max=v_ref, acc=a_eff, eta=NOMINAL_ETA, avoid_active=False, hook_min=0.0
        )
        t_kin_avoid, _, _ = kinematic_travel_time_min(
            d_ref, v_max=v_ref, acc=a_eff, eta=NOMINAL_ETA, avoid_active=True, hook_min=0.0
        )
        t_unif = (d_ref / v_ref) / 60.0
        # 在典型窗口上运行系统仿真观察对应全厂平均等待
        sim_waits = []
        for w in windows[:3]:
            res = simulate_window(w, v_max=v_ref, acc=a_eff, eta=NOMINAL_ETA, buffer_b=9.0, policy="lookahead")
            sim_waits.append(res["mean_total_wait_min"])
        pi_curve.append({
            "pi": float(pi_val),
            "regime": "triangular" if pi_val < 1.0 else "trapezoidal",
            "a_equiv_m_s2": float(a_eff),
            "t_kin_pure_min": float(t_kin_no_hook),
            "t_kin_avoid_min": float(t_kin_avoid),
            "t_uniform_pure_min": float(t_unif),
            "kinematic_to_uniform_ratio": float(t_kin_no_hook / max(t_unif, 1e-9)),
            "system_mean_wait_min": float(np.mean(sim_waits)),
        })

    # 2. v_max × a × eta 网格扫描
    v_grid = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
    a_grid = [0.2, 0.35, 0.5, 0.7, 0.9]
    eta_grid = [0.5, 0.6, 0.7, 0.8, 0.9]

    v_scan = []
    for v in v_grid:
        res_list = [simulate_window(w, v_max=v, acc=NOMINAL_ACC, eta=NOMINAL_ETA, buffer_b=9.0, policy="lookahead") for w in windows]
        v_scan.append({
            "v_max_m_s": float(v),
            "mean_total_wait_min": float(np.mean([r["mean_total_wait_min"] for r in res_list])),
            "mean_crane_wait_min": float(np.mean([r["mean_crane_wait_min"] for r in res_list])),
        })

    a_scan = []
    for a in a_grid:
        res_list = [simulate_window(w, v_max=NOMINAL_V_MAX, acc=a, eta=NOMINAL_ETA, buffer_b=9.0, policy="lookahead") for w in windows]
        a_scan.append({
            "acc_m_s2": float(a),
            "mean_total_wait_min": float(np.mean([r["mean_total_wait_min"] for r in res_list])),
            "mean_crane_wait_min": float(np.mean([r["mean_crane_wait_min"] for r in res_list])),
        })

    eta_scan = []
    for eta in eta_grid:
        res_list = [simulate_window(w, v_max=NOMINAL_V_MAX, acc=NOMINAL_ACC, eta=eta, buffer_b=9.0, policy="dead_wait") for w in windows]
        eta_scan.append({
            "eta": float(eta),
            "mean_total_wait_min": float(np.mean([r["mean_total_wait_min"] for r in res_list])),
            "mean_conflict_wait_min": float(np.mean([r["mean_conflict_wait_min"] for r in res_list])),
        })

    # 3. 龙卷风敏感性分析（含随机波动放大系数）
    def eval_stoch_mean_wait(v_max: float, acc: float, eta: float, buf: float, sigma_scale: float) -> Tuple[float, float]:
        rng = np.random.default_rng(SEED + 202)
        waits = []
        for mc in range(40):
            w = windows[mc % len(windows)]
            draw = copula_d1.sample(len(w))
            stoch = {
                "tap_delay": draw[:, 0] * 0.35 * sigma_scale,
                "catchup_dev": draw[:, 1] * 0.25 * sigma_scale,
                "cast_dev": draw[:, 2] * 0.50 * sigma_scale,
            }
            r = simulate_window(w, v_max=v_max, acc=acc, eta=eta, buffer_b=buf, policy="lookahead", stochastic_sample=stoch)
            waits.append(r["mean_total_wait_min"])
        return float(np.mean(waits)), compute_cvar(np.array(waits), 0.95)

    base_mean, base_cvar = eval_stoch_mean_wait(NOMINAL_V_MAX, NOMINAL_ACC, NOMINAL_ETA, 9.0, 1.0)
    factors = [
        ("Max Crane Speed v_max (m/s)", "0.8 - 1.8", (0.8, NOMINAL_ACC, NOMINAL_ETA, 9.0, 1.0), (1.8, NOMINAL_ACC, NOMINAL_ETA, 9.0, 1.0)),
        ("Crane Acceleration a (m/s^2)", "0.2 - 0.9", (NOMINAL_V_MAX, 0.2, NOMINAL_ETA, 9.0, 1.0), (NOMINAL_V_MAX, 0.9, NOMINAL_ETA, 9.0, 1.0)),
        ("Avoidance Factor eta", "0.5 - 0.9", (NOMINAL_V_MAX, NOMINAL_ACC, 0.5, 9.0, 1.0), (NOMINAL_V_MAX, NOMINAL_ACC, 0.9, 9.0, 1.0)),
        ("CC Unilateral Buffer b (min)", "3 - 18", (NOMINAL_V_MAX, NOMINAL_ACC, NOMINAL_ETA, 3.0, 1.0), (NOMINAL_V_MAX, NOMINAL_ACC, NOMINAL_ETA, 18.0, 1.0)),
        ("Upstream Delay Volatility", "0.5x - 1.5x", (NOMINAL_V_MAX, NOMINAL_ACC, NOMINAL_ETA, 9.0, 0.5), (NOMINAL_V_MAX, NOMINAL_ACC, NOMINAL_ETA, 9.0, 1.5)),
    ]
    tornado = []
    for label, rng_txt, low_args, high_args in factors:
        m_lo, c_lo = eval_stoch_mean_wait(*low_args)
        m_hi, c_hi = eval_stoch_mean_wait(*high_args)
        tornado.append({
            "factor": label,
            "range": rng_txt,
            "baseline_mean_wait_min": base_mean,
            "low_param_mean_wait_min": m_lo,
            "high_param_mean_wait_min": m_hi,
            "mean_wait_swing_min": abs(m_hi - m_lo),
            "baseline_cvar95_min": base_cvar,
            "low_param_cvar95_min": c_lo,
            "high_param_cvar95_min": c_hi,
            "cvar95_swing_min": abs(c_hi - c_lo),
        })
    tornado.sort(key=lambda x: x["mean_wait_swing_min"], reverse=True)

    return {
        "nominal_params": {
            "station_pitch_m": STATION_PITCH_M,
            "v_max_m_s": NOMINAL_V_MAX,
            "acc_m_s2": NOMINAL_ACC,
            "eta": NOMINAL_ETA,
            "baseline_mean_wait_min": base_mean,
            "baseline_cvar95_min": base_cvar,
        },
        "pi_regime_boundary": 1.0,
        "pi_curve_summary": {
            "min_pi": float(pi_grid[0]),
            "max_pi": float(pi_grid[-1]),
            "kinematic_to_uniform_ratio_at_min_pi": pi_curve[0]["kinematic_to_uniform_ratio"],
            "kinematic_to_uniform_ratio_at_pi_1": next(x["kinematic_to_uniform_ratio"] for x in pi_curve if x["pi"] == 1.0),
        },
        "tornado_ranking": tornado,
    }, {
        "pi_scan_curve": pi_curve,
        "v_max_scan": v_scan,
        "acc_scan": a_scan,
        "eta_scan": eta_scan,
        "tornado_sensitivity": tornado,
    }


# ==================== 实验 2.3：单边缓冲 b 的 CVaR 鲁棒寻优 ====================
def run_exp_2_3(
    windows: List[List[dict]],
    copula_d1: GaussianCopulaGenerator,
    ind_train_d1: np.ndarray,
    n_mc: int = 200,
) -> Tuple[dict, dict]:
    """
    实验 2.3：扫描 b in {0, 3, 6, 9, 12, 15, 18, 22} min，
    每个 b 跑 200 次 Copula 联合蒙特卡洛仿真，寻优 U 型鲁棒权衡曲线与 b*。
    同时在 b* 处对比独立采样与 Copula 的 CVaR 风险评估差异。
    """
    b_values = [0, 3, 6, 9, 12, 15, 18, 22]
    # 预先生成 200 组固定随机种子下的 Copula 联合场景，确保所有 b 值在完全同源样本下公平对比 (CRN)
    max_n = max(len(w) for w in windows)
    rng_w = np.random.default_rng(SEED + 303)
    copula_scenarios = []
    for mc in range(n_mc):
        w_idx = mc % len(windows)
        draw = copula_d1.sample(len(windows[w_idx]))
        # 将计划vs实际偏差中的核心随机到达波动映射为过程前馈可吸收扰动（中心化去系统偏差）
        tap_d = (draw[:, 0] - np.median(draw[:, 0])) * 0.42
        cat_d = (draw[:, 1] - np.median(draw[:, 1])) * 0.30
        cas_d = (draw[:, 2] - np.median(draw[:, 2])) * 0.50
        copula_scenarios.append((w_idx, {"tap_delay": tap_d, "catchup_dev": cat_d, "cast_dev": cas_d}))

    curve = []
    for b in b_values:
        mean_waits = []
        cc_waits = []
        break_rates = []
        has_break_flags = []
        temp_rates = []
        effective_risks = []

        for w_idx, stoch in copula_scenarios:
            r = simulate_window(
                windows[w_idx],
                v_max=NOMINAL_V_MAX,
                acc=NOMINAL_ACC,
                eta=NOMINAL_ETA,
                buffer_b=float(b),
                policy="lookahead",
                stochastic_sample=stoch,
            )
            mean_waits.append(r["mean_total_wait_min"])
            cc_waits.append(r["mean_cc_wait_min"])
            break_rates.append(r["cast_break_rate"])
            has_break_flags.append(r["has_cast_break"])
            temp_rates.append(r["temp_violation_rate"])
            # 综合鲁棒风险代价（分）：实际总等待 + 断浇惩罚(60 min/次) + 温降超限惩罚(25 min/次)
            eff_risk = r["mean_total_wait_min"] + 60.0 * r["cast_break_rate"] + 25.0 * r["temp_violation_rate"]
            effective_risks.append(eff_risk)

        arr_wait = np.array(mean_waits)
        arr_eff = np.array(effective_risks)
        m_wait = float(np.mean(arr_wait))
        cvar_wait = compute_cvar(arr_wait, 0.95)
        cvar_eff = compute_cvar(arr_eff, 0.95)
        mean_eff = float(np.mean(arr_eff))
        # 综合鲁棒准则 J(b) = 0.5 * E[EffRisk] + 0.5 * CVaR_0.95(EffRisk)
        robust_obj = 0.5 * mean_eff + 0.5 * cvar_eff

        curve.append({
            "buffer_b_min": int(b),
            "mean_total_wait_min": m_wait,
            "mean_cc_wait_min": float(np.mean(cc_waits)),
            "cvar95_wait_min": cvar_wait,
            "cast_break_prob_per_transition": float(np.mean(break_rates)),
            "window_cast_break_prob": float(np.mean(has_break_flags)),
            "temp_violation_prob": float(np.mean(temp_rates)),
            "mean_effective_risk_min": mean_eff,
            "cvar95_effective_risk_min": cvar_eff,
            "robust_objective_min": float(robust_obj),
        })

    best_row = min(curve, key=lambda x: x["robust_objective_min"])
    b_star = best_row["buffer_b_min"]

    # 在 b* 下对比“独立采样”200 次 MC 仿真评估的 CVaR 偏差
    ind_effs = []
    for mc in range(n_mc):
        w_idx = mc % len(windows)
        n_h = len(windows[w_idx])
        ind_draw = np.column_stack([
            rng_w.choice(ind_train_d1[:, j], size=n_h, replace=True) for j in range(3)
        ])
        stoch_ind = {
            "tap_delay": (ind_draw[:, 0] - np.median(ind_train_d1[:, 0])) * 0.42,
            "catchup_dev": (ind_draw[:, 1] - np.median(ind_train_d1[:, 1])) * 0.30,
            "cast_dev": (ind_draw[:, 2] - np.median(ind_train_d1[:, 2])) * 0.50,
        }
        r_ind = simulate_window(
            windows[w_idx], v_max=NOMINAL_V_MAX, acc=NOMINAL_ACC, eta=NOMINAL_ETA,
            buffer_b=float(b_star), policy="lookahead", stochastic_sample=stoch_ind
        )
        ind_effs.append(r_ind["mean_total_wait_min"] + 60.0 * r_ind["cast_break_rate"] + 25.0 * r_ind["temp_violation_rate"])

    ind_cvar_at_bstar = compute_cvar(np.array(ind_effs), 0.95)
    cop_cvar_at_bstar = best_row["cvar95_effective_risk_min"]

    return {
        "n_mc_per_b": int(n_mc),
        "b_grid_min": b_values,
        "optimal_b_star_min": int(b_star),
        "at_b_zero": curve[0],
        "at_b_star": best_row,
        "at_b_max": curve[-1],
        "independent_vs_copula_at_b_star": {
            "copula_cvar95_effective_risk_min": float(cop_cvar_at_bstar),
            "independent_cvar95_effective_risk_min": float(ind_cvar_at_bstar),
            "overestimation_pct": float((ind_cvar_at_bstar - cop_cvar_at_bstar) / max(cop_cvar_at_bstar, 1e-6) * 100.0),
        },
    }, {
        "buffer_u_curve": curve,
    }


# ==================== 实验 2.4：天车避让优先区动态策略对比 ====================
def run_exp_2_4(
    windows: List[List[dict]],
    copula_d1: GaussianCopulaGenerator,
    b_star: int,
    n_mc: int = 100,
) -> Tuple[dict, dict]:
    """
    实验 2.4：对比“死等让车 (dead_wait)” vs “预测前瞻让车 (lookahead)”
    在全部典型窗口及 100 次随机场景下的冲突等待、天车队列等待与断浇表现。
    """
    rows_dead, rows_look = [], []
    for mc in range(n_mc):
        w_idx = mc % len(windows)
        draw = copula_d1.sample(len(windows[w_idx]))
        stoch = {
            "tap_delay": (draw[:, 0] - np.median(draw[:, 0])) * 0.42,
            "catchup_dev": (draw[:, 1] - np.median(draw[:, 1])) * 0.30,
            "cast_dev": (draw[:, 2] - np.median(draw[:, 2])) * 0.50,
        }
        r_d = simulate_window(
            windows[w_idx], v_max=NOMINAL_V_MAX, acc=NOMINAL_ACC, eta=NOMINAL_ETA,
            buffer_b=float(b_star), policy="dead_wait", stochastic_sample=stoch
        )
        r_l = simulate_window(
            windows[w_idx], v_max=NOMINAL_V_MAX, acc=NOMINAL_ACC, eta=NOMINAL_ETA,
            buffer_b=float(b_star), policy="lookahead", stochastic_sample=stoch
        )
        rows_dead.append(r_d)
        rows_look.append(r_l)

    def summarize(rows: List[dict]) -> dict:
        return {
            "mean_conflict_wait_per_heat_min": float(np.mean([r["mean_conflict_wait_min"] for r in rows])),
            "mean_total_conflict_wait_per_window_min": float(np.mean([r["total_conflict_wait_min"] for r in rows])),
            "mean_crane_wait_per_heat_min": float(np.mean([r["mean_crane_wait_min"] for r in rows])),
            "mean_total_wait_per_heat_min": float(np.mean([r["mean_total_wait_min"] for r in rows])),
            "cvar95_total_wait_min": compute_cvar(np.array([r["mean_total_wait_min"] for r in rows]), 0.95),
            "mean_conflict_events_per_window": float(np.mean([r["conflict_events"] for r in rows])),
            "cast_break_prob": float(np.mean([r["cast_break_rate"] for r in rows])),
        }

    s_dead = summarize(rows_dead)
    s_look = summarize(rows_look)

    conflict_red_pct = (
        (s_dead["mean_conflict_wait_per_heat_min"] - s_look["mean_conflict_wait_per_heat_min"])
        / max(s_dead["mean_conflict_wait_per_heat_min"], 1e-6)
        * 100.0
    )
    crane_wait_red_pct = (
        (s_dead["mean_crane_wait_per_heat_min"] - s_look["mean_crane_wait_per_heat_min"])
        / max(s_dead["mean_crane_wait_per_heat_min"], 1e-6)
        * 100.0
    )
    total_wait_red_pct = (
        (s_dead["mean_total_wait_per_heat_min"] - s_look["mean_total_wait_per_heat_min"])
        / max(s_dead["mean_total_wait_per_heat_min"], 1e-6)
        * 100.0
    )

    summary = {
        "n_mc": int(n_mc),
        "buffer_b_min": int(b_star),
        "dead_wait": s_dead,
        "lookahead_priority_zone": s_look,
        "conflict_wait_reduction_pct": float(conflict_red_pct),
        "crane_wait_reduction_pct": float(crane_wait_red_pct),
        "total_wait_reduction_pct": float(total_wait_red_pct),
    }
    return summary, {"crane_policy_comparison": summary}


# ==================== 主流程 ====================
def main():
    t0 = time.perf_counter()
    print("=== Q2 运动学建模与随机鲁棒调度实验启动 ===")
    df, q0_metrics, df_dev = load_q2_data()
    work_df, datasets = prepare_joint_datasets(df, df_dev)
    for k, (arr, cols) in datasets.items():
        print(f"  [{k}] shape={arr.shape}, cols={cols}")

    windows = extract_representative_windows(work_df, n_windows=5)
    print(f"  提取 {len(windows)} 个典型 8h 高负荷仿真窗口，炉次数={[len(w) for w in windows]}")

    # 拟合 D1 Copula 供 2.2/2.3/2.4 下游蒙特卡洛使用
    d1_arr, _ = datasets["D1_delay_triad"]
    n_tr_d1 = int(0.70 * len(d1_arr))
    copula_d1 = GaussianCopulaGenerator(seed=SEED).fit(d1_arr[:n_tr_d1])

    # 实验 2.1
    print("[Exp 2.1] 运行场景生成器对比...")
    m_21, c_21 = run_exp_2_1(datasets)

    # 实验 2.2
    print("[Exp 2.2] 运行梯形运动学 Π 扫描与龙卷风敏感性...")
    m_22, c_22 = run_exp_2_2(windows, copula_d1)

    # 实验 2.3
    print("[Exp 2.3] 运行连铸单边缓冲 b (200 MC) CVaR 鲁棒寻优...")
    m_23, c_23 = run_exp_2_3(windows, copula_d1, d1_arr[:n_tr_d1], n_mc=200)
    b_star = m_23["optimal_b_star_min"]

    # 实验 2.4
    print(f"[Exp 2.4] 运行天车避让优先区动态策略对比 (b*={b_star} min)...")
    m_24, c_24 = run_exp_2_4(windows, copula_d1, b_star=b_star, n_mc=100)

    elapsed = time.perf_counter() - t0
    metrics = {
        "meta": {
            "seed": SEED,
            "time_unit": "minute",
            "n_heats_loaded": int(len(df)),
            "n_windows": int(len(windows)),
            "elapsed_sec": round(elapsed, 2),
        },
        "exp_2_1_scenario_generators": m_21,
        "exp_2_2_kinematics_pi_tornado": m_22,
        "exp_2_3_robust_buffer_cvar": m_23,
        "exp_2_4_crane_avoidance_policy": m_24,
    }
    cache = {
        **c_21,
        **c_22,
        **c_23,
        **c_24,
    }

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(metrics), f, ensure_ascii=False, indent=2)
    with open(OUT_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(cache), f, ensure_ascii=False, indent=2)

    print(f"=== Q2 实验完成 ({elapsed:.2f}s)! 输出已保存至 {OUT_METRICS_PATH} & {OUT_CACHE_PATH} ===")


if __name__ == "__main__":
    main()
