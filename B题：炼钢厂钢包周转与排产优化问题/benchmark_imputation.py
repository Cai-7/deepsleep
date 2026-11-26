# -*- coding: utf-8 -*-
"""
B题：炼钢厂钢包周转与排产优化问题
6种缺失值填充方法对比实验与最优数据产出脚本

严格时间切分（前70%历史窗口拟合统计量/模型，后30%做30%随机掩码评估，严禁未来泄露）。
"""

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_CAUSAL_PATH = os.path.join(BASE_DIR, "cleaned_data", "clean_工序主表_完整因果链.csv")
CLEAN_FULL_PATH = os.path.join(BASE_DIR, "cleaned_data", "clean_工序主表_全量.csv")
OUT_BENCH_PATH = os.path.join(BASE_DIR, "cleaned_data", "填充方法对比结果.csv")
OUT_BEST_PATH = os.path.join(BASE_DIR, "cleaned_data", "clean_工序主表_最优填充.csv")

TARGET_COLS = [
    "转炉出钢耗时_分",
    "LF纯停留耗时_分",
    "RH纯停留耗时_分",
    "连铸浇铸耗时_分",
    "连铸座包等待_分",
    "钢包车上空包重量",
    "钢包车上重包重量",
    "翻渣作业后空包重量",
]

MASK_RATE = 0.30
TRAIN_RATIO = 0.70
SEEDS = [42, 43, 44, 45, 46]


def build_sort_timestamp(df: pd.DataFrame) -> pd.Series:
    """按工序先后构造无缺失的排序时间戳，确保严格按时间升序排列。"""
    time_candidates = [
        "出钢开始时间",
        "空罐放到转炉钢包车时间",
        "出钢结束时间",
        "开浇时间",
        "重罐吊起时间",
    ]
    ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for col in time_candidates:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            ts = ts.fillna(parsed)
    return ts


def compute_lag1_autocorr(series: pd.Series) -> float:
    """计算滞后1阶自相关系数 rho_v(1)，仅使用历史训练窗口。"""
    s = series.dropna()
    if len(s) < 10 or s.std() < 1e-12:
        return 0.0
    rho = series.autocorr(lag=1)
    if pd.isna(rho):
        rho = s.autocorr(lag=1)
    return float(rho) if not pd.isna(rho) else 0.0


def method_modal_causal_ffill(
    train_df: pd.DataFrame, masked_full_df: pd.DataFrame, cols: list[str]
) -> pd.DataFrame:
    """1. 分模态因果前向填充：rho_v(1) > 0.5 时因果前向填充，否则 Z-score 置零（历史均值）。"""
    out = masked_full_df[cols].copy()
    for c in cols:
        tr_s = train_df[c]
        mean_v = float(tr_s.mean())
        rho = compute_lag1_autocorr(tr_s)
        if rho > 0.5:
            out[c] = out[c].ffill().fillna(mean_v)
        else:
            out[c] = out[c].fillna(mean_v)
    return out


def method_ffill_all(
    train_df: pd.DataFrame, masked_full_df: pd.DataFrame, cols: list[str]
) -> pd.DataFrame:
    """2. 全通道前向填充（carry-forward all）。"""
    out = masked_full_df[cols].copy()
    for c in cols:
        mean_v = float(train_df[c].mean())
        out[c] = out[c].ffill().fillna(mean_v)
    return out


def method_zero_zscore(
    train_df: pd.DataFrame, masked_full_df: pd.DataFrame, cols: list[str]
) -> pd.DataFrame:
    """3. 全零填充（Z-score 标准化后缺测置 0，等价于历史均值）。"""
    out = masked_full_df[cols].copy()
    for c in cols:
        mean_v = float(train_df[c].mean())
        std_v = float(train_df[c].std())
        std_v = std_v if std_v > 1e-12 else 1.0
        z = (out[c] - mean_v) / std_v
        z = z.fillna(0.0)
        out[c] = z * std_v + mean_v
    return out


def method_linear_interp(
    train_df: pd.DataFrame, masked_full_df: pd.DataFrame, cols: list[str]
) -> pd.DataFrame:
    """4. 线性插值（使用了未来时刻，非严格因果）。"""
    out = masked_full_df[cols].copy()
    for c in cols:
        mean_v = float(train_df[c].mean())
        out[c] = out[c].interpolate(method="linear", limit_direction="both").fillna(mean_v)
    return out


def method_causal_rolling_median(
    train_df: pd.DataFrame, masked_full_df: pd.DataFrame, cols: list[str], window: int = 30
) -> pd.DataFrame:
    """5. 因果滚动中位数填充：shift(1).rolling(30).median()，冷启动回退至训练集中位数。"""
    out = masked_full_df[cols].copy()
    for c in cols:
        tr_med = float(train_df[c].median())
        roll_med = out[c].shift(1).rolling(window=window, min_periods=1).median()
        out[c] = out[c].fillna(roll_med).fillna(tr_med)
    return out


def fit_masked_ae(train_df: pd.DataFrame, cols: list[str], seed: int = 42):
    """6. 基于 sklearn MLPRegressor 训练 30% 掩码去噪自编码器（仅使用前70%历史窗口）。"""
    rng = np.random.default_rng(seed)
    means = train_df[cols].mean().to_numpy(dtype=float)
    stds = train_df[cols].std().to_numpy(dtype=float)
    stds = np.where(stds > 1e-12, stds, 1.0)

    X_raw = train_df[cols].to_numpy(dtype=float)
    obs_mask = ~np.isnan(X_raw)
    X_z = np.where(obs_mask, (X_raw - means) / stds, 0.0)

    # 构造多份 30% 随机掩码增强样本，输入拼接观测掩码指示向量
    n_aug = 12
    X_in_list, X_target_list = [], []
    for _ in range(n_aug):
        keep = rng.random(X_z.shape) >= MASK_RATE
        cur_mask = obs_mask & keep
        x_corrupt = np.where(cur_mask, X_z, 0.0)
        X_in_list.append(np.hstack([x_corrupt, cur_mask.astype(float)]))
        X_target_list.append(X_z)

    X_train_aug = np.vstack(X_in_list)
    Y_train_aug = np.vstack(X_target_list)

    model = MLPRegressor(
        hidden_layer_sizes=(32, 16, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=400,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=seed,
    )
    model.fit(X_train_aug, Y_train_aug)
    return model, means, stds


def apply_masked_ae(
    model: MLPRegressor,
    means: np.ndarray,
    stds: np.ndarray,
    masked_full_df: pd.DataFrame,
    cols: list[str],
) -> pd.DataFrame:
    """使用训练好的 MaskedAE 对缺失位置进行重构填充（逐行独立，无未来泄露）。"""
    X_raw = masked_full_df[cols].to_numpy(dtype=float)
    obs_mask = ~np.isnan(X_raw)
    X_z = np.where(obs_mask, (X_raw - means) / stds, 0.0)
    X_in = np.hstack([X_z, obs_mask.astype(float)])
    pred_z = model.predict(X_in)
    pred_orig = np.maximum(pred_z * stds + means, 0.0)
    filled = np.where(obs_mask, X_raw, pred_orig)
    return pd.DataFrame(filled, index=masked_full_df.index, columns=cols)


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-6
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def run_benchmark():
    df = pd.read_csv(CLEAN_CAUSAL_PATH)
    df["_sort_ts"] = build_sort_timestamp(df)
    df = df.sort_values("_sort_ts").reset_index(drop=True)

    n_total = len(df)
    n_train = int(n_total * TRAIN_RATIO)
    train_df = df.iloc[:n_train].copy()
    test_df = df.iloc[n_train:].copy()

    print(f"完整因果链数据集: 总样本={n_total}, 训练窗口(70%)={n_train}, 评估窗口(30%)={len(test_df)}")
    print("\n[通道自相关系数 rho_v(1) 检查 (仅基于前70%历史窗口)]")
    for c in TARGET_COLS:
        rho = compute_lag1_autocorr(train_df[c])
        rule = "因果前向填充" if rho > 0.5 else "Z-score置零(历史均值)"
        print(f"  - {c}: rho_v(1) = {rho:.4f} -> {rule}")

    # 预先在 70% 历史窗口训练 MaskedAE
    ae_model, ae_means, ae_stds = fit_masked_ae(train_df, TARGET_COLS, seed=42)

    methods_meta = [
        ("分模态因果前向填充", True, lambda tr, mdf: method_modal_causal_ffill(tr, mdf, TARGET_COLS)),
        ("全通道前向填充", True, lambda tr, mdf: method_ffill_all(tr, mdf, TARGET_COLS)),
        ("全零填充(Z-score)", True, lambda tr, mdf: method_zero_zscore(tr, mdf, TARGET_COLS)),
        ("线性插值(非严格因果_含未来泄露)", False, lambda tr, mdf: method_linear_interp(tr, mdf, TARGET_COLS)),
        ("因果滚动中位数填充(W=30)", True, lambda tr, mdf: method_causal_rolling_median(tr, mdf, TARGET_COLS, 30)),
        ("30%掩码自编码器(MaskedAE)", True, lambda tr, mdf: apply_masked_ae(ae_model, ae_means, ae_stds, mdf, TARGET_COLS)),
    ]

    # 在后30%窗口上执行 5 次 30% 随机掩码评估并汇总
    records = []
    for method_name, is_causal, fn in methods_meta:
        per_col_true = {c: [] for c in TARGET_COLS}
        per_col_pred = {c: [] for c in TARGET_COLS}

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            masked_test = test_df[TARGET_COLS].copy()
            eval_masks = {}
            for c in TARGET_COLS:
                valid_idx = masked_test.index[masked_test[c].notna()].to_numpy()
                n_mask = max(1, int(round(len(valid_idx) * MASK_RATE)))
                chosen = rng.choice(valid_idx, size=n_mask, replace=False)
                eval_masks[c] = chosen
                masked_test.loc[chosen, c] = np.nan

            # 拼接：前70%保持原样（不可泄露），后30%使用掩码后的测试数据
            masked_full = pd.concat([train_df[TARGET_COLS], masked_test], axis=0)
            imputed_full = fn(train_df, masked_full)

            for c in TARGET_COLS:
                chosen = eval_masks[c]
                y_true = test_df.loc[chosen, c].to_numpy(dtype=float)
                y_pred = imputed_full.loc[chosen, c].to_numpy(dtype=float)
                per_col_true[c].append(y_true)
                per_col_pred[c].append(y_pred)

        # 按变量统计指标，并计算跨变量宏平均与标准化综合误差
        norm_rmses = []
        for c in TARGET_COLS:
            yt = np.concatenate(per_col_true[c])
            yp = np.concatenate(per_col_pred[c])
            mae = float(mean_absolute_error(yt, yp))
            rmse = float(np.sqrt(mean_squared_error(yt, yp)))
            r2 = float(r2_score(yt, yp))
            mape = safe_mape(yt, yp)
            tr_std = float(train_df[c].std())
            nrmse = rmse / tr_std if tr_std > 1e-12 else rmse
            norm_rmses.append(nrmse)
            records.append(
                {
                    "方法": method_name,
                    "满足严格前向因果": "是" if is_causal else "否（使用未来时刻）",
                    "变量": c,
                    "评估样本数(5折池化)": len(yt),
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "NRMSE(RMSE/TrainStd)": round(nrmse, 4),
                    "R2": round(r2, 4),
                    "MAPE(%)": round(mape, 2) if not np.isnan(mape) else np.nan,
                }
            )

        # 增加汇总行（宏平均）
        sub = [r for r in records if r["方法"] == method_name]
        records.append(
            {
                "方法": method_name,
                "满足严格前向因果": "是" if is_causal else "否（使用未来时刻）",
                "变量": "【宏平均/综合】",
                "评估样本数(5折池化)": sum(r["评估样本数(5折池化)"] for r in sub),
                "MAE": round(float(np.mean([r["MAE"] for r in sub])), 4),
                "RMSE": round(float(np.mean([r["RMSE"] for r in sub])), 4),
                "NRMSE(RMSE/TrainStd)": round(float(np.mean(norm_rmses)), 4),
                "R2": round(float(np.mean([r["R2"] for r in sub])), 4),
                "MAPE(%)": round(float(np.nanmean([r["MAPE(%)"] for r in sub])), 2),
            }
        )

    res_df = pd.DataFrame(records)
    res_df.to_csv(OUT_BENCH_PATH, index=False, encoding="utf-8-sig")

    summary_df = res_df[res_df["变量"] == "【宏平均/综合】"].sort_values("NRMSE(RMSE/TrainStd)")
    print("\n=== 6种填充方法综合对比（按标准化误差 NRMSE 升序） ===")
    print(summary_df.to_string(index=False))

    # 选出满足严格前向因果且 NRMSE 最低的最优方法
    causal_summary = summary_df[summary_df["满足严格前向因果"] == "是"]
    best_method_name = causal_summary.iloc[0]["方法"]
    print(f"\n最优严格因果填充方法: {best_method_name}")

    # 将最优方法应用到全量数据 (1355条)
    apply_best_to_full(best_method_name)
    return res_df, best_method_name


def apply_best_to_full(best_method_name: str):
    """将选出的最优严格因果方法应用到全量数据 (1355条)，保持原行顺序导出（内部按时间升序因果填充后再还原索引）。"""
    df_full = pd.read_csv(CLEAN_FULL_PATH)
    df_full["_orig_idx"] = np.arange(len(df_full))
    df_full["_sort_ts"] = build_sort_timestamp(df_full)
    df_sorted = df_full.sort_values(["_sort_ts", "_orig_idx"]).reset_index(drop=True)

    # 统计量严格基于全量排序后的前70%历史窗口拟合，避免未来泄露
    n_train = int(len(df_sorted) * TRAIN_RATIO)
    train_full = df_sorted.iloc[:n_train].copy()

    if best_method_name == "30%掩码自编码器(MaskedAE)":
        ae_model, ae_means, ae_stds = fit_masked_ae(train_full, TARGET_COLS, seed=42)
        imputed = apply_masked_ae(ae_model, ae_means, ae_stds, df_sorted, TARGET_COLS)
    elif best_method_name == "分模态因果前向填充":
        imputed = method_modal_causal_ffill(train_full, df_sorted, TARGET_COLS)
    elif best_method_name == "全通道前向填充":
        imputed = method_ffill_all(train_full, df_sorted, TARGET_COLS)
    elif best_method_name == "全零填充(Z-score)":
        imputed = method_zero_zscore(train_full, df_sorted, TARGET_COLS)
    elif best_method_name == "因果滚动中位数填充(W=30)":
        imputed = method_causal_rolling_median(train_full, df_sorted, TARGET_COLS, 30)
    else:
        raise ValueError(f"未知最优方法: {best_method_name}")

    for c in TARGET_COLS:
        df_sorted[c] = imputed[c]

    df_out = df_sorted.sort_values("_orig_idx").drop(columns=["_orig_idx", "_sort_ts"]).reset_index(drop=True)
    df_out.to_csv(OUT_BEST_PATH, index=False, encoding="utf-8-sig")
    print(f"已导出对比结果: {OUT_BENCH_PATH}")
    print(f"已导出最优填充全量表: {OUT_BEST_PATH} (shape={df_out.shape}, 目标列剩余缺失={int(df_out[TARGET_COLS].isna().sum().sum())})")


if __name__ == "__main__":
    run_benchmark()
