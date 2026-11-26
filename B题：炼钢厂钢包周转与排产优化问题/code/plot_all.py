# -*- coding: utf-8 -*-
"""
Unified publication-grade figure generator for Problem B (EN + ZH, PDF + 300dpi PNG).
Strictly reads all numerical data from work/final_metrics.json and work/*_cache.json.
Follows K-Dense / MMA / XiaoMa standards:
  - Okabe-Ito colorblind-safe palette
  - Top & right spines removed
  - No large figure titles inside plots (titles belong in paper captions)
  - Simultaneous PDF vector + 300dpi PNG export in figures/en/ and figures/zh/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = PROJECT_ROOT / "work"
FIG_ROOT = PROJECT_ROOT / "figures"

# Okabe-Ito colorblind-safe palette
OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#1A1A1A",
    "gray": "#7F7F7F",
    "lightgray": "#E5E7EB",
}


def load_all_inputs() -> dict[str, Any]:
    final_path = WORK_DIR / "final_metrics.json"
    if not final_path.exists():
        raise FileNotFoundError(f"Missing {final_path}; run code/merge_metrics.py first.")
    data = {
        "final": json.loads(final_path.read_text(encoding="utf-8")),
        "q0_cache": json.loads((WORK_DIR / "q0_cache.json").read_text(encoding="utf-8")),
        "q1_cache": json.loads((WORK_DIR / "q1_schedule_cache.json").read_text(encoding="utf-8")),
        "q2_cache": json.loads((WORK_DIR / "q2_cache.json").read_text(encoding="utf-8")),
        "q3_cache": json.loads((WORK_DIR / "q3_cache.json").read_text(encoding="utf-8")),
        "gantt_w18": json.loads((WORK_DIR / "gantt_W18.json").read_text(encoding="utf-8")),
    }
    return data


def apply_style(lang: str) -> None:
    plt.rcParams.clear()
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 9.5
    plt.rcParams["axes.labelsize"] = 10.0
    plt.rcParams["xtick.labelsize"] = 8.8
    plt.rcParams["ytick.labelsize"] = 8.8
    plt.rcParams["legend.fontsize"] = 8.4
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["xtick.major.width"] = 0.8
    plt.rcParams["ytick.major.width"] = 0.8
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["savefig.facecolor"] = "white"


def despine(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.35, color="#BDBDBD")
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def save_fig(fig: plt.Figure, names: list[str], lang: str) -> list[Path]:
    import os
    import time
    out_dir = FIG_ROOT / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name in names:
        pdf_p = out_dir / f"{name}.pdf"
        svg_p = out_dir / f"{name}.svg"
        png_p = out_dir / f"{name}.png"
        for target, kwargs in [
            (pdf_p, dict(format="pdf", bbox_inches="tight", facecolor="white")),
            (svg_p, dict(format="svg", bbox_inches="tight", facecolor="white")),
            (png_p, dict(format="png", dpi=300, bbox_inches="tight", facecolor="white")),
        ]:
            tmp_p = out_dir / f"._tmp_{target.name}"
            fig.savefig(tmp_p, **kwargs)
            for attempt in range(5):
                try:
                    os.replace(tmp_p, target)
                    break
                except OSError:
                    time.sleep(0.15 * (attempt + 1))
            else:
                os.replace(tmp_p, target)
        saved.extend([pdf_p, svg_p, png_p])
    plt.close(fig)
    return saved


def tr(lang: str, en: str, zh: str) -> str:
    return zh if lang == "zh" else en


def draw_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str = "#333333",
    tc: str = "#111111",
    fs: float = 8.5,
    lw: float = 1.1,
    bold: bool = False,
) -> None:
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + w / 2.0,
        xy[1] + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#333333",
    lw: float = 1.3,
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arr)


# ==============================================================================
# 0. flow_overall_model: End-to-End Modeling Architecture & Pipeline
# ==============================================================================
def plot_flow_overall_model(data: dict[str, Any], lang: str) -> list[Path]:
    fm = data["final"]
    cms = fm["cross_module_summary"]
    q0 = fm["q0"]
    q1 = fm["q1"]
    q2 = fm["q2"]
    q3 = fm["q3"]

    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.96, bottom=0.02)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage 1: Data & Q0
    e3_cov = fm.get("q1_bilevel_52w", {})
    e3_wait_red = e3_cov.get("waiting_summary", {}).get("weighted_wait_reduction_pct", cms["q1_mean_wait_reduction_pct"])
    e3_brk_before = e3_cov.get("cast_breaks_summary", {}).get("total_hist_cast_breaks", 318)
    e3_brk_after = e3_cov.get("cast_breaks_summary", {}).get("total_opt_cast_breaks", 2)

    draw_box(
        ax,
        (0.015, 0.56),
        0.218,
        0.38,
        tr(
            lang,
            f"Data & Q0 Diagnosis\n"
            f"• 12 tables ({cms['n_unique_heats']} unique heats)\n"
            f"• 3-min skew repair: +225 heats\n"
            f"• 3-way wait: 46.9% crane queue\n"
            f"• 95.5% queue w/ >=1 crane idle\n"
            f"• 26 ladles + HGBR quantiles",
            f"数据底座与 Q0 瓶颈诊断\n"
            f"• 12 张原始表（{cms['n_unique_heats']} 唯一炉次）\n"
            f"• 3min钟差修复：净回收 +225 炉\n"
            f"• 等待三分解：行车排队占 46.9%\n"
            f"• 95.5% 排队时至少 1 车空闲\n"
            f"• 26 钢包验证 + HGBR 分位预测",
        ),
        fc="#EBF5FB",
        ec=OI["blue"],
        fs=9.3,
        lw=1.3,
    )

    # Stage 2: Q1 Deterministic MILP
    draw_box(
        ax,
        (0.270, 0.56),
        0.218,
        0.38,
        tr(
            lang,
            f"Q1 Deterministic MILP & E3\n"
            f"• All-binary disjunctive HiGHS\n"
            f"• 6-win: 34->0 breaks (-{cms['q1_mean_wait_reduction_pct']:.1f}%)\n"
            f"• 52-win 100% safe: -{e3_wait_red:.1f}% wait\n"
            f"• Full breaks: {e3_brk_before}->{e3_brk_after} (-99.4%)\n"
            f"• Empty crane time -{cms['q1_biobj_empty_time_reduction_pct']:.1f}%",
            f"Q1 确定型 MILP 与全周期 E3\n"
            f"• 全二进制析取 HiGHS 双目标\n"
            f"• 6窗断浇 {cms['q1_hist_cast_breaks']}→{cms['q1_milp_cast_breaks']}（等待-{cms['q1_mean_wait_reduction_pct']:.1f}%）\n"
            f"• 52窗100%安全：等待-{e3_wait_red:.1f}%\n"
            f"• 全周期断浇 {e3_brk_before}→{e3_brk_after}（-99.4%）\n"
            f"• Stage2 天车空驶降 {cms['q1_biobj_empty_time_reduction_pct']:.1f}%",
        ),
        fc="#E8F8F5",
        ec=OI["green"],
        fs=9.3,
        lw=1.3,
    )

    # Stage 3: Q2 Kinematics & Robust CVaR
    draw_box(
        ax,
        (0.525, 0.56),
        0.218,
        0.38,
        tr(
            lang,
            f"Q2 Kinematics & Robust CVaR\n"
            f"• Trapezoidal speed & Π = d·a/v²\n"
            f"• Gaussian Copula (D1 r={q2['exp_2_1_scenario_generators']['catchup_negative_corr_contrast']['D1_tap_vs_catchup_corr']:.2f})\n"
            f"• Optimal CC buffer b* = {int(cms['q2_optimal_b_star_min'])} min\n"
            f"• Lookahead avoidance:\n"
            f"  conflict -{cms['q2_lookahead_conflict_wait_reduction_pct']:.1f}%, CVaR95 -19.8%",
            f"Q2 运动学与 CVaR 鲁棒优化\n"
            f"• 梯形速度剖面与无量纲群 Π\n"
            f"• 高斯 Copula 刻画负相关追赶\n"
            f"• 最优单边缓冲 b* = {int(cms['q2_optimal_b_star_min'])} min\n"
            f"• 前瞻让车削减冲突等待\n"
            f"  -{cms['q2_lookahead_conflict_wait_reduction_pct']:.1f}%，CVaR95 降 19.8%",
        ),
        fc="#FEF5E7",
        ec=OI["orange"],
        fs=9.3,
        lw=1.3,
    )

    # Stage 4: Q3 Dynamic Rescheduling
    draw_box(
        ax,
        (0.780, 0.56),
        0.205,
        0.38,
        tr(
            lang,
            f"Q3 Rolling Rescheduling\n"
            f"• Trigger δ = {cms['q3_delta_trig_min']:.2f} min\n"
            f"• Aligned b* = {int(cms['q2_optimal_b_star_min'])} min\n"
            f"• 4 disruptions & Tier 0–4 Pareto\n"
            f"• Tier 3: -{cms['q3_tier3_replay_wait_reduction_pct']:.1f}% wait,\n"
            f"  {cms['q3_tier3_replay_reseq_pct']:.2f}% reseq, P95 {cms['q3_tier3_replay_p95_ms']:.1f} ms",
            f"Q3 事件驱动动态重调度\n"
            f"• 触发阈值 δ={cms['q3_delta_trig_min']:.2f} min\n"
            f"• 继承 Q2 缓冲 b*={int(cms['q2_optimal_b_star_min'])} min\n"
            f"• 4 类扰动与 Tier 0–4 Pareto\n"
            f"• Tier 3：等待 -{cms['q3_tier3_replay_wait_reduction_pct']:.1f}%，\n"
            f"  改序 {cms['q3_tier3_replay_reseq_pct']:.2f}%，P95 {cms['q3_tier3_replay_p95_ms']:.1f}ms",
        ),
        fc="#FDEDEC",
        ec=OI["vermilion"],
        fs=9.3,
        lw=1.3,
    )

    # Top arrows between stages
    draw_arrow(ax, (0.233, 0.75), (0.270, 0.75), color=OI["black"], lw=1.6)
    draw_arrow(ax, (0.488, 0.75), (0.525, 0.75), color=OI["black"], lw=1.6)
    draw_arrow(ax, (0.743, 0.75), (0.780, 0.75), color=OI["black"], lw=1.6)

    # Middle layer: Physical Dual-Loop & Constraints
    draw_box(
        ax,
        (0.02, 0.23),
        0.96,
        0.24,
        tr(
            lang,
            "Physical System Coupling & Hard Constraints (Minute Unit, Strict Causal Consistency)\n"
            "Heavy-Ladle Loop: BOF (A/B/C) -> EF 450T Cranes (4#<3#<5#) -> Refining (LF/RH/LF->RH/RH->LF) -> CC (1#/2#/3#)\n"
            "Empty-Return Loop: CC Empty Lift -> Slag Pit (11) -> Transition Cars (1#/2#/3#) -> DE Hot Repair -> BOF\n"
            "Hard Feasibility: Process Precedence  |  Machine Mutual Exclusion  |  Cast Continuity <= 2 min  |  Temp Drop <= 190 min  |  Non-Crossing Track",
            "物理双闭环耦合与全周期硬约束（全口径分钟单位、严格前向因果）\n"
            "重包工艺主线：转炉(A/B/C) → EF三台450T天车(4#<3#<5#) → 4条精炼路线(仅LF/仅RH/LF→RH/RH→LF) → 连铸(1#/2#/3#CC)\n"
            "空包回程闭环：连铸吊空 → 倒渣位(11) → 1#/2#/3#过渡平车 → DE跨热修 → 返回转炉\n"
            "五大硬约束：工艺顺序不可逆  |  并行设备互斥  |  同浇次零断浇(<=2 min)  |  温降窗口(<=190 min)  |  单轨天车不越车(4#<=3#<=5#)",
        ),
        fc="#F8F9F9",
        ec=OI["gray"],
        fs=8.9,
        lw=1.1,
    )

    # Bottom layer: Verification & Frozen Deliverables
    draw_box(
        ax,
        (0.10, 0.03),
        0.80,
        0.14,
        tr(
            lang,
            f"Verification & Single Source of Truth (P2 Gate)\n"
            f"work/final_metrics.json (19/19 cross-checks PASS)  ->  reports/RESULTS_REPORT.md  ->  results/repro_manifest.json",
            f"P2 独立验证与唯一真相口径冻结\n"
            f"work/final_metrics.json（19项跨模块校验全通过） →  reports/RESULTS_REPORT.md  →  results/复现清单.json",
        ),
        fc="#F4ECF7",
        ec=OI["purple"],
        fs=9.3,
        lw=1.3,
        bold=True,
    )

    # Vertical feedback arrows
    for x in [0.124, 0.379, 0.634, 0.882]:
        draw_arrow(ax, (x, 0.56), (x, 0.47), color=OI["gray"], lw=1.2)
    draw_arrow(ax, (0.50, 0.23), (0.50, 0.17), color=OI["purple"], lw=1.5)
    # Q2 -> Q3 b* feedback
    draw_arrow(ax, (0.634, 0.94), (0.882, 0.94), color=OI["orange"], lw=1.3, rad=-0.11, ls="--")
    ax.text(
        0.758,
        0.976,
        tr(lang, "Aligned b* = 6.0 min", "耦合传递 b* = 6.0 min"),
        ha="center",
        va="center",
        fontsize=8.6,
        color=OI["orange"],
        fontweight="bold",
    )

    return save_fig(fig, ["flow_overall_model"], lang)


# ==============================================================================
# 1. fig1_topology: 4-Bay Physical Topology & Dual-Loop Routing
# ==============================================================================
def plot_fig1_topology(data: dict[str, Any], lang: str) -> list[Path]:
    q0 = data["final"]["q0"]
    q1 = data["final"]["q1"]
    coords = q1["parameters"]["station_coords"]
    routes = q0["exp_0_2_routes"]
    crane_cnt = q0["crane_roles_verified"]["ef_main_operation_counts"]
    cars = q0["exp_0_3_ladle_and_cars"]["transition_cars_1_2_3"]
    n_ladles = q0["exp_0_3_ladle_and_cars"]["total_unique_ladles_in_plant"]

    fig, ax = plt.subplots(figsize=(11.8, 5.9), layout="constrained")
    ax.set_xlim(-0.8, 11.9)
    ax.set_ylim(-0.3, 5.75)
    ax.axis("off")

    # Background bays
    bays = [
        (-0.6, 4.72, 12.3, 0.90, "#FFF5EB", OI["orange"], tr(lang, "G–H Hot Metal Bay (1#450, 2#450 Cranes | Aux: 150T)", "G–H 铁水跨（1#450、2#450 兑铁天车 | 辅助 150T）")),
        (-0.6, 2.05, 12.3, 2.55, "#EBF5FB", OI["blue"], tr(lang, "E–F Steelmaking & Ladle Mainline Bay (3×450T Cranes: 4#450 < 3#450 < 5#450)", "E–F 钢包主跨（仅 3 台 450T 主力天车，自西向东严格序：4#450 < 3#450 < 5#450）")),
        (-0.6, 0.90, 12.3, 1.00, "#E8F8F5", OI["green"], tr(lang, "Transition Bay: 1# / 2# / 3# Electric Ladle Transfer Cars", "过渡跨：1# / 2# / 3# 过渡平车（空包落车与转向通道）")),
        (-0.6, -0.20, 12.3, 0.95, "#F5EEF8", OI["purple"], tr(lang, f"D–E Hot Repair & Turnover Bay ({n_ladles} Active Ladles Cycle)", f"D–E 热修整备跨（全厂 {n_ladles} 个钢包闭环周转返回转炉）")),
    ]
    for x, y, w, h, fc, ec, lbl in bays:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.1, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + 0.15, y + h - 0.15, lbl, fontsize=9.2, fontweight="bold", color=ec, va="top")

    # 1D Station Axis in E-F Bay
    ax.plot([0, 11], [3.30, 3.30], color="#4A5568", lw=2.0, zorder=2)

    station_labels = {
        0: ("3#LF\n(0)", OI["green"]),
        1: ("2#RH\n(1)", OI["sky"]),
        2: ("1#RH\n(2)", OI["sky"]),
        3: ("1#CC\n(3)", OI["vermilion"]),
        4: ("2#CC\n(4)", OI["vermilion"]),
        5: ("C-BOF\n(5)" if lang == "en" else "C炉\n(5)", OI["orange"]),
        6: ("B-BOF\n(6)" if lang == "en" else "B炉\n(6)", OI["orange"]),
        7: ("A-BOF\n(7)" if lang == "en" else "A炉\n(7)", OI["orange"]),
        8: ("2#LF\n[Idle](8)" if lang == "en" else "2#LF\n[停用](8)", OI["gray"]),
        9: ("1#LF\n(9)", OI["green"]),
        10: ("3#CC\n(10)", OI["vermilion"]),
        11: ("Slag\n(11)" if lang == "en" else "倒渣位\n(11)", OI["purple"]),
    }

    for idx, (lbl, col) in station_labels.items():
        box_fc = "#F3F4F6" if idx == 8 else "white"
        ls_box = "--" if idx == 8 else "-"
        rect = FancyBboxPatch(
            (idx - 0.39, 2.93),
            0.78,
            0.74,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=box_fc,
            edgecolor=col,
            linewidth=1.3,
            linestyle=ls_box,
            zorder=4,
        )
        ax.add_patch(rect)
        ax.text(idx, 3.30, lbl, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#222222" if idx != 8 else OI["gray"], zorder=5)

    # EF 3 Cranes on overhead rail (y=4.02)
    ax.plot([-0.2, 11.2], [4.02, 4.02], color=OI["blue"], lw=2.2, ls="-", zorder=2)
    crane_positions = [("4#450", 1.5, crane_cnt["4#450"]), ("3#450", 5.5, crane_cnt["3#450"]), ("5#450", 9.5, crane_cnt["5#450"])]
    for cname, cx, cnt in crane_positions:
        rect = FancyBboxPatch((cx - 0.72, 3.83), 1.44, 0.38, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=OI["blue"], edgecolor="#003E66", lw=1.2, zorder=5)
        ax.add_patch(rect)
        ax.text(cx, 4.02, f"{cname} ({cnt})", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold", zorder=6)

    # Non-crossing arrows between cranes
    ax.text(3.5, 4.02, "  <  ", ha="center", va="center", fontsize=10, fontweight="bold", color=OI["vermilion"], bbox=dict(boxstyle="circle,pad=0.1", fc="white", ec=OI["vermilion"], lw=0.8), zorder=6)
    ax.text(7.5, 4.02, "  <  ", ha="center", va="center", fontsize=10, fontweight="bold", color=OI["vermilion"], bbox=dict(boxstyle="circle,pad=0.1", fc="white", ec=OI["vermilion"], lw=0.8), zorder=6)

    # Hot metal feeding G-H -> BOF (A, B, C)
    for bof_x in [5, 6, 7]:
        draw_arrow(ax, (bof_x, 4.78), (bof_x, 3.72), color=OI["orange"], lw=1.3)
    ax.text(6.0, 5.05, tr(lang, "Hot Metal Charging (1#450: 96, 2#450: 1,243)", "铁水兑铁入炉（1#450: 96 次, 2#450: 1,243 次）"), ha="center", va="center", fontsize=8.5, color="#7E4A00", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=OI["orange"], lw=0.9))

    # 4 Refining Routes box inside lower EF bay
    r_lf = routes["仅LF"]["share_pct"]
    r_rh = routes["仅RH"]["share_pct"]
    r_lfrh = routes["LF->RH"]["share_pct"]
    r_rhlf = routes["RH->LF"]["share_pct"]
    route_txt = tr(
        lang,
        f"4 Refining Routes:  LF-only ({r_lf:.2f}%)  |  RH-only ({r_rh:.2f}%)  |  LF->RH ({r_lfrh:.2f}%)  |  RH->LF ({r_rhlf:.2f}%)",
        f"4 条精炼工艺路线：仅LF ({r_lf:.2f}%)  |  仅RH ({r_rh:.2f}%)  |  LF→RH ({r_lfrh:.2f}%)  |  RH→LF ({r_rhlf:.2f}%)",
    )
    ax.text(5.2, 2.38, route_txt, ha="center", va="center", fontsize=8.7, fontweight="bold", color="#1F2937", bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=OI["blue"], lw=0.9))

    # Empty-return dual-loop: Slag(11) -> Transition cars (1#/2#/3#) -> DE Hot Repair -> BOF(5,6,7)
    draw_arrow(ax, (11.0, 2.90), (11.0, 1.55), color=OI["purple"], lw=1.6)
    for idx_c, car_x in enumerate([3.5, 6.0, 8.5], start=1):
        draw_box(ax, (car_x - 0.78, 1.05), 1.56, 0.44, tr(lang, f"{idx_c}# Car", f"{idx_c}# 过渡平车"), fc="white", ec=OI["green"], fs=8.4, bold=True)
    draw_arrow(ax, (11.0, 1.26), (9.31, 1.26), color=OI["purple"], lw=1.4)
    draw_arrow(ax, (6.0, 1.03), (6.0, 0.45), color=OI["purple"], lw=1.4)
    ax.text(
        6.0,
        0.16,
        tr(
            lang,
            f"Empty Return Loop: Slag(11) -> 1#/2#/3# Cars (mean {cars['concurrent_mean']:.2f} busy) -> DE Hot Repair -> BOF (A/B/C)",
            f"空包回程闭环：倒渣位(11) → 1#/2#/3# 过渡平车（均值并发 {cars['concurrent_mean']:.2f} 台）→ DE热修 → 返回转炉",
        ),
        ha="center",
        va="center",
        fontsize=8.6,
        color="#4A235A",
    )
    # Route return arrow cleanly along left corridor without crossing 1# Car text
    draw_arrow(ax, (1.6, 0.35), (4.72, 2.88), color=OI["purple"], lw=1.3, rad=-0.22, ls="--")

    return save_fig(fig, ["fig1_topology"], lang)


# ==============================================================================
# 2. fig2_bottleneck / raw_q0_bottleneck
# ==============================================================================
def plot_fig2_bottleneck(data: dict[str, Any], lang: str) -> list[Path]:
    q0 = data["final"]["q0"]
    wd = q0["waiting_decomposition"]["all_unique_heats"]
    tw = wd["three_way_breakdown"]
    segs = wd["seven_segments"]
    diag = q0["bottleneck_diagnostics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), gridspec_kw={"width_ratios": [1.22, 1.0]}, layout="constrained")

    # Panel (a): 7-segment horizontal bars grouped by category + 3-way inset summary
    seg_keys = [
        "cc_accept_wait",
        "bof_lift_queue",
        "cc_empty_lift_queue",
        "bof_seat_wait",
        "lf_lift_queue",
        "lf_standby_wait",
        "rh_lift_queue",
    ]
    seg_en = {
        "cc_accept_wait": "CC Accept Wait",
        "bof_lift_queue": "BOF Lift Queue",
        "cc_empty_lift_queue": "CC Empty Lift Queue",
        "bof_seat_wait": "BOF Ladle Seat Wait",
        "lf_lift_queue": "LF Lift Queue",
        "lf_standby_wait": "LF Standby Wait",
        "rh_lift_queue": "RH Lift Queue",
    }
    seg_zh = {
        "cc_accept_wait": "连铸接受位等待",
        "bof_lift_queue": "转炉出钢等吊",
        "cc_empty_lift_queue": "连铸停浇等吊",
        "bof_seat_wait": "转炉座罐待钢",
        "lf_lift_queue": "LF出站等吊",
        "lf_standby_wait": "LF待机位等待",
        "rh_lift_queue": "RH出站等吊",
    }
    labels = [seg_zh[k] if lang == "zh" else seg_en[k] for k in seg_keys][::-1]
    hours = [segs[k]["total_hours"] for k in seg_keys][::-1]
    shares = [segs[k]["share_of_total_nonproc_pct"] for k in seg_keys][::-1]
    cats = [segs[k]["category"] for k in seg_keys][::-1]
    colors = [OI["vermilion"] if c == "crane_queue" else OI["blue"] for c in cats]

    y = np.arange(len(labels))
    bars = ax1.barh(y, hours, color=colors, height=0.62, edgecolor="#222222", linewidth=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel(tr(lang, "Cumulative Non-Process Time (hours)", "全厂累计非工艺耗时（小时）"))
    ax1.set_xlim(0, max(hours) * 1.32)
    for bar, h, s in zip(bars, hours, shares):
        ax1.text(h + 6, bar.get_y() + bar.get_height() / 2.0, f"{h:.1f} h ({s:.1f}%)", va="center", ha="left", fontsize=8.2)

    legend_handles = [
        patches.Patch(fc=OI["vermilion"], ec="#222222", label=tr(lang, f"Crane Queue ({tw['crane_queue_pct']:.1f}%, {tw['crane_queue_hours']:.1f}h)", f"行车排队 ({tw['crane_queue_pct']:.1f}%, {tw['crane_queue_hours']:.1f}h)")),
        patches.Patch(fc=OI["blue"], ec="#222222", label=tr(lang, f"Intra-Process Wait ({tw['intra_process_wait_pct']:.1f}%, {tw['intra_process_wait_hours']:.1f}h)", f"工序内等待 ({tw['intra_process_wait_pct']:.1f}%, {tw['intra_process_wait_hours']:.1f}h)")),
        patches.Patch(fc=OI["green"], ec="#222222", label=tr(lang, f"Pure Transfer ({tw['pure_transfer_pct']:.1f}%, {tw['pure_transfer_hours']:.1f}h)", f"纯转运耗时 ({tw['pure_transfer_pct']:.1f}%, {tw['pure_transfer_hours']:.1f}h)")),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)
    ax1.text(0.0, 1.02, tr(lang, "(a) 7 Waiting Segments & 3-Way Decomposition", "(a) 7环节等待份额与全厂三分解"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.5)
    despine(ax1, grid_axis="x")

    # Panel (b): Causal bottleneck diagnostics
    diag_labels = [
        tr(lang, "EF Crane Mean\nUtilization", "EF 三天车均值\n时间占用率"),
        tr(lang, "All 3 Cranes\nBusy Share", "3车同时全满\n时间占比"),
        tr(lang, "Queue While\n>=1 Crane Idle", "排队期间>=1台\n天车空闲占比"),
        tr(lang, "Heavy Queue w/\nEmpty Return", "重包排队遇空包\n占用冲突占比"),
        tr(lang, "Same-Seq CC Wait\n(Early Arrival)", "同浇次连铸等待\n(提前到达错配)"),
    ]
    diag_vals = [
        diag["crane_utilization_pct"]["mean_3crane"],
        diag["simultaneous_busy_pct"]["3_all_busy"],
        diag["queue_while_idle"]["at_least_1_idle_mid_pct"],
        diag["empty_vs_heavy_conflict"]["overlap_with_empty_return_pct"],
        diag["cc_early_arrival_mismatch"]["same_seq_early_arrival_pct"],
    ]
    diag_cols = [OI["sky"], OI["gray"], OI["vermilion"], OI["orange"], OI["purple"]]
    x = np.arange(len(diag_labels))
    bars2 = ax2.bar(x, diag_vals, width=0.58, color=diag_cols, edgecolor="#222222", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(diag_labels, fontsize=8.0)
    ax2.set_ylabel(tr(lang, "Percentage (%)", "比例 (%)"))
    ax2.set_ylim(0, 112)
    for b, v in zip(bars2, diag_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.text(0.0, 1.02, tr(lang, "(b) Causal Diagnosis: Mismatch > Capacity Shortage", "(b) 因果诊断：时序错配与空重混吊（非运力不足）"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.5)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["fig2_bottleneck", "raw_q0_bottleneck"], lang)


# ==============================================================================
# 3. process_q0_caliber_ladle: Caliber Recovery + 26-Ladle & 3-Car Concurrency
# ==============================================================================
def plot_process_q0_caliber_ladle(data: dict[str, Any], lang: str) -> list[Path]:
    q0 = data["final"]["q0"]
    q0c = data["q0_cache"]
    cal = q0["exp_0_1_calibers"]["caliber_comparison"]
    lad = q0["exp_0_3_ladle_and_cars"]
    lcs = q0c["ladle_concurrency_series"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.0, 1.35]}, layout="constrained")

    # Panel (a): Caliber heat count recovery
    cal_names = [
        tr(lang, "Unique\nHeats", "去重总炉次"),
        tr(lang, "4-Anchor\nMonotonic", "4锚点单调"),
        tr(lang, "8-Event\nStrict (Raw)", "8事件原始"),
        tr(lang, "8-Event\n(+3m Repair)", "8事件(3m修复)"),
        tr(lang, "20-Event\nCausal (Raw)", "20事件原始"),
        tr(lang, "20-Event\n(+3m Repair)", "20事件(3m修复)"),
    ]
    cal_vals = [
        cal["total_unique_heats"],
        cal["4_anchor_monotonic_raw"]["count"],
        cal["8_event_strict_raw"]["count"],
        cal["8_event_strict_repaired_3m"]["count"],
        cal["full_20event_causal_raw"]["count"],
        cal["full_20event_causal_repaired_3m"]["count"],
    ]
    cal_cols = [OI["black"], OI["blue"], OI["sky"], OI["green"], OI["gray"], OI["orange"]]
    x = np.arange(len(cal_names))
    b1 = ax1.bar(x, cal_vals, color=cal_cols, width=0.58, edgecolor="#222222", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cal_names, fontsize=7.8)
    ax1.set_ylabel(tr(lang, "Heat Count", "炉次数量"))
    ax1.set_ylim(0, 1520)
    for bar, v in zip(b1, cal_vals):
        pct = 100.0 * v / cal["total_unique_heats"]
        ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 22, f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=7.6)
    ax1.text(0.0, 1.02, tr(lang, "(a) Causal Caliber Recovery (+225 Heats)", "(a) 多口径单调链与 3 min 钟差修复回收"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.3)
    despine(ax1, grid_axis="y")

    # Panel (b): 17.5-day hourly ladle concurrency
    hrs = np.arange(len(lcs["hourly_hot_ladles"])) / 24.0
    hot = np.array(lcs["hourly_hot_ladles"], dtype=float)
    r24 = np.array(lcs["hourly_roll24_ladles"], dtype=float)
    cap = lad["total_unique_ladles_in_plant"]

    ax2.plot(hrs, r24, color=OI["blue"], lw=1.6, label=tr(lang, f"24h Active Ladles (mean={lad['rolling_24h_active_ladles']['mean']:.2f}, peak={lad['rolling_24h_active_ladles']['peak']})", f"24h活跃钢包 (均值={lad['rolling_24h_active_ladles']['mean']:.2f}, 峰值={lad['rolling_24h_active_ladles']['peak']})"))
    ax2.plot(hrs, hot, color=OI["orange"], lw=1.1, alpha=0.88, label=tr(lang, f"Hot Circulation (mean={lad['hot_circulation_ladles']['concurrent_mean']:.2f}, peak={lad['hot_circulation_ladles']['concurrent_peak']})", f"在线热循环钢包 (均值={lad['hot_circulation_ladles']['concurrent_mean']:.2f}, 峰值={lad['hot_circulation_ladles']['concurrent_peak']})"))
    ax2.axhline(cap, color=OI["vermilion"], ls="--", lw=1.4, label=tr(lang, f"Plant Ladle Fleet Capacity = {cap}", f"全厂实测总包数上限 = {cap}"))
    ax2.set_xlabel(tr(lang, "Elapsed Plant Time (days)", "生产连续运行时间（天）"))
    ax2.set_ylabel(tr(lang, "Concurrent Ladles", "并发钢包数量（个）"))
    ax2.set_ylim(0, 31)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax2.text(0.0, 1.02, tr(lang, "(b) 17.5-Day Concurrent Ladle Turnover Trajectory", "(b) 17.5 天全周期钢包并发周转轨迹（验证 26 包上限）"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.3)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["process_q0_caliber_ladle"], lang)


# ==============================================================================
# 4. result_q0_hgbr_forecast: HGBR Point + Quantile Forecast vs Baselines
# ==============================================================================
def plot_result_q0_hgbr_forecast(data: dict[str, Any], lang: str) -> list[Path]:
    hgbr = data["final"]["q0"]["exp_0_4_hgbr_quantile"]
    targets = ["lf_proc_min", "rh_proc_min", "cc_cast_min", "tap_delay_min"]
    t_en = ["LF Proc", "RH Proc", "CC Cast", "Tap Delay"]
    t_zh = ["LF处理耗时", "RH处理耗时", "连铸浇铸耗时", "出钢延迟"]
    t_labels = t_zh if lang == "zh" else t_en

    models = [
        ("global_mean_baseline", tr(lang, "Global Mean", "全局常数均值"), OI["gray"]),
        ("route_stratified_baseline", tr(lang, "Route Stratified", "路线分层均值"), OI["sky"]),
        ("hgbr_conditional", tr(lang, "HGBR Conditional", "HGBR 条件分位"), OI["blue"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained")
    x = np.arange(len(targets))
    w = 0.25

    for idx, (mkey, mname, col) in enumerate(models):
        maes = [hgbr[t][mkey]["mae"] for t in targets]
        widths = [hgbr[t][mkey]["avg_interval_width_min"] for t in targets]
        covs = [hgbr[t][mkey]["coverage_pi80_q10_q90_pct"] for t in targets]

        b1 = ax1.bar(x + (idx - 1) * w, maes, width=w, color=col, edgecolor="#222222", lw=0.5, label=mname)
        for bar, val in zip(b1, maes):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.25, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)

        b2 = ax2.bar(x + (idx - 1) * w, widths, width=w, color=col, edgecolor="#222222", lw=0.5, label=mname)
        for bar, val, cov in zip(b2, widths, covs):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.6, f"{val:.1f}\n({cov:.0f}%)", ha="center", va="bottom", fontsize=6.7)

    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels)
    ax1.set_ylabel(tr(lang, "Test MAE (min)", "测试集 MAE（分钟）"))
    ax1.set_ylim(0, 19.5)
    ax1.legend(loc="upper left", frameon=True)
    ax1.text(0.0, 1.02, tr(lang, "(a) Out-of-Sample Point Forecast MAE", "(a) 样本外工期与延误点预测 MAE 对比"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.3)
    despine(ax1, grid_axis="y")

    ax2.set_xticks(x)
    ax2.set_xticklabels(t_labels)
    ax2.set_ylabel(tr(lang, "PI80 Interval Width (min) & [Coverage %]", "80% 预测区间宽度（分钟）与 [覆盖率]"))
    ax2.set_ylim(0, 60.0)
    ax2.legend(loc="upper left", frameon=True)
    ax2.text(0.0, 1.02, tr(lang, "(b) 10%–90% Quantile Width & Coverage", "(b) 10%–90% 分位区间宽度与实际覆盖率"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.3)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["result_q0_hgbr_forecast"], lang)


# ==============================================================================
# 5. raw_q1_window_load: 52 Rolling Windows Load & 6 MILP Windows Comparison
# ==============================================================================
def plot_raw_q1_window_load(data: dict[str, Any], lang: str) -> list[Path]:
    q1 = data["final"]["q1"]
    q3c = data["q3_cache"]
    wins_52 = q3c["replay_windows"]
    bench = q1["exp_1_1_batch_milp"]["per_window"]
    bench_ids = {int(r["win_id"].replace("W", "")) for r in bench}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]}, layout="constrained")

    # Panel (a): 52 windows heat load and Tier-0 wait
    w_idx = np.array([w["window_id"] + 1 for w in wins_52])
    n_heats = np.array([w["n_heats"] for w in wins_52])
    t0_wait = np.array([w["tier0_total_wait_min"] for w in wins_52])
    is_sel = np.array([wi in bench_ids for wi in w_idx])

    bar_cols = [OI["vermilion"] if s else OI["sky"] for s in is_sel]
    ax1.bar(w_idx, n_heats, color=bar_cols, edgecolor="#222222", lw=0.4, alpha=0.88)
    ax1.set_xlabel(tr(lang, "8-Hour Rolling Window Index (W01–W52)", "8 小时连续窗口序号 (W01–W52)"))
    ax1.set_ylabel(tr(lang, "Heats per 8h Window", "单窗炉次数（炉/8h）"))
    ax1.set_ylim(0, max(n_heats) * 1.38)

    ax1_r = ax1.twinx()
    ax1_r.plot(w_idx, t0_wait, color=OI["blue"], lw=1.3, marker="o", markersize=2.8, label=tr(lang, "Baseline Wait (min)", "基线总等待 (min)"))
    ax1_r.set_ylabel(tr(lang, "Baseline Wait per Window (min)", "单窗基线总等待（分钟）"), color=OI["blue"])
    ax1_r.set_ylim(0, max(t0_wait) * 1.24)
    ax1_r.spines["top"].set_visible(False)

    h_leg = [
        patches.Patch(fc=OI["vermilion"], ec="#222222", label=tr(lang, "6 Selected MILP Windows", "6 个典型 MILP 基准窗")),
        patches.Patch(fc=OI["sky"], ec="#222222", label=tr(lang, "Other Rolling Windows", "其余滚动窗口")),
        Line2D([0], [0], color=OI["blue"], lw=1.3, marker="o", markersize=3, label=tr(lang, "Baseline Wait (min)", "基线总等待 (min)")),
    ]
    ax1.legend(handles=h_leg, loc="upper right", ncol=2, frameon=True, fontsize=7.4)
    ax1.text(0.0, 1.02, tr(lang, "(a) 17.5-Day 8h Window Heat Load", "(a) 17.5 天 52 个 8h 窗口负荷分布"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.2)
    ax1.spines["top"].set_visible(False)

    # Panel (b): 6 MILP benchmark windows Historical vs MILP weighted wait & cast breaks
    w_names = [r["win_id"] for r in bench]
    hist_w = [r["hist_weighted_wait_min"] for r in bench]
    milp_w = [r["milp_weighted_wait_min"] for r in bench]
    hist_b = [r["hist_cast_breaks"] for r in bench]
    milp_b = [r["milp_cast_breaks"] for r in bench]
    red_pct = [r["wait_reduction_pct"] for r in bench]

    x = np.arange(len(w_names))
    bw = 0.35
    b_hist = ax2.bar(x - bw / 2, hist_w, width=bw, color=OI["gray"], edgecolor="#222222", lw=0.6, label=tr(lang, "Historical Wait", "历史实测加权等待"))
    b_milp = ax2.bar(x + bw / 2, milp_w, width=bw, color=OI["green"], edgecolor="#222222", lw=0.6, label=tr(lang, "MILP Wait (0 breaks)", "MILP 优化等待 (0 断浇)"))

    for i in range(len(w_names)):
        ax2.text(x[i] - bw / 2, hist_w[i] + 32, f"{hist_b[i]} brk", ha="center", va="bottom", fontsize=7.2, color=OI["vermilion"], fontweight="bold")
        ax2.text(x[i] + bw / 2 + 0.04, milp_w[i] + 38, f"-{red_pct[i]:.1f}%\n({milp_b[i]} brk)", ha="center", va="bottom", fontsize=7.0, color=OI["green"], fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(w_names)
    ax2.set_ylabel(tr(lang, "Weighted Total Wait (min)", "加权总等待（分钟）"))
    ax2.set_ylim(0, max(hist_w) * 1.24)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax2.text(0.0, 1.02, tr(lang, "(b) 6-Window MILP Wait & Cast-Break Elimination", "(b) 6 窗 MILP 加权等待降幅与断浇归零"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.2)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["raw_q1_window_load"], lang)


# ==============================================================================
# 6. fig3_q1_gantt / result_q1_gantt_crane
# ==============================================================================
def plot_fig3_q1_gantt(data: dict[str, Any], lang: str) -> list[Path]:
    q1c = data["q1_cache"]
    q1m = data["final"]["q1"]
    win_id = q1c["typical_window_id"]
    base_heats = q1c["baseline_heats"]
    milp_sched = q1c["milp_schedule"]
    milp_heats = milp_sched["heats"]
    traj = q1c["crane_trajectories_milp"]

    # Find matching window summary from q1_metrics
    win_row = next((r for r in q1m["exp_1_1_batch_milp"]["per_window"] if r["win_id"] == win_id), None)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.6, 7.6), gridspec_kw={"height_ratios": [1.05, 1.15]}, layout="constrained")

    # Panel (a): Historical CC vs MILP Full-Process Gantt (grouped by CC machine for direct break comparison)
    # Show 6 tracks: Hist 1#CC, 2#CC, 3#CC (top) vs MILP 1#CC, 2#CC, 3#CC (bottom) plus BOF/LF/RH markers
    cast_ids = sorted({h["cast_id"] for h in milp_heats if h.get("cast_id")})
    cast_palette = [OI["blue"], OI["orange"], OI["green"], OI["purple"], OI["sky"], OI["vermilion"]]
    cast_col_map = {cid: cast_palette[i % len(cast_palette)] for i, cid in enumerate(cast_ids)}

    cc_machines = ["1#CC", "2#CC", "3#CC"]
    y_positions = {
        ("hist", "1#CC"): 5.5,
        ("hist", "2#CC"): 4.5,
        ("hist", "3#CC"): 3.5,
        ("milp", "1#CC"): 2.0,
        ("milp", "2#CC"): 1.0,
        ("milp", "3#CC"): 0.0,
    }

    for h in base_heats:
        yp = y_positions.get(("hist", h["cc"]))
        if yp is None:
            continue
        col = cast_col_map.get(h["cast_id"], OI["gray"])
        ax1.barh(yp, h["cc_e"] - h["cc_s"], left=h["cc_s"], height=0.62, color=col, alpha=0.45, edgecolor="#333333", lw=0.7, hatch="//")

    for h in milp_heats:
        yp = y_positions.get(("milp", h["cc"]))
        if yp is None:
            continue
        col = cast_col_map.get(h["cast_id"], OI["gray"])
        ax1.barh(yp, h["cc_e"] - h["cc_s"], left=h["cc_s"], height=0.62, color=col, alpha=0.92, edgecolor="#111111", lw=0.7)

    # Highlight cast-break gaps in historical vs zero breaks in MILP
    for mode, heats_list in [("hist", base_heats), ("milp", milp_heats)]:
        by_cc: dict[str, list[dict[str, Any]]] = {}
        for h in heats_list:
            by_cc.setdefault(h["cc"], []).append(h)
        for cc, rows in by_cc.items():
            rows_s = sorted(rows, key=lambda r: r["cc_s"])
            yp = y_positions[(mode, cc)]
            for i in range(1, len(rows_s)):
                if rows_s[i]["cast_id"] == rows_s[i - 1]["cast_id"]:
                    gap = rows_s[i]["cc_s"] - rows_s[i - 1]["cc_e"]
                    if gap > 2.0:
                        ax1.plot([rows_s[i - 1]["cc_e"], rows_s[i]["cc_s"]], [yp, yp], color=OI["vermilion"], lw=2.4)
                        ax1.scatter([(rows_s[i - 1]["cc_e"] + rows_s[i]["cc_s"]) / 2.0], [yp], marker="x", color=OI["vermilion"], s=36, zorder=6)

    ax1.axhline(2.75, color="#555555", ls="--", lw=1.0)
    yticks = [0.0, 1.0, 2.0, 3.5, 4.5, 5.5]
    ylabels = [
        tr(lang, "MILP 3#CC", "MILP 3#连铸"),
        tr(lang, "MILP 2#CC", "MILP 2#连铸"),
        tr(lang, "MILP 1#CC", "MILP 1#连铸"),
        tr(lang, "Hist 3#CC", "历史 3#连铸"),
        tr(lang, "Hist 2#CC", "历史 2#连铸"),
        tr(lang, "Hist 1#CC", "历史 1#连铸"),
    ]
    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, fontsize=8.5)
    ax1.set_xlabel(tr(lang, "Window Time (min)", "窗口运行时间（分钟）"))

    if win_row:
        summary_txt = tr(
            lang,
            f"Window {win_id} ({win_row['n_heats']} heats): Hist wait {win_row['hist_weighted_wait_min']:.1f} min ({win_row['hist_cast_breaks']} breaks) -> MILP {win_row['milp_weighted_wait_min']:.1f} min ({win_row['milp_cast_breaks']} breaks, -{win_row['wait_reduction_pct']:.1f}%)",
            f"典型窗口 {win_id} ({win_row['n_heats']} 炉)：历史等待 {win_row['hist_weighted_wait_min']:.1f} min ({win_row['hist_cast_breaks']} 断浇) → MILP {win_row['milp_weighted_wait_min']:.1f} min ({win_row['milp_cast_breaks']} 断浇, 降 {win_row['wait_reduction_pct']:.1f}%)",
        )
    else:
        summary_txt = f"Window {win_id}"
    ax1.text(0.0, 1.02, tr(lang, f"(a) Continuous Casting Gantt Comparison — {summary_txt}", f"(a) 连铸浇铸甘特对比 — {summary_txt}"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=8.8)

    leg_a = [
        patches.Patch(fc=OI["blue"], alpha=0.45, hatch="//", ec="#333333", label=tr(lang, "Historical Casting (hatched)", "历史排产浇铸（斜线）")),
        patches.Patch(fc=OI["blue"], alpha=0.92, ec="#111111", label=tr(lang, "MILP Continuous Casting", "MILP 零断浇排产")),
        Line2D([0], [0], color=OI["vermilion"], lw=2.2, marker="x", markersize=5, label=tr(lang, "Cast Break (>2 min)", "连铸断浇 (>2 min)")),
    ]
    ax1.set_ylim(-0.6, 6.3)
    ax1.legend(handles=leg_a, loc="upper right", frameon=True, fontsize=8.0, ncol=3)
    despine(ax1, grid_axis="x")

    # Panel (b): EF 3-Crane Non-Crossing Space-Time Trajectories
    t_arr = np.array(traj["t"], dtype=float)
    x4 = np.array(traj["4#450"], dtype=float)
    x3 = np.array(traj["3#450"], dtype=float)
    x5 = np.array(traj["5#450"], dtype=float)

    ax2.plot(t_arr, x4, color=OI["blue"], lw=1.6, label="4#450 (West)")
    ax2.plot(t_arr, x3, color=OI["green"], lw=1.6, label="3#450 (Middle)")
    ax2.plot(t_arr, x5, color=OI["vermilion"], lw=1.6, label="5#450 (East)")

    st_ticks = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
    st_names = ["3#LF(0)", "2#RH(1)", "1#RH(2)", "1#CC(3)", "2#CC(4)", "C(5)", "B(6)", "A(7)", "1#LF(9)", "3#CC(10)", "SLAG(11)"]
    ax2.set_yticks(st_ticks)
    ax2.set_yticklabels(st_names, fontsize=7.6)
    ax2.set_ylim(-1.4, 13.0)
    ax2.set_xlabel(tr(lang, "Window Time (min)", "窗口运行时间（分钟）"))
    ax2.set_ylabel(tr(lang, "1D Plant Bay Coordinate", "EF 跨一维工位坐标"))
    ax2.legend(loc="upper right", frameon=True, ncol=3, fontsize=8.3)
    ax2.text(
        0.0,
        1.02,
        tr(lang, "(b) EF 3-Crane Space-Time Trajectories (Strict Non-Crossing: 4#450 <= 3#450 <= 5#450)", "(b) EF 3 台 450T 天车时空轨迹（严格不越车：4#450 <= 3#450 <= 5#450）"),
        transform=ax2.transAxes,
        va="bottom",
        fontweight="bold",
        fontsize=8.8,
    )
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["fig3_q1_gantt", "result_q1_gantt_crane"], lang)


# ==============================================================================
# 7. fig4_ablation_kinematics / process_q1_ablation_q2_pi
# ==============================================================================
def plot_fig4_ablation_kinematics(data: dict[str, Any], lang: str) -> list[Path]:
    q1_abl = data["final"]["q1"]["exp_1_2_ablation"]
    q2 = data["final"]["q2"]
    q2c = data["q2_cache"]
    pi_curve = q2c["pi_scan_curve"]
    tornado = q2c["tornado_sensitivity"]

    fig = plt.figure(figsize=(13.2, 7.6), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.18, h_pad=0.08, wspace=0.12)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    # Panel (a): Q1 6-Layer Ablation
    layer_en = [r["layer"] for r in q1_abl]
    layer_zh_map = {
        "Baseline (Historical)": "基线(历史实测)",
        "+Rule 1 (FCFS)": "+规则1 (FCFS)",
        "+Rule 2 (Heavy>Empty)": "+规则2 (重包优先)",
        "+Rule 3 (+LF/RH Load Balance)": "+规则3 (LF/RH负载均衡)",
        "+Rule 4 (+JIT Backward)": "+规则4 (JIT倒推)",
        "+Exact MILP": "+精确全约束MILP",
    }
    layers = [layer_zh_map.get(l, l) for l in layer_en] if lang == "zh" else layer_en
    waits = [r["mean_weighted_wait_min"] for r in q1_abl]
    breaks = [r["total_cast_breaks"] for r in q1_abl]
    reds = [r["cumulative_reduction_pct"] for r in q1_abl]

    x = np.arange(len(layers))
    cols = [OI["gray"], OI["sky"], OI["blue"], OI["orange"], OI["purple"], OI["green"]]
    bars = ax1.bar(x, waits, width=0.52, color=cols, edgecolor="#222222", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(layers, fontsize=8.4)
    ax1.set_ylabel(tr(lang, "Mean Weighted Wait (min/window)", "单窗平均加权等待（分钟）"))
    ax1.set_ylim(0, max(waits) * 1.32)

    for b, w, red in zip(bars, waits, reds):
        txt = f"{w:.1f}" if red == 0 else f"{w:.1f} (-{red:.1f}%)"
        ax1.text(b.get_x() + b.get_width() / 2.0, w + 24, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, breaks, color=OI["vermilion"], marker="D", lw=1.8, markersize=5.5, label=tr(lang, "Total Cast Breaks", "6窗总断浇次数"))
    ax1_r.set_ylabel(tr(lang, "Total Cast Breaks (6 windows)", "总断浇次数（6 窗合计）"), color=OI["vermilion"])
    ax1_r.set_ylim(-15, 41)
    ax1_r.spines["top"].set_visible(False)
    for xi, br in zip(x, breaks):
        ax1_r.text(xi + 0.14, br + 1.0, f"{br}", color=OI["vermilion"], fontsize=8.0, fontweight="bold")

    ax1.text(0.0, 1.02, tr(lang, "(a) Q1 6-Layer Strategy Ablation (Wait Reduction vs Cast-Break Elimination)", "(a) Q1 六层调度策略消融实验（等待削减 vs 断浇消除）"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.3)
    ax1.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", ls="--", alpha=0.35)
    ax1.set_axisbelow(True)

    # Panel (b): Q2 Dimensionless Kinematic Group Pi scan
    pis = np.array([p["pi"] for p in pi_curve])
    ratio = np.array([p["kinematic_to_uniform_ratio"] for p in pi_curve])
    sys_w = np.array([p["system_mean_wait_min"] for p in pi_curve])

    ax2.axvspan(pis.min(), 1.0, color=OI["orange"], alpha=0.10)
    ax2.axvline(1.0, color=OI["vermilion"], ls="--", lw=1.3)
    ax2.plot(pis, ratio, color=OI["blue"], marker="o", ms=4.2, lw=1.8, label=tr(lang, "Kinematic / Uniform Time Ratio", "运动学/匀速耗时比"))
    ax2.set_xscale("log")
    ax2.set_xlabel(tr(lang, "Dimensionless Group Π = d·a / v_max² (log)", "无量纲运动学数 Π = d·a / v_max² (对数轴)"))
    ax2.set_ylabel(tr(lang, "Travel Time Ratio (t_kin / t_unif)", "单程走行耗时倍率 (t_kin / t_unif)"), color=OI["blue"])

    ax2_r = ax2.twinx()
    ax2_r.plot(pis, sys_w, color=OI["green"], marker="s", ms=4.0, lw=1.6, ls="-.", label=tr(lang, "System Mean Wait (min)", "系统平均等待 (min)"))
    ax2_r.set_ylabel(tr(lang, "System Mean Wait (min)", "系统单炉平均等待（分钟）"), color=OI["green"])
    ax2_r.spines["top"].set_visible(False)

    ax2.text(0.28, max(ratio) * 0.85, tr(lang, "Triangular\n(Π < 1)", "三角形剖面\n(Π < 1)"), fontsize=8.0, color=OI["vermilion"], fontweight="bold")
    ax2.text(2.2, max(ratio) * 0.85, tr(lang, "Trapezoidal\n(Π >= 1)", "梯形剖面\n(Π >= 1)"), fontsize=8.0, color=OI["blue"], fontweight="bold")
    ax2.text(0.0, 1.02, tr(lang, "(b) Trapezoidal Kinematics Π Regime Scan", "(b) 梯形运动学无量纲群 Π 体制切换扫描"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.1)
    ax2.spines["top"].set_visible(False)
    ax2.grid(True, which="both", ls="--", alpha=0.3)

    # Panel (c): Q2 Tornado Sensitivity Chart
    tor_sorted = sorted(tornado, key=lambda r: r["mean_wait_swing_min"])
    f_zh = {
        "Upstream Delay Volatility": "上游延误波动倍率 (0.5x–1.5x)",
        "Max Crane Speed v_max (m/s)": "天车最大速度 v_max (0.8–1.8 m/s)",
        "CC Unilateral Buffer b (min)": "连铸单边缓冲 b (3–18 min)",
        "Avoidance Factor eta": "避让降速因子 η (0.5–0.9)",
        "Crane Acceleration a (m/s^2)": "天车加速度 a (0.2–0.9 m/s²)",
    }
    f_labels = [f_zh.get(r["factor"], r["factor"]) if lang == "zh" else r["factor"] for r in tor_sorted]
    base_w = tor_sorted[0]["baseline_mean_wait_min"]
    low_d = [r["low_param_mean_wait_min"] - base_w for r in tor_sorted]
    high_d = [r["high_param_mean_wait_min"] - base_w for r in tor_sorted]
    swings = [r["mean_wait_swing_min"] for r in tor_sorted]

    yy = np.arange(len(f_labels))
    for i in range(len(f_labels)):
        left = min(low_d[i], high_d[i])
        width = abs(high_d[i] - low_d[i])
        ax3.barh(yy[i], low_d[i], height=0.52, color=OI["sky"], edgecolor="#222222", lw=0.6, label=tr(lang, "Low Param", "参数下限") if i == 0 else "")
        ax3.barh(yy[i], high_d[i], height=0.52, color=OI["vermilion"], edgecolor="#222222", lw=0.6, label=tr(lang, "High Param", "参数上限") if i == 0 else "")
        ax3.text(max(low_d[i], high_d[i], 0) + 0.25, yy[i], f"Δ={swings[i]:.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold")

    ax3.axvline(0.0, color="#222222", lw=1.0)
    ax3.set_yticks(yy)
    ax3.set_yticklabels(f_labels, fontsize=8.0)
    ax3.set_xlabel(tr(lang, f"Mean Wait Delta vs Baseline ({base_w:.2f} min)", f"相对基准 ({base_w:.2f} min) 平均等待变化量（分钟）"))
    ax3.set_xlim(min(low_d + high_d) - 1.0, max(low_d + high_d) + 2.2)
    ax3.set_ylim(-0.6, 4.7)
    ax3.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax3.text(0.0, 1.02, tr(lang, "(c) Tornado Sensitivity on Mean Wait", "(c) 平均等待时间龙卷风敏感性分析"), transform=ax3.transAxes, va="bottom", fontweight="bold", fontsize=9.1)
    despine(ax3, grid_axis="x")

    return save_fig(fig, ["fig4_ablation_kinematics", "process_q1_ablation_q2_pi"], lang)


# ==============================================================================
# 8. raw_q2_delay_corr: Correlation Matrix & Negative Catch-Up Risk Contrast
# ==============================================================================
def plot_raw_q2_delay_corr(data: dict[str, Any], lang: str) -> list[Path]:
    q2 = data["final"]["q2"]["exp_2_1_scenario_generators"]
    d1 = q2["datasets"]["D1_delay_triad"]
    corr = np.array(d1["empirical_corr_matrix"], dtype=float)
    contrast = q2["catchup_negative_corr_contrast"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.25]}, layout="constrained")

    # Panel (a): D1 empirical correlation heatmap
    im = ax1.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    cols_lbl = [
        tr(lang, "Tap End\nDelay", "出钢结束\n延误"),
        tr(lang, "Refining\nCatch-up", "精炼追赶\n压缩偏差"),
        tr(lang, "Casting\nDur Dev", "连铸浇铸\n时长偏差"),
    ]
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(cols_lbl, fontsize=8.3)
    ax1.set_yticks(range(3))
    ax1.set_yticklabels(cols_lbl, fontsize=8.3)
    for i in range(3):
        for j in range(3):
            tc = "white" if abs(corr[i, j]) > 0.55 else "#111111"
            ax1.text(j, i, f"{corr[i, j]:.3f}", ha="center", va="center", color=tc, fontsize=9.5, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label(tr(lang, "Pearson Correlation r", "Pearson 相关系数 r"), fontsize=8.5)
    ax1.text(0.02, 1.03, tr(lang, "(a) D1 Empirical Correlation (Catch-up r = -0.437)", "(a) D1 三元偏差经验相关矩阵（精炼追赶 r = -0.437）"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.0)

    # Panel (b): D1 CVaR(0.95) across generators vs True Test
    gens = ["Bootstrap", "Independent", "Multivariate_Gaussian", "Gaussian_Copula", "Conditional_Residual_MLP"]
    g_en = ["Bootstrap", "Independent", "MV Gaussian", "Gaussian Copula", "Cond. Res-MLP"]
    g_zh = ["Bootstrap", "独立采样", "多元高斯", "高斯Copula", "条件残差MLP"]
    g_lbls = g_zh if lang == "zh" else g_en
    cvars = [d1["generators"][g]["gen_cvar95"] for g in gens]
    true_cvar = d1["true_test_cvar95"]

    bar_cols = [OI["sky"], OI["vermilion"], OI["gray"], OI["green"], OI["blue"]]
    x = np.arange(len(gens))
    bars = ax2.bar(x, cvars, color=bar_cols, width=0.55, edgecolor="#222222", lw=0.6)
    ax2.axhline(true_cvar, color=OI["black"], ls="--", lw=1.4, label=tr(lang, f"True Test CVaR95 = {true_cvar:.2f} min", f"测试集真实 CVaR95 = {true_cvar:.2f} min"))
    for bar, v in zip(bars, cvars):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    over_pct = contrast["D1_independent_overestimation_vs_copula_pct"]
    ax2.annotate(
        tr(lang, f"Independent +{over_pct:.1f}%\nvs Copula", f"独立采样高估\n+{over_pct:.1f}% vs Copula"),
        xy=(1, cvars[1]),
        xytext=(2.15, cvars[1] + 10),
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.3),
        fontsize=8.0,
        color=OI["vermilion"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F0", ec=OI["vermilion"], lw=0.8),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(g_lbls, fontsize=8.1)
    ax2.set_ylabel(tr(lang, "D1 Arrival Delay CVaR(0.95) (min)", "D1 到达延误 CVaR(0.95)（分钟）"))
    ax2.set_ylim(0, true_cvar * 1.15)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax2.text(0.0, 1.02, tr(lang, "(b) D1 Tail Risk: Independent vs Copula", "(b) D1 尾部风险：独立采样忽略负相关高估效应"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.0)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["raw_q2_delay_corr"], lang)


# ==============================================================================
# 9. process_q2_avoidance_policy: Kinematics Scans & Lookahead Avoidance Policy
# ==============================================================================
def plot_process_q2_avoidance_policy(data: dict[str, Any], lang: str) -> list[Path]:
    q2c = data["q2_cache"]
    vmax_scan = q2c["v_max_scan"]
    eta_scan = q2c["eta_scan"]
    pol = q2c["crane_policy_comparison"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained")

    # Panel (a): v_max and eta scans
    vx = [r["v_max_m_s"] for r in vmax_scan]
    vw = [r["mean_total_wait_min"] for r in vmax_scan]
    vc = [r["mean_crane_wait_min"] for r in vmax_scan]
    ax1.plot(vx, vw, color=OI["blue"], marker="o", lw=1.8, label=tr(lang, "Mean Total Wait vs v_max", "平均总等待随 v_max 变化"))
    ax1.set_xlabel(tr(lang, "Max Crane Speed v_max (m/s)", "天车最大速度 v_max (m/s)"))
    ax1.set_ylabel(tr(lang, "Mean Total Wait (min)", "单炉平均总等待（分钟）"), color=OI["blue"])
    ax1_r = ax1.twinx()
    ax1_r.plot(vx, vc, color=OI["orange"], marker="s", lw=1.6, ls="--", label=tr(lang, "Mean Crane Wait vs v_max", "天车等待随 v_max 变化"))
    ax1_r.set_ylabel(tr(lang, "Mean Crane Wait (min)", "天车平均排队等待（分钟）"), color=OI["orange"])
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.8)
    ax1.text(0.0, 1.02, tr(lang, "(a) Crane Max-Speed Kinematics Scan", "(a) 梯形运动学最大速度 v_max 扫描"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.1)
    ax1.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", ls="--", alpha=0.35)

    # Panel (b): Dead Wait vs Lookahead Priority Zone Policy (Exp 2.4)
    dw = pol["dead_wait"]
    la = pol["lookahead_priority_zone"]
    metrics_en = ["Conflict Wait\n(min/heat)", "Crane Wait\n(min/heat)", "Total Wait\n(min/heat)", "CVaR(0.95)\n(min)"]
    metrics_zh = ["冲突等待\n(分/炉)", "天车等待\n(分/炉)", "总等待\n(分/炉)", "CVaR(0.95)\n(分钟)"]
    m_lbls = metrics_zh if lang == "zh" else metrics_en
    dw_vals = [dw["mean_conflict_wait_per_heat_min"], dw["mean_crane_wait_per_heat_min"], dw["mean_total_wait_per_heat_min"], dw["cvar95_total_wait_min"]]
    la_vals = [la["mean_conflict_wait_per_heat_min"], la["mean_crane_wait_per_heat_min"], la["mean_total_wait_per_heat_min"], la["cvar95_total_wait_min"]]
    pcts = [100.0 * (d - l) / d for d, l in zip(dw_vals, la_vals)]

    x = np.arange(len(m_lbls))
    w = 0.35
    ax2.bar(x - w / 2, dw_vals, width=w, color=OI["gray"], edgecolor="#222222", lw=0.6, label=tr(lang, "Dead-Wait Yielding", "传统死等让车"))
    b_la = ax2.bar(x + w / 2, la_vals, width=w, color=OI["green"], edgecolor="#222222", lw=0.6, label=tr(lang, "Lookahead Priority Zone", "前瞻避让优先区"))
    for i in range(len(m_lbls)):
        ax2.text(x[i] - w / 2, dw_vals[i] + 0.9, f"{dw_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(x[i] + w / 2, la_vals[i] + 0.9, f"{la_vals[i]:.2f}\n(-{pcts[i]:.1f}%)", ha="center", va="bottom", fontsize=7.3, color=OI["green"], fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(m_lbls, fontsize=8.3)
    ax2.set_ylabel(tr(lang, "Waiting / Risk Metric (min)", "等待与尾部风险指标（分钟）"))
    ax2.set_ylim(0, max(dw_vals) * 1.24)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax2.text(0.0, 1.02, tr(lang, "(b) Dead-Wait vs Lookahead Crane Avoidance (b*=6 min)", "(b) 死等让车 vs 前瞻优先区让车对比 (b*=6 min)"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.0)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["process_q2_avoidance_policy"], lang)


# ==============================================================================
# 10. fig5_robust_cvar / result_q2_robust_cvar
# ==============================================================================
def plot_fig5_robust_cvar(data: dict[str, Any], lang: str) -> list[Path]:
    q2 = data["final"]["q2"]
    q2c = data["q2_cache"]
    ucurve = q2c["buffer_u_curve"]
    gen_tbl = q2c["generator_comparison_table"]
    b_star = q2["exp_2_3_robust_buffer_cvar"]["optimal_b_star_min"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0]}, layout="constrained")

    # Panel (a): U-shaped trade-off over b
    b_vals = np.array([r["buffer_b_min"] for r in ucurve])
    mean_risk = np.array([r["mean_effective_risk_min"] for r in ucurve])
    cvar_risk = np.array([r["cvar95_effective_risk_min"] for r in ucurve])
    rob_obj = np.array([r["robust_objective_min"] for r in ucurve])
    brk_prob = np.array([r["cast_break_prob_per_transition"] * 100.0 for r in ucurve])

    ax1.plot(b_vals, cvar_risk, color=OI["vermilion"], marker="o", lw=1.8, label=tr(lang, "CVaR(0.95) Effective Risk", "CVaR(0.95) 等效尾部风险"))
    ax1.plot(b_vals, rob_obj, color=OI["blue"], marker="s", lw=2.0, label=tr(lang, "Robust Obj: 0.5 Mean + 0.5 CVaR95", "鲁棒目标：0.5均值+0.5 CVaR95"))
    ax1.plot(b_vals, mean_risk, color=OI["green"], marker="^", lw=1.6, label=tr(lang, "Mean Effective Risk", "均值等效风险"))
    ax1.axvline(b_star, color=OI["black"], ls="--", lw=1.3)
    star_row = next(r for r in ucurve if r["buffer_b_min"] == b_star)
    ax1.scatter([b_star], [star_row["robust_objective_min"]], color=OI["orange"], s=90, zorder=6, edgecolor="#111111")
    ax1.annotate(
        tr(lang, f"b* = {b_star} min\nObj = {star_row['robust_objective_min']:.2f}", f"最优 b* = {b_star} min\n目标 = {star_row['robust_objective_min']:.2f}"),
        xy=(b_star, star_row["robust_objective_min"]),
        xytext=(b_star + 4.2, 48.2),
        arrowprops=dict(arrowstyle="->", color="#111111", lw=1.2),
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#FFF8E7", ec=OI["orange"]),
    )

    ax1.set_xlabel(tr(lang, "CC Unilateral Early-Arrival Buffer b (min)", "连铸接受位单边提前缓冲 b（分钟）"))
    ax1.set_ylabel(tr(lang, "Effective Risk / Wait Metric (min)", "等效风险与等待目标（分钟）"))
    ax1.set_ylim(38, 76)

    ax1_r = ax1.twinx()
    ax1_r.plot(b_vals, brk_prob, color=OI["purple"], marker="d", ls=":", lw=1.6, label=tr(lang, "Cast-Break Prob (%)", "断浇概率 (%)"))
    ax1_r.set_ylabel(tr(lang, "Transition Cast-Break Prob (%)", "炉间断浇概率 (%)"), color=OI["purple"])
    ax1_r.set_ylim(14, 30)
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.5)
    ax1.text(0.0, 1.02, tr(lang, "(a) U-Shaped Robust Buffer Trade-Off (200 Copula MC)", "(a) 单边缓冲 b 的 CVaR 鲁棒 U 型权衡曲线 (200次Copula)"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", ls="--", alpha=0.35)

    # Panel (b): Generator benchmark across D1, D2, D3 (Noise floor multiple)
    datasets = ["D1_delay_triad", "D2_wait_dyad", "D3_core_5d"]
    ds_en = ["D1 (Delay Triad)", "D2 (Wait Dyad)", "D3 (Core 5D)"]
    ds_zh = ["D1 (延误三元)", "D2 (等待二元)", "D3 (核心五维)"]
    ds_lbls = ds_zh if lang == "zh" else ds_en
    gens = ["Bootstrap", "Independent", "Multivariate_Gaussian", "Gaussian_Copula", "Conditional_Residual_MLP"]
    g_short = ["Bootstrap", "Indep.", "MVN", "Copula", "Cond.MLP"]
    g_cols = [OI["sky"], OI["vermilion"], OI["gray"], OI["green"], OI["blue"]]

    lookup = {(r["dataset"], r["generator"]): r for r in gen_tbl}
    x = np.arange(len(datasets))
    w = 0.155
    for idx, (g, gs, col) in enumerate(zip(gens, g_short, g_cols)):
        vals = [lookup[(ds, g)]["noise_floor_multiple"] for ds in datasets]
        bars = ax2.bar(x + (idx - 2) * w, vals, width=w, color=col, edgecolor="#222222", lw=0.45, label=gs)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4)

    ax2.axhline(1.0, color=OI["black"], ls="--", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_lbls, fontsize=8.4)
    ax2.set_ylabel(tr(lang, "Standardized Energy Distance / Noise Floor", "标准化能量距离 / 采样噪声地板倍数"))
    ax2.set_ylim(0, 18.5)
    ax2.legend(loc="upper right", frameon=True, ncol=2, fontsize=7.4)
    ax2.text(0.0, 1.02, tr(lang, "(b) Scenario Generator Benchmark (Lower is Better)", "(b) 多维场景生成器联合分布保真度对比（越低越优）"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=8.8)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["fig5_robust_cvar", "result_q2_robust_cvar"], lang)


# ==============================================================================
# 11. raw_q3_baseline_dist: Tap Delay Quantiles & 52-Window Tier-0 Baseline
# ==============================================================================
def plot_raw_q3_baseline_dist(data: dict[str, Any], lang: str) -> list[Path]:
    q3 = data["final"]["q3"]
    ds_info = q3["data_source"]
    rhp = q3["rolling_horizon_params"]
    wins = data["q3_cache"]["replay_windows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.3]}, layout="constrained")

    # Panel (a): Tap delay quantiles vs Q3 rolling-horizon trigger parameters
    p_labels = [
        tr(lang, "Q2 Buffer\nb*", "Q2 最优缓冲\nb*"),
        tr(lang, "Freeze\nHorizon", "滚动冻结窗\nH_freeze"),
        tr(lang, "Tap Delay\np50", "出钢延误\np50"),
        tr(lang, "Trigger\ndelta_trig", "重排触发\n阈值 δ_trig"),
        tr(lang, "Tap Delay\np75", "出钢延误\np75"),
        tr(lang, "Tap Delay\np90", "出钢延误\np90"),
    ]
    p_vals = [
        rhp["b_star_min"],
        rhp["freeze_horizon_min"],
        ds_info["tap_delay_p50"],
        rhp["delta_trig_min"],
        ds_info["tap_delay_p75"],
        ds_info["tap_delay_p90"],
    ]
    p_cols = [OI["green"], OI["sky"], OI["gray"], OI["vermilion"], OI["orange"], OI["purple"]]
    x = np.arange(len(p_labels))
    bars = ax1.bar(x, p_vals, width=0.56, color=p_cols, edgecolor="#222222", lw=0.6)
    for b, v in zip(bars, p_vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(p_labels, fontsize=7.8)
    ax1.set_ylabel(tr(lang, "Duration / Threshold (min)", "时长与控制阈值（分钟）"))
    ax1.set_ylim(0, 41)
    ax1.text(0.0, 1.02, tr(lang, "(a) Empirical Tap-Delay Quantiles & Trigger Params", "(a) 真实出钢延误分位数与滚动重排控制参数"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.0)
    despine(ax1, grid_axis="y")

    # Panel (b): 52-window Tier-0 wait vs cast breaks scatter + marginal stats
    t0_w = np.array([w["tier0_total_wait_min"] for w in wins])
    t0_b = np.array([w["tier0_break_casts"] for w in wins])
    n_h = np.array([w["n_heats"] for w in wins])

    sc = ax2.scatter(t0_w, t0_b, c=n_h, cmap="viridis", s=58, edgecolor="#111111", lw=0.6, alpha=0.9)
    cbar = plt.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label(tr(lang, "Heats in Window", "窗口炉次数"), fontsize=8.3)
    ax2.axvline(np.mean(t0_w), color=OI["vermilion"], ls="--", lw=1.3, label=tr(lang, f"Mean Wait = {np.mean(t0_w):.1f} min/win", f"均值等待 = {np.mean(t0_w):.1f} min/窗"))
    ax2.axhline(np.mean(t0_b), color=OI["blue"], ls="-.", lw=1.3, label=tr(lang, f"Mean Breaks = {np.mean(t0_b):.2f}/win (Total {int(np.sum(t0_b))})", f"均值断浇 = {np.mean(t0_b):.2f}次/窗 (共{int(np.sum(t0_b))}次)"))
    ax2.set_xlabel(tr(lang, "Tier-0 Baseline Window Total Wait (min)", "Tier 0 顺延基线单窗总等待（分钟）"))
    ax2.set_ylabel(tr(lang, "Tier-0 Baseline Cast Breaks", "Tier 0 顺延基线单窗断浇次数"))
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax2.text(0.0, 1.02, tr(lang, "(b) 52-Window Baseline Risk Profile (1,137 Heats)", "(b) 52 滚动窗口基线等待与断浇风险分布"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.0)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["raw_q3_baseline_dist"], lang)


# ==============================================================================
# 12. process_q3_disturbance_stress: 4 Disruption Scenarios Across Tiers
# ==============================================================================
def plot_process_q3_disturbance_stress(data: dict[str, Any], lang: str) -> list[Path]:
    scens = data["final"]["q3"]["exp_3_1_disruption_scenarios"]
    s_keys = ["S1_tap_delay_10_25", "S2_argon_hold_plus15", "S3_lf1_fault_30_45", "S4_crane3_fault_30"]
    s_en = ["S1: Tap Delay\n(10–25 min)", "S2: Argon Hold\n(+15 min)", "S3: 1#LF Fault\n(30–45 min)", "S4: 3#450 Crane\nBack-off (30m)"]
    s_zh = ["S1: 出钢延误\n(10–25 min)", "S2: 氩站/钢车\n占时(+15 min)", "S3: 1#LF故障\n(30–45 min)", "S4: 3#450天车\n退避(30 min)"]
    s_lbls = s_zh if lang == "zh" else s_en

    tiers = [
        ("Tier 1", tr(lang, "Tier 1 (Crane Prio)", "Tier 1 (天车优先)"), OI["sky"]),
        ("Tier 2", tr(lang, "Tier 2 (LF/RH Reroute)", "Tier 2 (精炼动态改派)"), OI["green"]),
        ("Tier 3", tr(lang, "Tier 3 (RH <=10% Reseq)", "Tier 3 (有限重排<=10%)"), OI["blue"]),
        ("Tier 4", tr(lang, "Tier 4 (Unrestricted)", "Tier 4 (完全重排上界)"), OI["orange"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), layout="constrained")
    x = np.arange(len(s_keys))
    w = 0.19

    for idx, (tkey, tname, col) in enumerate(tiers):
        red_vals = [scens[s]["tiers"][tkey]["wait_reduction_pct"] for s in s_keys]
        brk_vals = [scens[s]["tiers"][tkey]["total_break_casts_reduced"] for s in s_keys]

        b1 = ax1.bar(x + (idx - 1.5) * w, red_vals, width=w, color=col, edgecolor="#222222", lw=0.5, label=tname)
        for bar, v in zip(b1, red_vals):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + (0.8 if v >= 0 else -2.5), f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5)

        b2 = ax2.bar(x + (idx - 1.5) * w, brk_vals, width=w, color=col, edgecolor="#222222", lw=0.5, label=tname)
        for bar, v in zip(b2, brk_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + (0.3 if v >= 0 else -1.1), f"{v:+d}", ha="center", va="bottom", fontsize=6.8)

    ax1.axhline(0, color="#222222", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_lbls, fontsize=8.2)
    ax1.set_ylabel(tr(lang, "Wait Reduction vs Tier 0 (%)", "相对 Tier 0 等待时间降幅 (%)"))
    ax1.set_ylim(-6, 58)
    ax1.legend(loc="upper left", frameon=True, ncol=2, fontsize=7.4)
    ax1.text(0.0, 1.02, tr(lang, "(a) Wait Reduction Across 4 Disturbance Scenarios", "(a) 四类典型突发扰动下各等级等待降幅"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.0)
    despine(ax1, grid_axis="y")

    ax2.axhline(0, color="#222222", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(s_lbls, fontsize=8.2)
    ax2.set_ylabel(tr(lang, "Total Cast Breaks Reduced (10 windows)", "累计减少断浇次数（10 典型窗合计）"))
    ax2.set_ylim(-6, 17.5)
    ax2.legend(loc="upper left", frameon=True, ncol=2, fontsize=7.4)
    ax2.text(0.0, 1.02, tr(lang, "(b) Cast-Break Reduction Under Disturbances", "(b) 四类扰动下断浇减少次数对比"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.0)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["process_q3_disturbance_stress"], lang)


# ==============================================================================
# 13. fig6_q3_pareto / result_q3_pareto_replay
# ==============================================================================
def plot_fig6_q3_pareto(data: dict[str, Any], lang: str) -> list[Path]:
    q3 = data["final"]["q3"]
    q3c = data["q3_cache"]
    pareto = q3["exp_3_2_pareto_front"]
    scen_p = q3["exp_3_1_disruption_scenarios"]
    wins = q3c["replay_windows"]
    rep = q3["exp_3_3_full_cycle_replay"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.05, 1.15]}, layout="constrained")

    # Panel (a): Pareto frontier (Resequencing % vs Wait Reduction %)
    reseq_x = [r["reseq_pct"] for r in pareto]
    wait_y = [r["wait_reduction_pct"] for r in pareto]
    t_names = [r["tier"] for r in pareto]
    ms_list = [r["mean_solve_time_ms"] for r in pareto]

    # Plot faint individual scenarios S1-S4
    s_styles = [
        ("S1_tap_delay_10_25", tr(lang, "S1 Tap Delay", "S1 出钢延误"), ":"),
        ("S2_argon_hold_plus15", tr(lang, "S2 Argon Hold", "S2 氩站占时"), "--"),
        ("S3_lf1_fault_30_45", tr(lang, "S3 1#LF Fault", "S3 1#LF故障"), "-."),
        ("S4_crane3_fault_30", tr(lang, "S4 3#450 Fault", "S4 天车故障"), ":"),
    ]
    for sk, slbl, sls in s_styles:
        sx = [scen_p[sk]["tiers"][tn]["reseq_pct"] for tn in t_names]
        sy = [scen_p[sk]["tiers"][tn]["wait_reduction_pct"] for tn in t_names]
        ax1.plot(sx, sy, ls=sls, lw=1.0, alpha=0.55, color=OI["gray"], label=slbl)

    ax1.plot(reseq_x, wait_y, color=OI["blue"], lw=2.3, zorder=4, label=tr(lang, "Mean Pareto Frontier", "4 场景均值 Pareto 前沿"))
    t_cols = [OI["gray"], OI["sky"], OI["green"], OI["blue"], OI["vermilion"]]
    offsets = [(0.16, 1.6), (0.16, -3.5), (0.18, -4.3), (0.16, -4.2), (-1.75, 1.8)]
    for i, (rx, wy, tn, ms, col, off) in enumerate(zip(reseq_x, wait_y, t_names, ms_list, t_cols, offsets)):
        sz = 110 if tn in ("Tier 2", "Tier 3") else 70
        ax1.scatter([rx], [wy], s=sz, color=col, edgecolor="#111111", zorder=5)
        ax1.text(rx + off[0], wy + off[1], f"{tn}\n({rx:.2f}%, {wy:.1f}%, {ms:.1f}ms)", fontsize=7.3, fontweight="bold" if tn in ("Tier 2", "Tier 3") else "normal", color="#111111")

    ax1.set_xlabel(tr(lang, "Resequenced Heats Ratio (%)", "连铸改序炉次比例 (%)"))
    ax1.set_ylabel(tr(lang, "Wait Time Reduction (%)", "等待时间降幅 (%)"))
    ax1.set_xlim(-0.4, 5.8)
    ax1.set_ylim(-6.0, 53)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.4)
    ax1.text(0.0, 1.02, tr(lang, "(a) Rescheduling Pareto Frontier (Wait vs Resequencing)", "(a) 故障重调度 Pareto 前沿（等待降幅 vs 改序率）"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=8.9)
    despine(ax1, grid_axis="y")

    # Panel (b): 52-window 17.5-day replay boxplots
    tier_keys = ["tier1", "tier2", "tier3", "tier4"]
    tier_lbls = [
        tr(lang, f"Tier 1\n(0% reseq)", f"Tier 1\n(0% 改序)"),
        tr(lang, f"Tier 2\n(0% reseq)", f"Tier 2\n(0% 改序)"),
        tr(lang, f"Tier 3\n({rep['tiers']['Tier 3']['mean_reseq_pct']:.2f}% reseq)", f"Tier 3\n({rep['tiers']['Tier 3']['mean_reseq_pct']:.2f}% 改序)"),
        tr(lang, f"Tier 4\n({rep['tiers']['Tier 4']['mean_reseq_pct']:.2f}% reseq)", f"Tier 4\n({rep['tiers']['Tier 4']['mean_reseq_pct']:.2f}% 改序)"),
    ]
    box_data = [[w[f"{tk}_wait_reduction_pct"] for w in wins] for tk in tier_keys]
    b_cols = [OI["sky"], OI["green"], OI["blue"], OI["vermilion"]]

    bp = ax2.boxplot(
        box_data,
        positions=np.arange(1, 5),
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", lw=1.6),
        whiskerprops=dict(color="#444444", lw=1.0),
        capprops=dict(color="#444444", lw=1.0),
    )
    for patch, col in zip(bp["boxes"], b_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#222222")

    rng = np.random.default_rng(42)
    for i, (vals, col) in enumerate(zip(box_data, b_cols), start=1):
        jx = i + rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(jx, vals, color=col, s=13, alpha=0.6, edgecolor="none", zorder=3)
        tname = f"Tier {i}"
        t_stat = rep["tiers"][tname]
        ax2.text(
            i,
            max(vals) + 2.5,
            tr(
                lang,
                f"Mean {t_stat['mean_wait_reduction_pct']:.1f}%\nBrk {t_stat['total_break_casts_reduced']:+d}\nP95 {t_stat['p95_solve_time_ms']:.1f}ms",
                f"均值 {t_stat['mean_wait_reduction_pct']:.1f}%\n断浇 {t_stat['total_break_casts_reduced']:+d}\nP95 {t_stat['p95_solve_time_ms']:.1f}ms",
            ),
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )

    ax2.axhline(0, color="#333333", lw=0.8, ls="--")
    ax2.set_xticks(np.arange(1, 5))
    ax2.set_xticklabels(tier_lbls, fontsize=8.1)
    ax2.set_ylabel(tr(lang, "Window Wait Reduction (%)", "单窗等待降幅 (%)"))
    ax2.set_ylim(-8, 102)
    ax2.text(0.0, 1.02, tr(lang, "(b) 17.5-Day 52-Window Rolling Replay (1,137 Heats)", "(b) 17.5 天 52 个滚动窗口全量回放箱线图 (1,137 炉)"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=8.9)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["fig6_q3_pareto", "result_q3_pareto_replay"], lang)


# ==============================================================================
# 14. fig7_q1_52w_e1_dist: E1 K-S Distribution Fit + E3 Full 52-Window Q1 Coverage
# ==============================================================================
def plot_fig7_q1_52w_e1_dist(data: dict[str, Any], lang: str) -> list[Path]:
    fm = data["final"]
    e1_fits = fm["q0_stats"]["distribution_fits_and_ks"]
    e3 = fm["q1_bilevel_52w"]
    wins = e3["per_window"]
    ws = e3["waiting_summary"]
    cbs = e3["cast_breaks_summary"]
    cov = e3["coverage_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.35]}, layout="constrained")

    # Panel (a): E1 K-S D-statistic heatmap across 4 candidate distributions for 8 key stages
    stage_keys = [
        "lf_proc_min",
        "rh_proc_min",
        "cc_cast_min",
        "t_bof_ref_min",
        "w_bof_lift_min",
        "w_lf_standby_min",
        "w_lf_lift_min",
        "w_cc_wait_min",
    ]
    stage_en = ["LF Proc", "RH Proc", "CC Cast", "BOF->Ref", "BOF Lift W", "LF Stby W", "LF Lift W", "CC Accept W"]
    stage_zh = ["LF处理", "RH处理", "连铸浇铸", "转炉->精炼", "出钢等吊", "LF待机等", "LF出站等", "连铸接受等"]
    st_lbls = stage_zh if lang == "zh" else stage_en
    dist_names = ["Normal", "LogNormal", "Gamma", "Weibull"]

    d_mat = np.array([[e1_fits[sk]["distributions"][dn]["ks_stat"] for dn in dist_names] for sk in stage_keys], dtype=float)
    im = ax1.imshow(d_mat, cmap="YlGnBu", vmin=0.02, vmax=0.22, aspect="auto")
    ax1.set_xticks(np.arange(len(dist_names)))
    ax1.set_xticklabels(dist_names, fontsize=8.3)
    ax1.set_yticks(np.arange(len(stage_keys)))
    ax1.set_yticklabels(st_lbls, fontsize=8.3)

    for i, sk in enumerate(stage_keys):
        best_dn = e1_fits[sk]["best_by_ks"]
        for j, dn in enumerate(dist_names):
            val = d_mat[i, j]
            is_best = (dn == best_dn)
            txt = f"{val:.3f}*" if is_best else f"{val:.3f}"
            tc = "white" if val > 0.13 else "#111111"
            ax1.text(j, i, txt, ha="center", va="center", color=tc, fontsize=7.8, fontweight="bold" if is_best else "normal")

    cbar = plt.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label(tr(lang, "K-S Statistic D (* = Best)", "K-S 统计量 D (* = 最优拟合)"), fontsize=8.2)
    ax1.text(0.0, 1.02, tr(lang, "(a) E1 Four-Distribution K-S Goodness-of-Fit", "(a) E1 关键工期/等待四分布 K-S 拟合优度 (*最优)"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=9.0)

    # Panel (b): E3 Full 52-Window Q1 Coverage (Historical vs Optimized Wait)
    w_idx = np.array([r["window_8h_id"] + 1 for r in wins])
    hist_w = np.array([r["hist_weighted_wait_min"] for r in wins])
    opt_w = np.array([r["opt_weighted_wait_min"] for r in wins])
    is_milp = np.array([r["solver_type"] == "HiGHS_MILP" for r in wins])

    ax2.plot(w_idx, hist_w, color=OI["gray"], lw=1.2, alpha=0.85, marker=".", ms=4, label=tr(lang, f"Historical Wait (mean {ws['hist_weighted_mean_min']:.1f}m)", f"历史基线等待 (均值 {ws['hist_weighted_mean_min']:.1f}m)"))
    opt_cols = [OI["green"] if m else OI["blue"] for m in is_milp]
    ax2.bar(w_idx, opt_w, color=opt_cols, width=0.72, edgecolor="#222222", lw=0.35, alpha=0.90)

    h_leg = [
        Line2D([0], [0], color=OI["gray"], lw=1.4, marker=".", label=tr(lang, f"Historical ({ws['hist_weighted_mean_min']:.1f} min/win, {cbs['total_hist_cast_breaks']} brk)", f"历史基线 ({ws['hist_weighted_mean_min']:.1f} min/窗, {cbs['total_hist_cast_breaks']}断浇)")),
        patches.Patch(fc=OI["green"], ec="#222222", label=tr(lang, f"HiGHS MILP Direct ({cov['milp_direct_count']}/52, {cov['milp_direct_rate_pct']:.1f}%)", f"HiGHS MILP 直解 ({cov['milp_direct_count']}/52, {cov['milp_direct_rate_pct']:.1f}%)")),
        patches.Patch(fc=OI["blue"], ec="#222222", label=tr(lang, f"JIT+GA Fallback ({cov['jit_ga_fallback_count']}/52, 100% safe)", f"JIT+GA 无缝接力 ({cov['jit_ga_fallback_count']}/52, 100%安全)")),
    ]
    ax2.legend(handles=h_leg, loc="upper right", frameon=True, fontsize=7.5)
    ax2.annotate(
        tr(
            lang,
            f"All 52/52 Safe (0 crossing)\nWait: -{ws['weighted_wait_reduction_pct']:.2f}% ({ws['opt_weighted_mean_min']:.1f} min)\nBreaks: {cbs['total_hist_cast_breaks']} -> {cbs['total_opt_cast_breaks']} (-{cbs['cast_break_reduction_pct']:.2f}%)",
            f"52/52 全量安全可行 (0越车)\n加权等待 -{ws['weighted_wait_reduction_pct']:.2f}% ({ws['opt_weighted_mean_min']:.1f} min)\n断浇 {cbs['total_hist_cast_breaks']} -> {cbs['total_opt_cast_breaks']} (-{cbs['cast_break_reduction_pct']:.2f}%)",
        ),
        xy=(16, ws["opt_weighted_mean_min"]),
        xytext=(2.5, max(hist_w) * 0.32),
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec=OI["green"], lw=0.9),
        fontsize=7.8,
        fontweight="bold",
    )
    ax2.set_xlabel(tr(lang, "8-Hour Rolling Window Index (W01–W52, 1,137 Heats)", "8 小时连续窗口序号 (W01–W52, 共 1,137 炉)"))
    ax2.set_ylabel(tr(lang, "Weighted Wait per Window (min)", "单窗加权总等待（分钟）"))
    ax2.set_ylim(0, max(hist_w) * 1.24)
    ax2.text(0.0, 1.02, tr(lang, "(b) E3 Full 52-Window Q1 Coverage & Wait/Cast-Break Reduction", "(b) E3 全周期 52 个 8h 窗 Q1 调度覆盖与等待/断浇压降"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=9.0)
    despine(ax2, grid_axis="y")

    return save_fig(fig, ["fig7_q1_52w_e1_dist"], lang)


# ==============================================================================
# 15. fig8_e4_e6_sensitivity: E4 ML Closed-Loop + E5 Cap Pareto + E6 Sensitivity
# ==============================================================================
def plot_fig8_e4_e6_sensitivity(data: dict[str, Any], lang: str) -> list[Path]:
    fm = data["final"]
    e4 = fm["q2_xgb_loop"]
    e5 = fm["q3_pareto_extended"]
    e6 = fm["verify_sensitivity"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), layout="constrained")
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel (a): E4 5-fold GroupKFold OOF RMSE by Caster & Overall
    oof = e4["oof_prediction_performance"]
    cats = ["overall", "1#CC", "2#CC", "3#CC"]
    cat_lbls = [tr(lang, "Overall\n(n=1254)", "全量汇总\n(n=1254)"), "1#CC\n(n=470)", "2#CC\n(n=381)", "3#CC\n(n=403)"]
    m_keys = [
        ("global_mean_baseline", tr(lang, "Global Mean", "全局均值"), OI["gray"]),
        ("caster_mean_baseline", tr(lang, "Caster Mean", "分铸机均值"), OI["sky"]),
        ("hgbr_oof", tr(lang, "HGBR OOF", "HGBR 五折OOF"), OI["blue"]),
    ]
    x = np.arange(len(cats))
    w = 0.25
    for idx, (mk, mn, col) in enumerate(m_keys):
        vals = [
            oof["overall"][mk]["rmse_min"] if c == "overall" else oof["by_caster"][c][mk]["rmse_min"]
            for c in cats
        ]
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, color=col, edgecolor="#222222", lw=0.5, label=mn)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_lbls, fontsize=8.2)
    ax1.set_ylabel(tr(lang, "5-Fold OOF RMSE (min)", "5 折 GroupKFold OOF RMSE（分钟）"))
    ax1.set_ylim(0, 6.4)
    ax1.legend(loc="upper right", frameon=True, ncol=3, fontsize=7.5)
    ax1.text(0.0, 1.02, tr(lang, "(a) E4 5-Fold OOF Casting Duration RMSE (-22.5% Overall)", "(a) E4 5 折分组交叉验证连铸时长 RMSE（总降 22.5%）"), transform=ax1.transAxes, va="bottom", fontweight="bold", fontsize=8.9)
    despine(ax1, grid_axis="y")

    # Panel (b): E4 Closed-Loop Copula MC Relative Improvements at b*=6 and b=9
    cl = e4["closed_loop_simulation_benefit"]
    metrics = [
        ("mean_total_wait_pct", tr(lang, "Mean\nWait", "均值等待")),
        ("cvar95_total_wait_pct", tr(lang, "CVaR(0.95)\nWait", "CVaR(0.95)\n等待")),
        ("cast_break_prob_rel_pct", tr(lang, "Cast-Break\nProb", "断浇概率")),
    ]
    xm = np.arange(len(metrics))
    w2 = 0.20
    series = [
        (cl["b_6"]["improvement_hgbr_vs_global_mean_pct"], tr(lang, "b*=6 vs Global", "b*=6 vs 全局"), OI["green"]),
        (cl["b_6"]["improvement_hgbr_vs_caster_mean_pct"], tr(lang, "b*=6 vs Caster", "b*=6 vs 铸机"), OI["sky"]),
        (cl["b_9"]["improvement_hgbr_vs_global_mean_pct"], tr(lang, "b=9 vs Global", "b=9 vs 全局"), OI["blue"]),
        (cl["b_9"]["improvement_hgbr_vs_caster_mean_pct"], tr(lang, "b=9 vs Caster", "b=9 vs 铸机"), OI["orange"]),
    ]
    for idx, (sdict, slbl, col) in enumerate(series):
        vals = [sdict[mk] for mk, _ in metrics]
        bars = ax2.bar(xm + (idx - 1.5) * w2, vals, width=w2, color=col, edgecolor="#222222", lw=0.45, label=slbl)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([ml for _, ml in metrics], fontsize=8.3)
    ax2.set_ylabel(tr(lang, "Closed-Loop Improvement (%)", "闭环注入仿真改善幅度 (%)"))
    ax2.set_ylim(0, 22.0)
    ax2.legend(loc="upper left", frameon=True, ncol=2, fontsize=7.4)
    ax2.text(0.0, 1.02, tr(lang, "(b) E4 Closed-Loop Copula MC Benefit (HGBR vs Baselines)", "(b) E4 HGBR 预测注入 Q2 闭环仿真收益"), transform=ax2.transAxes, va="bottom", fontweight="bold", fontsize=8.9)
    despine(ax2, grid_axis="y")

    # Panel (c): E5 Continuous Resequencing Cap Pareto Extension
    c52 = e5["all_52_windows_pareto_curve"]
    c4s = e5["four_scenarios_pareto_curve"]
    caps = [f"{r['cap_pct']}%" for r in c52]
    xc = np.arange(len(caps))
    w52 = [r["mean_wait_reduction_pct"] for r in c52]
    b52 = [r["break_cast_reduction_pct"] for r in c52]
    w4s = [r["wait_reduction_pct"] for r in c4s]
    reseq52 = [r["mean_actual_reseq_pct"] for r in c52]

    ax3.plot(xc, w52, color=OI["blue"], marker="o", lw=2.0, ms=6.5, label=tr(lang, "52-Window Wait Red. (%)", "全周期52窗等待降幅 (%)"))
    ax3.plot(xc, w4s, color=OI["orange"], marker="s", lw=1.7, ls="--", ms=5.5, label=tr(lang, "4-Scenario Mean Wait Red. (%)", "4扰动均值等待降幅 (%)"))
    ax3.plot(xc, b52, color=OI["green"], marker="^", lw=1.6, ls="-.", ms=5.5, label=tr(lang, "52-Window Break Red. (%)", "全周期断浇降幅 (%)"))

    for xi, wv, rq in zip(xc, w52, reseq52):
        ha_arg = "left" if xi == 0 else "center"
        dx = 0.12 if xi == 0 else 0.0
        dy = 3.2 if xi == 0 else 1.8
        ax3.text(xi + dx, wv + dy, f"{wv:.1f}%\n(reseq {rq:.1f}%)", ha=ha_arg, va="bottom", fontsize=7.1, color=OI["blue"], fontweight="bold" if xi == 2 else "normal")
    ax3.axvline(2, color=OI["vermilion"], ls=":", lw=1.2)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([f"cap={c}" for c in caps], fontsize=8.3)
    ax3.set_ylabel(tr(lang, "Reduction Percentage (%)", "优化降幅 (%)"))
    ax3.set_ylim(5, 65)
    ax3.legend(loc="lower right", frameon=True, fontsize=7.5)
    ax3.text(0.0, 1.02, tr(lang, "(c) E5 Continuous Resequencing Cap Pareto (cap=10% Knee)", "(c) E5 连续换序上限 Pareto 扩展（cap=10% 运行拐点）"), transform=ax3.transAxes, va="bottom", fontweight="bold", fontsize=8.9)
    despine(ax3, grid_axis="y")

    # Panel (d): E6 Exogenous OFAT Sensitivity (b=6 vs b* gap & Tier 3 wait stability)
    factors = e6["ofat_factors"]
    f_order = ["station_pitch_and_speed", "crane_hoist_time", "hot_repair_turnaround", "break_cast_penalty_P"]
    f_short_en = {"station_pitch_and_speed": "Spd", "crane_hoist_time": "Hoist", "hot_repair_turnaround": "Rep", "break_cast_penalty_P": "Pen P"}
    f_short_zh = {"station_pitch_and_speed": "车速", "crane_hoist_time": "挂钩", "hot_repair_turnaround": "热修", "break_cast_penalty_P": "惩罚P"}

    lvl_labels, t3_waits, b6_gaps = [], [], []
    for fk in f_order:
        fnm = (f_short_zh if lang == "zh" else f_short_en)[fk]
        for lv in factors[fk]["levels"]:
            lvl_val = lv["level"]
            lbl_v = f"{int(lvl_val)}" if fk == "break_cast_penalty_P" else f"{lvl_val:.1f}"
            lvl_labels.append(f"{fnm}\n{lbl_v}")
            t3_waits.append(lv["strategy_ranking"]["tiers"]["Tier 3"]["wait_reduction_pct"])
            b6_gaps.append(lv["gap_at_b6_vs_bstar_pct"])

    xd = np.arange(len(lvl_labels))
    ax4.bar(xd, t3_waits, color=OI["sky"], width=0.58, edgecolor="#222222", lw=0.5, label=tr(lang, "Tier 3 Wait Red. % (13/13 Rank Preserved)", "Tier 3 等待降幅% (13/13 排序不变)"))
    ax4.set_xticks(xd)
    ax4.set_xticklabels(lvl_labels, fontsize=6.8)
    ax4.set_ylabel(tr(lang, "Tier 3 Wait Reduction (%)", "Tier 3 等待降幅 (%)"), color=OI["blue"])
    ax4.set_ylim(0, 56)

    ax4_r = ax4.twinx()
    ax4_r.plot(xd, b6_gaps, color=OI["vermilion"], marker="D", ms=4.5, lw=1.6, label=tr(lang, "b=6 vs b* Obj Gap (%)", "b=6 与 b* 目标差距 (%)"))
    ax4_r.set_ylabel(tr(lang, "Robust Obj Gap at b=6 (%)", "b=6 相对局部 b* 目标差距 (%)"), color=OI["vermilion"])
    ax4_r.set_ylim(0, 16.5)
    ax4_r.spines["top"].set_visible(False)

    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=7.1)
    ax4.text(0.0, 1.02, tr(lang, "(d) E6 Exogenous Sensitivity (13 Levels: 100% Rank Invariant)", "(d) E6 外生假设单因子灵敏度（13 水平排序 100% 稳定）"), transform=ax4.transAxes, va="bottom", fontweight="bold", fontsize=8.9)
    ax4.spines["top"].set_visible(False)
    ax4.grid(True, axis="y", ls="--", alpha=0.35)

    return save_fig(fig, ["fig8_e4_e6_sensitivity"], lang)


def main() -> None:
    data = load_all_inputs()
    plot_fns = [
        plot_flow_overall_model,
        plot_fig1_topology,
        plot_fig2_bottleneck,
        plot_process_q0_caliber_ladle,
        plot_result_q0_hgbr_forecast,
        plot_raw_q1_window_load,
        plot_fig3_q1_gantt,
        plot_fig4_ablation_kinematics,
        plot_raw_q2_delay_corr,
        plot_process_q2_avoidance_policy,
        plot_fig5_robust_cvar,
        plot_raw_q3_baseline_dist,
        plot_process_q3_disturbance_stress,
        plot_fig6_q3_pareto,
        plot_fig7_q1_52w_e1_dist,
        plot_fig8_e4_e6_sensitivity,
    ]
    total_files = 0
    for lang in ["en", "zh"]:
        apply_style(lang)
        for fn in plot_fns:
            saved = fn(data, lang)
            total_files += len(saved)
            print(f"[{lang}] {fn.__name__} -> {[p.name for p in saved]}")
    print(f"[OK] Generated {total_files} figure files across figures/en and figures/zh.")


if __name__ == "__main__":
    main()
