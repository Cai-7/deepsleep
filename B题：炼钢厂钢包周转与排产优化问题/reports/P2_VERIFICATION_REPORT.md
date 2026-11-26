# P2 终检与质量验收报告（B 题：炼钢厂钢包周转与排产优化问题 — 含 E1–E7 完整扩展）

## 结论
**PASS** — 全部 4 大 P2 质量门禁（唯一真相口径一致性、物理与可行性硬约束、XiaoMa/MMA/K-Dense 三格式图表配额与视觉规范、独立复现命令与哈希清单）均已严格通过（`overall_p2_pass: true`，退出码 `0`）。

---

## 门禁检查总览

| 门禁检查项 | 验收状态 | 核心核验指标与证据 |
| :--- | :---: | :--- |
| **1. 唯一真相口径核对** | **PASS** | `work/final_metrics.json`（241,226 bytes）与 `q0/q1/q2/q3_metrics.json` 及新增 `q0_stats`（E1）、`q1_bilevel_52w`（E3 升级版：33/52 HiGHS 直解、51/52 零断浇）、`q2_xgb_loop`（E4）、`q3_pareto_extended`（E5）、`verify_sensitivity`（E6）100% 一致，0 NaN/Inf；`reports/RESULTS_REPORT.md` 9 大标准章节及全量 E1–E6 数值与唯一真相文件零冲突 |
| **2. 物理与可行性硬约束核验** | **PASS** | 独立校验 `W43`（`q1_schedule_cache.json`，19 炉 / 61 任务 / 1,235 轨迹点）与 `W18`（`gantt_W18.json`，22 炉 / 67 任务 / 1,111 轨迹点）：0 工艺逆序、0 温降超限（≤190 min）、0 机台重叠、0 同天车重叠、0 越车（`4#450 <= 3#450 <= 5#450`）；E3 全周期 52 窗 100% 安全可行（0 越车/0 重叠/0 逆序，注：`W18` 中 `6C0742` 因上游清洗缺失中间炉 `26AD6654` 致 `26AD6653` 与 `26AD6655` 非相邻，其真实连续衔接段 `feasibility_report.cast_breaks=0`） |
| **3. 三格式图表配额与视觉规范** | **PASS** | `figures/en/` 与 `figures/zh/` 共 **126 个非空图件**（各 21 PDF + 21 SVG + 21 ≥300 dpi PNG，含 `fig7_q1_52w_e1_dist` 与 `fig8_e4_e6_sensitivity`）；`code/plot_all.py` AST 扫描 0 处 `suptitle`/`set_title`；XiaoMa 配额满足（`raw/process/result` 每子问题均 ≥1，去重逻辑图 16 ≥ 10，含 `flow_overall_model`） |
| **4. 独立复现命令与清单生成** | **PASS** | 独立运行 `D:\anaconda3\python.exe code/merge_metrics.py`、`code/plot_all.py` 与 `code/verify_p2.py` 均退出码 `0`；刷新 `results/复现清单.json`（含随机种子 `42`、全部输入/代码/输出/报告 SHA256、Python 3.13.9 与库版本、完整 11 步复现命令） |

---

## 终检发现与闭环修复记录

1. **Q1 初审口径时序漂移（已修复并复验通过）**：首轮只读审计捕获 `work/final_metrics.json`（19:06:19）早于 `work/q1_metrics.json`（19:07:00）导致的 `exp_1_4_empty_return` 与 `RESULTS_REPORT.md` L114 漂移，经 `@viz-builder`（#38→#39）同步重跑与修正后零差异通过。
2. **E7 扩展核验要点**：
   - `work/final_metrics.json` 完整覆盖 9 大数据块（`q0`–`q3` + `q0_stats`, `q1_bilevel_52w`, `q2_xgb_loop`, `q3_pareto_extended`, `verify_sensitivity`），`merge_metrics.py` 19 项跨模块校验全绿；
   - `W18` 甘特缓存（`gantt_W18.json`）1,111 点天车轨迹严格满足 `4#450 <= 3#450 <= 5#450` 零交叉，E3 全周期 52 窗（1,137 炉）`total_crane_crossings = 0`、`total_machine_overlaps = 0`、`total_seq_violations = 0`、`all_52_safe = true`。

---

## 独立复现与产出清单核验

- 独立执行命令及结果：
  - `D:\anaconda3\python.exe code/merge_metrics.py` → Exit Code `0`（19/19 校验通过，写入 `work/final_metrics.json` 241,226 bytes）
  - `D:\anaconda3\python.exe code/plot_all.py` → Exit Code `0`（生成 `figures/en` 与 `figures/zh` 共 126 个 `.pdf`/`.svg`/`.png` 图件）
  - `D:\anaconda3\python.exe code/verify_p2.py` → Exit Code `0`（`overall_p2_pass: true`）
- 视觉人工读图核验：已直接检查 `zh/flow_overall_model.png`、`zh/fig1_topology.png`、`zh/fig2_bottleneck.png`、`zh/fig3_q1_gantt.png`、`en/fig3_q1_gantt.png`、`en/fig4_ablation_kinematics.png`、`zh/fig5_robust_cvar.png`、`zh/fig6_q3_pareto.png`、`zh/fig7_q1_52w_e1_dist.png`、`zh/fig8_e4_e6_sensitivity.png`，确认 Okabe-Ito 色板一致、无大标题、中英文无缺字遮挡。
- 已刷新 [复现清单.json](file:///D:/大学/美赛/2027年电子科大美赛模拟赛竞赛题目/竞赛题目/B题：炼钢厂钢包周转与排产优化问题/results/复现清单.json) 与 [RESULTS_REPORT.md](file:///D:/大学/美赛/2027年电子科大美赛模拟赛竞赛题目/竞赛题目/B题：炼钢厂钢包周转与排产优化问题/reports/RESULTS_REPORT.md) 完成全部验收。
