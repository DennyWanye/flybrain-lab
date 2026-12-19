# 第六轮纯离线对照实验 · 复现说明

全程纯离线运行。零新增费用，不训练神经网络，不连接真实无人机，不改动 `main` 分支，不向公共仓库推送。基于第五轮冻结分支 `exp/fly-jepa-round5`（提交 `5dd6372`），在独立分支 `exp/fly-jepa-round6` 新增 `r6_*.py` 模块，不修改前五轮原始核心脚本。

## 三组正交对照实验与严格隔离随机种子

全部第六轮场景生成器索引自 `3000000` 起，实际场景键号严格 `> 4,700,000`（前五轮最大键号为 `4,552,599`），且开发集（`dev`）、试跑（`smoke`）与全量正式对照（`full`）三者严格互斥（由 `r6_scenes.verify_disjoint()` 与 `r6_report.py` 双重硬校验）：

1. **R6-1（去通道几何先验通用多步推演横穿对照）**：
   - 120 场标准相位横穿（`std`）+ 120 场均匀随机相位横穿（`randphase`）+ 60 场破先验泛化横穿（`shifted`：变障碍半宽 `0.06..0.14m`、变振幅 `0.62..1.00m`、变中心 `x ∈ [0.44, 1.08]`、变速度、均匀随机相位）。
   - 每场 8 组（`G0, G_WM5, G_GWM` 各 1 种子 + `B0, B_WM5, B_GWM, D_WM5, D_GWM` 各 3 种子，合计每场 18 局），共 **5,400 局**。
2. **R6-2（通用多步推演与未知房间搜索 M1+M2+M3 融合攻关与消融）**：
   - 120 间全新未知静态遮挡房间（三种隔断均分）。
   - 每间 10 组（`G_M123, G_GeoOnly, G_GeoGuard, G_GWM, B_M123, B_GeoOnly, B_GWM, D_M123, D_GeoOnly, D_GWM`），共 **2,640 局**。
3. **R6-3（终极混合压力测试：未知静态遮挡房间 + 隐藏标记 + 动态巡逻障碍 `kind=5`）**：
   - 60 间全新混合房间（三种隔断均分，去除与巡逻障碍重叠的侧方家具块以保证物理可通）。
   - 每间 7 组（`G_M123, G_WM5, G_GWM, B_M123, B_WM5, B_GWM, D_GWM`），共 **900 局**。

全量正式对照合计 **8,940 局**（R6-1 5,400 + R6-2 2,640 + R6-3 900；另含 10 场试跑 **910 局**），**100% 全部**经 `r6_audit.audit_r6` 按离散动作与因果在线标记观测独立重建全部 120 Hz 物理帧（位置与偏航重建误差 `< 1e-7`）。

## 复现命令

```sh
export R="/Users/taiwan/PROJECTS/证据/T099-果蝇大脑/plans/果蝇-JEPA-低速模拟/run"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$R/deps:."
PY="/Users/taiwan/.venvs/demucs/bin/python"

# 1. 10 场试跑（910 局，全量 120 Hz 零偏差重建审计）
"$PY" -m flydrone.jepa_eval.r6_run_e1 smoke
"$PY" -m flydrone.jepa_eval.r6_run_e2 smoke
"$PY" -m flydrone.jepa_eval.r6_run_e3 smoke
"$PY" -m flydrone.jepa_eval.r6_report smoke

# 2. 全量正式对照（8,940 局，6 路并行，100% 120 Hz 零偏差重建审计）
for o in 0 1 2 3 4 5; do "$PY" -m flydrone.jepa_eval.r6_run_e1 full "$o" 6 & done; wait
for o in 0 1 2 3 4 5; do "$PY" -m flydrone.jepa_eval.r6_run_e2 full "$o" 6 & done; wait
for o in 0 1 2 3 4 5; do "$PY" -m flydrone.jepa_eval.r6_run_e3 full "$o" 6 & done; wait
"$PY" -m flydrone.jepa_eval.r6_report full
```

统计结果与逐局明细保存于 `$R/round6/report-smoke.txt`、`$R/round6/report-full.txt` 及 `e1-full.csv`、`e2-full.csv`、`e3-full.csv`。
