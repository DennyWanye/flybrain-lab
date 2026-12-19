# 第五轮纯离线对照实验 · 复现说明

全程纯离线运行。零新增费用，不训练神经网络，不连接真实无人机，不向公共仓库推送。以第四轮 `85f3b40`（`exp/fly-jepa-274248`）为基线，在独立分支 `exp/fly-jepa-round5` 新增 `r5_*.py` 模块，不修改前四轮原始脚本。

## 三组实验与独立随机种子

全部使用与前四轮完全隔离的新随机种子区间（生成器索引自 `500000` 起，实际场景键号落在 `560000..4552599`，与前四轮 `120000..2062309` 严格互斥，`r5_scenes.verify_disjoint()` 硬校验无交集）：

1. **E1（横穿四因子正交拆分）**：120 个标准相位横穿 + 120 个均匀随机相位横穿（`phi ~ U[0, 2π)`），每场跑 9 组线性对照（`G0, H_blind, H_see, GX, G_fwd, GT, RX, R_fwd, RT`），共 2,160 局。`G_fwd/R_fwd` 在机身实际转头期间仅遮蔽超出原前向 `±50°` 视锥的新增侧向射线，严格校验转头/悬停结束前轨迹逐帧一致。
2. **E2（搜索发现后导航机制消融）**：120 个全新陌生遮挡房间（三种隔断均分），测试 14 组（线性消融 `G0, GE, G_M1, G_M12, G_M123, G_Nav5` 及果蝇三权重 `B0, BE, B_M123, B_Nav5, D0, DE, D_M123, D_Nav5`），共 3,600 局。所有机制（M1 持续标记重定位、M2 统一安全余量与静态误暂停保护、M3 对数几率持久占据栅格）均仅读取在线深度与标记观测，不读取真值地图或真值坐标。
3. **E3（JEPA 真实定位）**：
   - `E3-a`：60 横穿 + 60 搜索（果蝇三权重），对照 `B_lin`、`D_jepa`、`D_lat`（跳过分布外 `prober`，直接用 `skyjepa-20k` 16 维 GRU 潜向量在开发集做岭回归读出）、`O_ego`（零误差标称刚体本体动力学上界），共 1,440 局。
   - `E3-b`：120 个高非线性敏捷扰动开阔场景（大步长 `0.35 m`、初速 `±0.50 m/s`、质量失配 `1.22–1.38 kg`、强横风 `0.9–1.5 m/s²`），全候选 + 果蝇三权重共 1,920 局。
   - `E3-c`：120 标准相位 + 120 随机相位横穿，对比单步本体基线（`G0, B0, D0`）与场景感知多步联合推演世界模型原型（`G_WM, G_WM_lfwd, G_WM_look, B_WM, D_WM`），共 3,840 局。注意：`WMNav` 运行时仅读在线深度扫描，但内置通道框 `x∈(0.25,1.25), |y|<1.12`、折返边界 `±1.03 m`、障碍半宽 `0.085 m` 与单动态目标假设，属架构层级验证原型而非免先验通用跟踪器。

## 复现命令

```sh
export R="/Users/taiwan/PROJECTS/证据/T099-果蝇大脑/plans/果蝇-JEPA-低速模拟/run"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$R/deps:."
PY="/Users/taiwan/.venvs/demucs/bin/python"

# 10 场试跑（1,200 局）
"$PY" -m flydrone.jepa_eval.r5_run_e1 smoke
"$PY" -m flydrone.jepa_eval.r5_run_e2 smoke
"$PY" -m flydrone.jepa_eval.r5_run_e3 e3a smoke
"$PY" -m flydrone.jepa_eval.r5_run_e3 e3b smoke
"$PY" -m flydrone.jepa_eval.r5_run_e3 e3c smoke
"$PY" -m flydrone.jepa_eval.r5_report smoke

# 全量正式对照（12,960 局，支持 offset stride 5 路并行）
for o in 0 1 2 3 4; do "$PY" -m flydrone.jepa_eval.r5_run_e1 full "$o" 5 & done; wait
for o in 0 1 2 3 4; do "$PY" -m flydrone.jepa_eval.r5_run_e2 full "$o" 5 & done; wait
for o in 0 1 2 3 4; do "$PY" -m flydrone.jepa_eval.r5_run_e3 e3a full "$o" 5 & done; wait
for o in 0 1 2 3 4; do "$PY" -m flydrone.jepa_eval.r5_run_e3 e3b full "$o" 5 & done; wait
for o in 0 1 2 3 4; do "$PY" -m flydrone.jepa_eval.r5_run_e3 e3c full "$o" 5 & done; wait
"$PY" -m flydrone.jepa_eval.r5_report full
```

11,040 局室内场景（E1 2,160 + E2 3,600 + E3-a 1,440 + E3-c 3,840）均由 `r5_audit.audit_r5` 按实际选择的离散动作与因果在线观测独立重建全部 120 Hz 物理帧（共 18,170,427 帧），校验位置与偏航误差 `< 1e-7`、净距、连续停稳 240 帧与终局判定完全一致；另 1,920 局 E3-b 开阔敏捷压力测试直接记录标量结果与预测误差（未纳入 `audit_r5` 逐帧回放）。正式统计按独立房间配对重抽样 10,000 次输出 95% 置信区间，保存于 `$R/round5/report-full.txt` 及 `e1-full.csv`、`e2-full.csv`、`e3c-full.csv`。
