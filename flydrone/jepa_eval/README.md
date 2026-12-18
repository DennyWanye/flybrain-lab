# 低速虚拟飞行对照

仅离线运行。没有飞行设备或通信接口。以 71a37fd 为基线。使用 Rust 做神经信号累加和刚体运动积分，沿用 Python 模型及训练时的原始编码器。试验比较策略在统一模型上的选择。它不代表实际 Tello 的性能。

## 输入与运行

用 [发布包](https://github.com/DennyWanye/flybrain-lab/releases/tag/ts1-c2w-shadow-v1-20260928) 核对 SHA256SUMS，在独立工作目录提取 data/male-v1.npz 和 runs/tellosim-sdk9/spatial-continuous-s{11,22,33}/checkpoint.pt。其余模型来自 [独立实现](https://huggingface.co/edgarmoreau/skyjepa-20k/tree/a4e2bb82871dc443be608357c4d0cc97e004ca3b)。将 export/skyjepa_stack.ts、jepa.pt 按原字节保存在空运行目录，为 stack.zip、jepa.zip。仅使用可信的固定版本。运行需要 PyTorch 2.8、NumPy 2.0.2、SciPy 1.13.1、MuJoCo 3.3.7、Gymnasium 1.1.1、Rust 和 macOS。执行端不需要网络。

在仓库根目录设 R 为上述空运行目录的绝对路径。每次独立实验使用不同的 R，避免使用已有结果。命令行不使用 Python 的 -O 选项。

```sh
export R
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rustc --crate-type cdylib -O flydrone/jepa_eval/kernel.rs -o "$R/kernel.dylib"
python -m flydrone.jepa_eval.bridge
python -m flydrone.jepa_eval.predict
python -m flydrone.jepa_eval.checks
python -m flydrone.jepa_eval smoke pilot4
python -m flydrone.jepa_eval.reference smoke
python -m flydrone.jepa_eval.report smoke
python -m flydrone.jepa_eval full final
python -m flydrone.jepa_eval.reference full
python -m flydrone.jepa_eval.report full
```

同一版本同一参数断点续跑时，主程序跳过已有的完整场景。可以用 --start 0、1、2 各配 --stride 3 分三路执行。每进程一线程。预测窗口 0.5 秒。传入 10 帧历史与 15 个未来计划动作。末 5 步不参与半秒决策。神经网络不训练。线性系数用独立 200 个起点、2400 个窗口校准，统一机头方向坐标系。评测真值由固定步长 120 Hz 刚体模型独立积分，计划只用标称质量。底层虚拟飞控在到位或动作超时后解除忙碌。启用延迟时，任务层接收晚 50 毫秒的带噪位置与速度，用上一条已知指令外推至当前，执行端另有 50 毫秒队列。姿态、机体转速与电机滤波状态是理想观测。真机并不提供等价输入。

## 比较与边界

每个场景按 A 原策略、B 果蝇加线性、C 果蝇加线性和未修正的物理输出、D 果蝇加线性和 JEPA 修正的物理输出、E 全候选加 D 的预测器、F 等量随机候选加 D 的预测器分组。C 清零修正头，仍执行模型，故只能用来对比输出而非纯物理耗时。B、C、D 都用固定的前两项有效非保持动作加保持。F 只有在水平导航阶段才有不同的候选集合。G 为探索性补充，使用全部合法候选和 B 的线性预测器，不运行任何神经网络。每个任务时限 15 秒。成功要求连续 2 秒位置误差不超过 10 厘米、速度不超过每秒 10 厘米、朝向误差不超过 10 度。扰动场景在第 2.5 至 2.9 秒受横向加速度，之后重新计时。

计时从收到状态到产生动作计划，只对新动作决策统计。不同场景之间有并发，未做墙钟迟到丢弃复测，不能推论实时性。按场景配对重抽 10000 次。C、D 的对照是主比较。D 对 E、F 报 97.5% 区间。相同结果不构成普遍等效证据。G 为后加参考。
