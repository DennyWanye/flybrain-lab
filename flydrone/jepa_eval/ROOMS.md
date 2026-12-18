# 有限视野低速飞行 · 复现实验

仅在本地计算。沿用 [第一轮的安装和校准方法](README.md)，复用三套果蝇权重、飞行物理内核、冻结预测器和线性系数。校准系数是本轮固定输入，按载入时的校验值核对。输出到 R/rooms，每个场景一份独立文件。新实验必须使用空目录。中断续跑要核对版本、模型和场景。未注册飞行设备，代码不需要真实网络或相机。

## 场景与控制量

每场开始于约 1 米高。水平位置按带偏差和噪声的速度估计，传感器还有高度、姿态和角速度误差。模拟 100 度视场、81 列水平深度、最远 1.55 米、每秒 5 次采样。测距标准差 1.8 厘米，随机缺失 8%。水平速度每轴有固定偏差和逐帧噪声。它是单高度几何测距，不能代表普通相机识图能力。所有策略共用同一观测框架，历史只来自各自已经收到的观测。仿真为约 1.3 千克四旋翼的简化模型。

- 主批次 300 个场景，种子 1800000–1800299。空房定位、家具、宽约 47–69 厘米的通道、周期横穿物体、固定隔断后找标记各 60 场。前四类给定相对目标坐标，房间地图不可见。最后一类目标首次被发现后才可用于导航与计分。
- 补测 60 个不重复布局，分别改变屏障位置和大小、单侧通道、L 形隔断，每类 20 场。只提供同样的有限观测，全部标记在起点不可见。形状是程序化生成，不能外推到任意陌生建筑。
- 视野对照只对 G 组的 60 次横穿任务，保留原始像素、噪声、缺测、位置与运动，左右各额外提供 35 条方向信息。相当于扩大到 170 度并增加了采样量，无法分离角度和采样密度的影响。
- 七组按第一轮定义。各果蝇组每场用三套权重，随机组用三个序列。E 和 G 各一局。所有组都有共用的短期地图、局部寻路、移动判断、动作过滤和近距离短步。只由预测器评估动作后的运动。没有训练感知模型。选项未结束时持续执行，必要时由共用感知逻辑暂停。

## 成败判定

24 秒内完成。与目标相距最多 10 厘米，速度每秒最多 10 厘米，朝向偏差最多 10 度，连续 240 个 120 Hz 物理帧同时达标。找标记任务必须先看见目标。按半径 10 厘米圆形机体到墙、家具和移动矩形的距离判断接触。碰撞或速度越过每秒 1 米、高度越过 0.3 至 2 米的界限立即结束。统计用场景作为独立单位，重抽 10000 次给出探索性配对区间。所有延时只描述本机并行负载下的决策计算，不含传感器渲染，也不构成实时通过。

## 从仓库根目录运行

先按 README.md 设好 R、Python 和已编译的 kernel.dylib。当前固定输入 linear.npz 摘要为 1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6。

```sh
mkdir -p "$R/rooms"
python -m flydrone.jepa_eval.room_checks
python -m flydrone.jepa_eval.rooms smoke second 0 1
python -m flydrone.jepa_eval.unseen smoke
python -m flydrone.jepa_eval.peripheral smoke
python -m flydrone.jepa_eval.room_audit second
python -m flydrone.jepa_eval.room_audit extra-dev
python -m flydrone.jepa_eval.rooms full paired 0 1
python -m flydrone.jepa_eval.unseen full
python -m flydrone.jepa_eval.peripheral full
python -m flydrone.jepa_eval.room_audit paired
python -m flydrone.jepa_eval.room_audit extra
python -m flydrone.jepa_eval.room_results paired
python -m flydrone.jepa_eval.room_results extra
python -m flydrone.jepa_eval.room_visibility
```

主批次可将末两个参数替换成 0 3、1 3、2 3 分三进程。每个进程一条计算线程。原始轨迹按 0.1 秒记录完整积分块。末块可包含停止后的帧。正式评分只使用 verified 目录独立回放到判停时刻的结果。CSV 中 marker_at_10hz 除以 10 为发现秒数。场景逐条复核原始动作、轨迹与判停点。参考 [RotorPy 的模拟相机](https://github.com/spencerfolk/rotorpy)及[局部障碍物地图](https://docs.nav2.org/configuration/packages/costmap-plugins/obstacle.html)的分层思路，实际使用本地几何实现。
