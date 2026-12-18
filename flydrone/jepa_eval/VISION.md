# 第三轮 · 合成深度条下的方向提示

本实验只读合成输入，未接入无人机。复用 ROOMS.md 所列运行环境、线性系数、三套果蝇决策权重及第三方 SkyJEPA。基线调用原 Navigator。相同初始场景共享外部条件，各策略按自己的轨迹获取观测。原位置仍由带误差的速度积分得到。

## 预训练视觉组件

使用 [FlyVis 1.2.0](https://turagalab.github.io/flyvis/install/) 官方 flow/0000/000。官方 results_pretrained_models.zip 的 SHA-256 为 71c78d4070556a536b13b23ee3139cd2788aa2a9d07d430a223b4edead281db1。独立 Python 3.11 环境加载 network 和 flow decoder，export_eye.py 导出连接矩阵、节点参数、解码器和 16 帧随机参考。只加载可信来源，原始归档在 R/vision/weights.zip。实际运行固定使用本次导出文件，TorchScript 在其他环境重新导出时字节摘要可能变化。先核对官方输入和参考输出再更新版本。未训练网络。

对模拟测距横条做明暗转换，将每列沿垂直方向复制到 721 个视网膜采样点。用 0.02 秒步长从统一初态计算相邻两次扫描之间的线性插值。用水平光流的变化和镜像成对抵消方向偏差。每次只处理两次连续扫描，不使用未来帧。仅在已有几何候选时提供全局方向提示，没给出具体物体的分割。这个输入与真实的单目视频不同。未声称在真实相机上可用。只在同一场景中缓存字节完全相同的扫描对。缓存后的决策耗时不能代表端到端时延。

## 顺序与方法

主试验先测 10 个独立场景，含家具、窄道、横穿、找标记。正式使用 60 个新横穿和 60 个新随机隔断任务，各场 19 次。保留第二轮的成功和接触定义。每个场景是一个统计单位，三套决策权重不作三个独立场景。区间用按场景配对的 10000 次重抽，仅作探索性描述。

- G 代表全候选与线性预测，B 代表果蝇筛选加线性，D 代表果蝇筛选加线性和 JEPA 修正的物理预测。
- 后缀 0 使用第二轮的共用感知层。M 将历史从最近 16 次扫描扩展到最多 70 次，只补视野外反复观测到的位置。P 在 M 上增加短时横向速度估计和暂离视野后的等待。V 在 P 上加 FlyVis 方向提示。主对照 GP 与 GV、DP 与 DV 分离出视觉模块的边际效果。B0 和 BV 只反映组合变化。
- 后缀 X 是 120 次额外线性对照，以两帧局部明暗分布重心替换方向网络。另做 300 对合成条纹（左右移动和静止各 100 对），方向读取阈值为 0.20。该条纹测试不是飞行测试。
- 另取 60 个独立场景对比 6 个暂停条件组合，共 360 次，仅使用全候选线性运动预测。不得合并到主试验成功率。

## 运行

保留 R/vision 下的 graph.npz、decode.pt、ref.npz。执行前核对 frozen.sha。使用独立空输出目录或在同版本下断点续跑。启动方式如下。

```sh
python -m flydrone.jepa_eval.eye
python -m flydrone.jepa_eval.vision_trial smoke revised 0 1
python -m flydrone.jepa_eval.vision_trial full main 0 1
python -m flydrone.jepa_eval.vision_reference smoke
python -m flydrone.jepa_eval.vision_reference full
python -m flydrone.jepa_eval.release_check smoke
python -m flydrone.jepa_eval.release_check full
python -m flydrone.jepa_eval.vision_report 120
```

正式试验最后两个参数可用 0 3、1 3 和 2 3 三个分片。每条记录都包含按实际动作重新积分后得到的成败、最后一帧、最近距离、最高速度和停止位置。代码与原始数据留在本地。
