# 转头、纠正地图和移动观察 · 第四轮

沿用 [室内模拟](ROOMS.md) 的输入校验、模型和运行方法。零新增硬件或租用成本。没有接入设备、没有网络训练。未接第三轮的 FlyVis 和长时间等待策略，以便独立测试此次新增功能。所有方案都可按原策略自然转向。额外扫视采用模拟器原来的 30 度偏航动作和反向回转，只有机身实际转动后才改变射线和标记视角。观察动作由上层程序选定，不代表果蝇自己学会转头。

## 假设与依据

1. 第三轮超时变多。测试一次有时限的转头能否补足视野。按路程、目标是否已知及侧向回波选择扫视。搜索任务若在触发前已找到标记则跳过。遮挡对照执行同一组动作，期间移除深度和标记，保留运动测量、时间推进和历史过期逻辑。
2. 参考 [Nav2 地图](https://docs.nav2.org/rolling/configuration_and_development/navigation_plugins/) 对障碍标记与清除的区分。将历史上限从 16 扫扩到 35 扫。测到更远表面时，按射线移除其前方的旧点。近处遮挡和缺测不直接清空。这个对照包括保留时长与清除策略的变化，不能归因为某一个参数。
3. 参考 [Explore Lite](https://github.com/robo-friends/m-explore-ros2) 和 [Active Neural SLAM](https://github.com/devendrachaplot/Neural-SLAM) 的分层思想，用观测到的可通行位置估计前方能多看多少未知格。最多试四个观察点。既有坐标的横穿任务不选观察点。地图没有真值墙体或目标位置。

## 组合

G 表示全候选线性，B 表示果蝇筛选加线性，D 表示果蝇筛选加线性和 JEPA。0 为原版，X 为额外转头且丢弃扫描，T 为保留同一转头扫描，M 加地图更新，E 再加主动观察点。主批次 120 个场景，每个有 G 的五种设置和 B、D 各两种设置各三套权重，共 2040 局。

额外线性对照 N 和 P 分别是 M 和 E 不强制转头，R 表示向原选边的反面额外转头。120 个场景各三局，共 360 局。独立第二批 120 个新场景，各跑原版、按原时机转头、事件转头且丢弃画面、事件转头保留画面，共 480 局。事件触发条件为边缘回波消失或搜索时移动停滞。第二批补测丢弃原时机画面 120 局。反向扫视补测第一批遮挡和第二批有无画面，共 360 局。总计 3360 局，试跑排除在外。

## 运行

从仓库根目录启动。复用 R 下第一轮输入。使用独立的空 R/look 输出目录。试跑全程重建每个动作、位置、偏航和判停帧。动作对照还要核对转头结束前的实际轨迹相同。探索性统计按房间配对重抽，不能把三个权重看作三个独立房间。

```sh
mkdir -p "$R/look"
python -m flydrone.jepa_eval.look_trial smoke development 0 1
python -m flydrone.jepa_eval.look_trial full main 0 1
for mode in smoke full
do
  python -m flydrone.jepa_eval.look_reference "$mode"
  python -m flydrone.jepa_eval.look_event "$mode"
  python -m flydrone.jepa_eval.look_mask "$mode"
  python -m flydrone.jepa_eval.look_reverse "$mode"
done
python -m flydrone.jepa_eval.look_report 120
python -m flydrone.jepa_eval.event_report
```

主批次可将末两参数分别换成 0 3、1 3、2 3 并行运行。各阶段只读取已生成的外部条件，模拟调用不传递真实地图给控制器。原版 24 秒上限含转头、观察、绕路与最后连续 2 秒的停稳。每次回放单独验证目标视角和首次发现时刻。对照的盲帧按整帧丢失处理，故画面差也包含跟踪器在断帧时的反应。
