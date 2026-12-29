# 固定手掌实验：地面标记定位

本工具只采集摄像头画面、识别标记和标定摄像头。不连接 TT，不发送飞行指令，不运行果蝇策略，也没有飞行开关。

Mac 用系统 Python 启动浏览器拍摄中转；DGX 的独立 CPU 环境运行 OpenCV。原果蝇模型环境保持原样。依赖见 requirements-dgx.txt；下载须使用 DGX 专用直连出口并校验 wheel 哈希。

## 启动

DGX 仓库根目录：

```bash
.venv-ground-pose/bin/python -m tello_ground_pose backend --output reports/ground-pose/new-session
```

Mac 建立 SSH 隧道，再启动中转：

```bash
ssh -N -L 127.0.0.1:18771:127.0.0.1:8771 spark-436b
python3 -m tello_ground_pose relay
```

打开 http://127.0.0.1:8772。点击“打开摄像头”才拍摄；不请求麦克风。图像和 observations.jsonl 保存在 DGX。停止或关闭页面会释放摄像头。服务只监听回环地址。

## 操作顺序

1. 打开打印页，以 100% 比例打印。检查黑框边长 50 mm、标定板每格 20 mm、参考线 50 mm。标记周围保留白边，纸片固定在平整硬板上。
2. ID 10 代表无人机标记，ID 20 代表手腕标记。第一步可把 ID 10 放在地面的机旁，仅检查识别。机旁标记不能被称为无人机中心位置。
3. 固定摄像头，让两个标记同时出现在画面中。点击保存标定帧前，展示完整标定板，并改变位置、距离和角度。至少保存 10 个不同视角，再计算标定。
4. 标定文件的像素误差仅是图像拟合误差。下一步必须用独立尺量检查距离误差，测量机身中心和掌心相对于标记的偏移，再标定房间坐标。当前程序不会冒充已经完成这些步骤。

重用摄像头标定时，后端增加 `--calibration <camera-calibration.json>`。摄像头、镜头或分辨率变化后重新标定；观测分辨率与标定不同会抑制三维估计。

## 数据含义

- `corners_px` 是识别到的四角像素位置。
- `translation_camera_m` 是标记中心在相机坐标系的位置：X 向图像右侧，Y 向下，Z 向镜头前方。它不是 room_map。
- `relative_markers_camera_m` 是手腕标记中心减无人机标记中心，不是掌心与机身中心之差。
- 未标定、缺失或重复标记、低质量或有歧义的平面位姿会抑制相对位置估计。重投影误差过滤只是开发诊断，不能当真实硬件验收。
- 浏览器与 DGX 使用不同单调时钟，记录中保留各自时间。当前没有完成跨机器时间同步，不生成有效 Shadow 位姿，也不自动补帧。
- 所有数据均保持 `palm_center_measured=false`、`hardware_validated=false`、`REAL_FLIGHT_READY=false`、`transmitted_flight_commands=0`。

后续步骤是独立物理标定、精细控制模拟任务、DGX 策略训练与无发送回放。实际平台或手掌降落仍需单独确认场地、控制能力和飞行授权。

实现参考：[OpenCV 标记识别与位姿估计](https://docs.opencv.org/4.11.0/d5/dae/tutorial_aruco_detection.html)。
