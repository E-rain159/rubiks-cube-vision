# Rubik's Cube Vision

基于 OpenCV、NumPy 和 PyQt5 的 3×3 魔方视觉重建与交互式复原演示程序。

项目使用普通 CPU 从摄像头或视频中识别魔方色块，融合多个视角，校验完整
魔方状态，并在 GUI 中显示可拖拽的 3D 魔方与逐步复原动画。Windows 与
Linux ARM64 共用同一套代码，不依赖 CUDA、NPU、OpenCL 或厂商专用推理后端。

> 当前可靠目标是重建一个静态打乱状态的贴纸 3×3 魔方。采集期间可以整体
> 转动魔方以展示六个面，但不能转动某一层。

## 功能

- 摄像头和本地视频实时识别
- 单帧多面检测、光流跟踪与时序观测融合
- 识别阶段实时 3D 重建预览，低置信色块以黑色显示
- 最新视频帧上的短时矢量识别框，兼顾反馈连续性与低延迟
- 红色/橙色等易混颜色的 Lab/HSV 联合判别
- 六面相对方向、镜像和摄像头坐标系统一
- 每种颜色 9 格、角块、棱块、朝向、奇偶性及可解性校验
- 自动完成检测，非法状态只会继续等待，不会错误结束
- 软件渲染 3D 魔方，无需 OpenGL
- 鼠标拖拽旋转、滚轮缩放、双击复位
- Kociemba 两阶段求解和逐步旋转动画
- 原始录像、识别结果和性能统计
- `robust`、`balanced`、`fast` 三档 CPU 性能模式

## 截图

### 3D 重建结果

![3D 魔方重建结果](docs/images/result-page.png)

### 可拖拽 3D 魔方

![可拖拽 3D 魔方](docs/images/cube-3d.png)

### 逐步复原箭头

![复原步骤旋转箭头](docs/images/solution-arrow.png)

## 运行界面

1. 点击 **开始识别** 后，程序开始预览、录像和识别。
2. 缓慢转动整个魔方，依次展示六个面，不要转动魔方层。
3. 完整状态通过物理校验后，程序自动停止并显示 3D 魔方。
4. 点击 **开始还原**，使用 **上一步** / **下一步** 查看复原动画。

进度条区分“已获取观测”“发现中心色”“稳定面”和“最终物理校验”。
发现六种中心色并不等于重建完成。

## 系统要求

- Python 3.10 推荐
- NumPy
- OpenCV 4.5 或更高版本
- PyQt5
- kociemba
- USB 摄像头建议支持 MJPEG 1280×720 @ 30 FPS

## Windows 安装

推荐使用 Conda 创建独立环境：

```powershell
git clone https://gitee.com/jianghuantong/rubiks-cube-vision.git
cd rubiks-cube-vision

conda create -n rubik_vision python=3.10 -y
conda activate rubik_vision
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`conda create` 只创建隔离的 Python 环境，不会自动安装项目依赖。
必须继续执行 `pip install -r requirements.txt`，它会安装 NumPy、OpenCV、
PyQt5 和 kociemba。

验证环境：

```powershell
python -c "import cv2, numpy, PyQt5, kociemba; print(cv2.__version__)"
python -m unittest discover -v
```

使用默认摄像头启动：

```powershell
python main.py
```

也可以使用包入口：

```powershell
python -m rubiks_cube_vision
```

使用视频文件启动：

```powershell
python main.py --source "path\to\cube.mp4" --profile balanced
```

## Linux ARM64 / 香橙派

已在 Ubuntu 22.04 ARM64 上验证。部署脚本复用系统提供的 ARM64 NumPy、
OpenCV 和 PyQt5 二进制包，仅在虚拟环境中安装 `kociemba`。

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone https://gitee.com/jianghuantong/rubiks-cube-vision.git RubiksCubeVision
cd RubiksCubeVision

bash deploy/orangepi/bootstrap.sh
bash deploy/orangepi/run.sh
```

默认启动参数为 `fast`、MJPEG、1280×720、30 FPS。可覆盖摄像头路径：

```bash
RUBIKS_CAMERA=/dev/video0 bash deploy/orangepi/run.sh
```

也可以直接启动：

```bash
.venv/bin/python main.py \
  --source /dev/video0 \
  --profile fast \
  --camera-width 1280 \
  --camera-height 720 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --output-dir ~/Videos/RubiksCubeVision/recordings \
  --result-dir ~/Videos/RubiksCubeVision/results
```

Linux 摄像头使用 FFmpeg 将输入 MJPEG 直接封装为 AVI，同时解码一份供识别，
避免 OpenCV MPEG-4 重编码占用大量 CPU。原始 MJPEG 录像体积较大，请预留
足够磁盘空间。

## 性能模式

| 模式 | 分析宽度 | 完整检测策略 | 适用场景 |
| --- | ---: | --- | --- |
| `robust` | 800 | 每帧完整检测 | 遮挡、倾斜和复杂背景 |
| `balanced` | 720 | 检测与光流跟踪交替 | Windows 默认，速度与鲁棒性平衡 |
| `fast` | 640，关键帧 720 | 更稀疏检测和轻量跟踪 | ARM64 默认，优先实时预览 |

性能模式只改变检测频率、分析分辨率和粒子数量，不会降低颜色配额、块关系、
奇偶性、朝向或求解器可解性标准。

## 处理架构

```text
摄像头/视频
    ├── 最新帧预览 ───────────────────────────────→ GUI
    ├── 原始录像线程 / Linux MJPEG 直接封装
    └── 单槽最新帧队列
            ↓
       候选色块与多面网格检测
            ↓
       光流跟踪 + 粒子/时序融合
            ↓
       后台独立进程重建
            ↓
       颜色配额与物理合法性校验
            ↓
       3D 展示 + Kociemba 复原演示
```

视觉队列始终只保留最新帧，旧帧会被主动丢弃，因此识别负载升高时预览不会
积压。录像与视觉处理相互独立。

## 项目结构

```text
rubiks-cube-vision/
├── main.py                    GUI 兼容启动入口
├── rubiks_cube_vision/        应用与视觉重建源码
│   ├── gui_app.py             PyQt5 主界面和实时工作线程
│   ├── vision_core.py         色块、网格、多面检测和跟踪
│   ├── live_session.py        多帧观测融合与重建调度
│   ├── cube_reconstructor.py  六面融合及物理状态重建
│   ├── cube_solver.py         魔方求解和动作定义
│   ├── cube_viewer.py         软件渲染 3D 魔方
│   ├── camera_source.py       Windows / V4L2 摄像头适配
│   └── realtime_pipeline.py   采集、预览和录像流水线
├── tools/                     离线重建、基准和诊断工具
├── tests/unit/                单元测试
├── deploy/orangepi/           ARM64 安装、启动和验收脚本
├── docs/images/               README 截图
└── docs/design/               设计与早期方案文档
```

## 命令行参数

```text
--source          摄像头编号、V4L2 路径或视频文件
--profile         robust / balanced / fast
--camera-width    请求的摄像头宽度
--camera-height   请求的摄像头高度
--camera-fps      请求的摄像头帧率
--camera-fourcc   摄像头格式，推荐 MJPG
--output-dir      原始录像目录
--result-dir      重建 JSON 目录
```

查看完整参数：

```bash
python main.py --help
```

## 离线视频重建

```bash
python -m tools.reconstruct_video cube.mp4 --output tests/reconstruction
```

输出包括：

- `cube_state.json`：六面状态、融合颜色、置信度及物理诊断
- `cube_faces.jpg`：重建结果可视化

CPU 性能基准：

```bash
python -m tools.benchmark_cpu cube.mp4 \
  --mode balanced \
  --output benchmark.json
```

## 测试

运行全部单元测试：

```bash
python -m unittest discover -v
```

香橙派摄像头测试：

```bash
.venv/bin/python deploy/orangepi/verify_camera.py --frames 300
```

无界面的实时稳定性测试：

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python \
  deploy/orangepi/verify_live.py --duration 600 --profile fast
```

## 输出目录

Windows 默认写入项目下的 `recordings/`。香橙派启动脚本使用：

```text
~/Videos/RubiksCubeVision/recordings  原始录像
~/Videos/RubiksCubeVision/results     重建状态和验证报告
~/.local/state/rubiks-cube-vision    运行日志
```

录像、测试视频、缓存和生成的诊断文件已通过 `.gitignore` 排除。

## 已知限制

- 仅支持贴纸式 3×3 魔方。
- 重建期间不能执行层转动。
- 强反光、严重运动模糊、手指大面积遮挡或色温突变会降低识别速度。
- 自动完成需要看到六个面的足够稳定观测，并通过完整物理校验。
- Linux MJPEG 无转码录像优先保证帧率，文件体积通常明显大于 H.264。
- 当前没有训练神经网络模型，检测效果依赖色块边界、光照与摄像头质量。

## 隐私

程序在本地处理视频，不会主动上传摄像头画面。请在提交 Issue 或测试数据前
确认视频中不包含人脸、账号、工作环境或其他敏感信息。

## 参与贡献

欢迎提交 Issue 和 Pull Request。开始修改前请阅读
[CONTRIBUTING.md](CONTRIBUTING.md)，并确保全部测试通过。

## 许可证

本项目使用 [MIT License](LICENSE)。
