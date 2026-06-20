# Contributing

感谢你对 Rubik's Cube Vision 的关注。

## 提交问题

请尽量提供：

- 操作系统、CPU 架构和 Python/OpenCV 版本
- 摄像头型号、分辨率、帧率和 FOURCC
- 使用的性能模式
- 可复现步骤、日志和错误信息
- 经过去隐私处理的最小测试帧或短视频

请勿上传包含密码、二维码、个人账号、人脸或工作环境敏感信息的原始录像。

## 开发流程

1. 从 `master` 创建功能分支。
2. 保持改动聚焦，避免混入缓存、录像和生成结果。
3. 为行为变更增加或更新测试。
4. 源码放入 `rubiks_cube_vision/`，离线工具放入 `tools/`，测试放入
   `tests/unit/`。
5. 在提交前运行：

```bash
python -m unittest discover -v
```

涉及 ARM64 摄像头链路时，还应运行：

```bash
.venv/bin/python deploy/orangepi/verify_camera.py --frames 300
QT_QPA_PLATFORM=offscreen .venv/bin/python \
  deploy/orangepi/verify_live.py --duration 60 --profile fast
```

## 代码约定

- 优先复用现有模块与数据结构。
- 不降低颜色配额、块关系、朝向、奇偶性和可解性校验标准。
- 不默认引入 CUDA、NPU、OpenCL 或厂商专用后端。
- 摄像头和重建性能优化必须保持“错误状态不能自动完成”。
- 新增平台相关代码时保留 Windows 和通用 Linux 行为。
