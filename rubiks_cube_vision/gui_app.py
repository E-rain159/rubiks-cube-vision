import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import sys
import time
from datetime import datetime

import cv2
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QImage
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .cube_reconstructor import _json_value
from .cube_solver import move_description, solve_cube
from .cube_viewer import Cube3DWidget
from .camera_source import (
    CameraConfig,
    default_source,
    open_capture,
    recording_fps,
)
from .live_session import LiveCubeSession
from .live_preview import LivePreviewController, build_overlay_payload
from .performance import (
    PERFORMANCE_PROFILES,
    PerformanceMode,
    RollingPerformanceStats,
    get_performance_profile,
)
from .realtime_pipeline import RealtimeCapturePipeline
from .preview_widget import CameraPreviewWidget
from .vision_core import VideoVisionProcessor


class RecognitionWorker(QThread):
    frame_ready = pyqtSignal(int, int, QImage)
    visual_state_ready = pyqtSignal(dict)
    status_ready = pyqtSignal(dict)
    reconstruction_complete = pyqtSignal(dict, str)
    failed = pyqtSignal(str)
    capture_finished = pyqtSignal()

    def __init__(
        self,
        source,
        recording_directory,
        result_directory,
        camera_mirrored=False,
        performance_mode="balanced",
        camera_config=None,
        parent=None,
    ):
        super().__init__(parent)
        self.source = source
        self.recording_directory = recording_directory
        self.result_directory = result_directory
        self.camera_mirrored = bool(camera_mirrored)
        self.performance_profile = get_performance_profile(performance_mode)
        self.camera_config = camera_config or CameraConfig()
        self.stop_requested = False
        self.capture = None
        self.pipeline = None
        self.stats = None

    def stop(self):
        self.stop_requested = True
        self.requestInterruption()
        capture = self.capture
        pipeline = self.pipeline
        if pipeline is not None:
            pipeline.stop()
        elif capture is not None:
            capture.release()

    def _capture_source(self):
        text = str(self.source).strip()
        return int(text) if text.isdigit() else text

    def _to_qimage(self, frame):
        display_frame = (
            cv2.flip(frame, 1) if self.camera_mirrored else frame
        )
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        return QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format_RGB888,
        ).copy()

    def _emit_capture_preview(self, packet):
        if self.stop_requested:
            return
        if self.stats is not None:
            now = time.monotonic()
            self.stats.record_event("preview", now)
            self.stats.set_gauge(
                "frame_age_ms",
                max(0.0, (now - packet.timestamp) * 1000.0),
            )
        self.frame_ready.emit(
            packet.frame_id, 0, self._to_qimage(packet.frame)
        )

    def _save_result(self, result, timestamp):
        os.makedirs(self.result_directory, exist_ok=True)
        result_path = os.path.join(
            self.result_directory,
            f"cube_state_{timestamp}.json",
        )
        with open(result_path, "w", encoding="utf-8") as handle:
            json.dump(
                result,
                handle,
                indent=2,
                default=_json_value,
            )
        self.reconstruction_complete.emit(result, result_path)

    def run(self):
        source = self._capture_source()
        os.makedirs(self.recording_directory, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        requested_video_path = os.path.join(
            self.recording_directory, f"capture_{timestamp}.mp4"
        )
        try:
            capture_handle = open_capture(
                source,
                self.camera_config,
                recording_path=requested_video_path,
            )
        except (RuntimeError, ValueError) as exc:
            self.failed.emit(str(exc))
            return
        capture = capture_handle.capture
        self.capture = capture

        video_path = capture_handle.recording_path or requested_video_path
        fps = recording_fps(capture_handle)
        stats = RollingPerformanceStats()
        self.stats = stats
        pipeline = RealtimeCapturePipeline(
            capture=capture,
            recording_path=video_path,
            source_fps=fps,
            stats=stats,
            preview_callback=self._emit_capture_preview,
            throttle_file=not capture_handle.is_camera,
            recording_managed_externally=(
                capture_handle.records_internally
            ),
        )
        self.pipeline = pipeline
        pipeline.start()
        vision = VideoVisionProcessor(
            performance_profile=self.performance_profile
        )
        session = LiveCubeSession(
            camera_mirrored=self.camera_mirrored
        )
        live_preview = LivePreviewController()
        accepted = 0
        completed = False
        last_frame_id = -1
        last_status_time = 0.0
        reconstruction_future = None
        reconstruction_started = 0.0
        executor = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
        )

        while not self.stop_requested and not self.isInterruptionRequested():
            packet = pipeline.latest.get_after(last_frame_id, timeout=0.1)
            if packet is None:
                if pipeline.eof_event.is_set():
                    break
                continue
            last_frame_id = packet.frame_id
            raw_frame = packet.frame
            force_detection = vision.should_run_full_detection()
            analysis_width = (
                self.performance_profile.keyframe_width
                if force_detection
                else self.performance_profile.analysis_width
            )
            frame = cv2.resize(
                raw_frame,
                (
                    analysis_width,
                    int(
                        analysis_width
                        * raw_frame.shape[0]
                        / raw_frame.shape[1]
                    ),
                ),
            )
            vision.prepare_frame_shape(frame.shape)
            vision_started = time.perf_counter()
            _, observations, debug = vision.process(
                frame,
                force_detection=force_detection,
                draw_overlay=False,
            )
            vision_elapsed = (time.perf_counter() - vision_started) * 1000.0
            now_monotonic = time.monotonic()
            stats.record_event("vision", now_monotonic)
            stats.record_stage("vision", vision_elapsed)
            stats.set_gauge(
                "vision_frame_age_ms",
                max(0.0, (now_monotonic - packet.timestamp) * 1000.0),
            )
            for stage, elapsed_ms in debug.get(
                "stage_timings", {}
            ).items():
                stats.record_stage(stage, elapsed_ms)
            for face in observations:
                face["frame_id"] = packet.frame_id
                face["timestamp"] = packet.timestamp
            if session.add_frame(packet.frame_id, observations, debug):
                accepted += 1

            if (
                reconstruction_future is not None
                and reconstruction_future.done()
            ):
                try:
                    result, reconstruction_progress = (
                        reconstruction_future.result()
                    )
                except BaseException as exc:
                    result = None
                    reconstruction_progress = {
                        "message": f"后台重建失败: {exc}",
                        "progress_stage": "采集观测",
                    }
                stats.record_stage(
                    "rebuild",
                    (time.perf_counter() - reconstruction_started) * 1000.0,
                )
                session.merge_attempt_progress(reconstruction_progress)
                live_preview.update_reconstruction(
                    reconstruction_progress.get("live_preview")
                )
                reconstruction_future = None
                if result is not None:
                    self._save_result(result, timestamp)
                    completed = True
                    break

            preview_state_started = time.perf_counter()
            overlay = build_overlay_payload(
                observations,
                frame.shape,
                packet.frame_id,
                packet.timestamp,
                debug.get("tracking_state", "LOST"),
                debug.get("frame_mode", "full"),
            )
            overlay["mirrored"] = self.camera_mirrored
            try:
                preview_state = live_preview.update_frame(
                    observations,
                    frame.shape,
                    packet.frame_id,
                    packet.timestamp,
                )
            except Exception:
                # Live 3D feedback is optional. A degenerate pose must never
                # stop capture, recording, recognition, or reconstruction.
                stats.increment("preview_state_errors")
                preview_state = live_preview.state.as_dict()
            self.visual_state_ready.emit(
                {
                    "frame_id": packet.frame_id,
                    "overlay": overlay,
                    "live_preview": preview_state,
                }
            )
            stats.record_stage(
                "preview_state",
                (time.perf_counter() - preview_state_started) * 1000.0,
            )

            if (
                reconstruction_future is None
                and session.should_attempt()
            ):
                snapshot = session.begin_attempt_snapshot()
                reconstruction_started = time.perf_counter()
                reconstruction_future = executor.submit(
                    LiveCubeSession.reconstruct_snapshot,
                    snapshot,
                    video_path,
                )

            progress = session.progress_snapshot()
            rejection_reason = debug["full_face"].get("rejection_reason")
            display_mode = debug["full_face"]["mode"]
            if rejection_reason == "non_planar_grid":
                display_mode = "已拒绝跨面网格"
                progress["message"] = "请将镜头正对一个完整的 3×3 面"
            metrics = stats.snapshot()
            metrics["dropped_frames"] = pipeline.latest.dropped_frames
            metrics["recording_dropped_frames"] = pipeline.recording_dropped
            progress.update(
                {
                    "frame": packet.frame_id,
                    "frame_id": packet.frame_id,
                    "accepted": accepted,
                    "fps": metrics.get("preview_fps", 0.0),
                    "mode": display_mode,
                    "tracking_state": debug.get(
                        "tracking_state", "LOST"
                    ),
                    "frame_mode": debug.get("frame_mode", "full"),
                    "performance_mode": self.performance_profile.label,
                    "recording": video_path,
                    "capture_source": str(capture_handle.source),
                    "capture_format": (
                        f"{capture_handle.actual_width}x"
                        f"{capture_handle.actual_height} "
                        f"{capture_handle.actual_fourcc} "
                        f"{capture_handle.actual_fps:.1f} FPS"
                    ),
                    "capture_warning": "；".join(capture_handle.warnings),
                    **metrics,
                }
            )
            if now_monotonic - last_status_time >= 0.2:
                self.status_ready.emit(progress)
                last_status_time = now_monotonic

        if (
            reconstruction_future is not None
            and not self.stop_requested
            and not self.isInterruptionRequested()
        ):
            try:
                result, progress = reconstruction_future.result()
                session.merge_attempt_progress(progress)
                if result is not None:
                    self._save_result(result, timestamp)
                    completed = True
            except BaseException:
                pass
            reconstruction_future = None

        if (
            not self.stop_requested
            and not self.isInterruptionRequested()
            and not completed
            and len(session.observations) >= 54
        ):
            snapshot = session.begin_attempt_snapshot()
            result, progress = LiveCubeSession.reconstruct_snapshot(
                snapshot, video_path
            )
            if result is not None:
                self._save_result(result, timestamp)
                completed = True

        pipeline.stop()
        pipeline.join(timeout=5.0)
        executor.shutdown(wait=True, cancel_futures=True)
        if pipeline.capture_thread_alive:
            self.failed.emit("摄像头采集线程未能在 5 秒内停止")
        if pipeline.error is not None and not self.stop_requested:
            self.failed.emit(str(pipeline.error))
        self.pipeline = None
        self.stats = None
        self.capture = None
        self.capture_finished.emit()


class MainWindow(QMainWindow):
    def __init__(
        self,
        initial_source="0",
        initial_profile="balanced",
        camera_config=None,
        recording_directory=None,
        result_directory=None,
    ):
        super().__init__()
        self.worker = None
        self.last_result = None
        self.solution_moves = []
        self.solution_animating = False
        self.latest_preview_frame_id = -1
        self.latest_preview_layer = -1
        self.latest_visual_frame_id = -1
        self.camera_config = camera_config or CameraConfig()
        self.recording_directory = os.path.expanduser(
            recording_directory or os.path.join(os.getcwd(), "recordings")
        )
        self.result_directory = os.path.expanduser(
            result_directory or self.recording_directory
        )
        self.setWindowTitle("Rubik Vision Studio")
        self._configure_window_size()
        self._build_ui(initial_source, initial_profile)
        self._apply_style()

    def _configure_window_size(self):
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1240, 780)
            return
        available = screen.availableGeometry()
        self.resize(
            min(1240, max(900, available.width() - 24)),
            min(780, max(680, available.height() - 24)),
        )

    def _build_ui(self, initial_source, initial_profile):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Rubik Vision Studio")
        title.setObjectName("title")
        subtitle = QLabel("实时六面重建与交互式 3D 状态查看")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()
        layout.addLayout(header)

        controls = QFrame()
        controls.setObjectName("panel")
        control_layout = QHBoxLayout(controls)
        self.source_edit = QLineEdit(initial_source)
        self.source_edit.setPlaceholderText("摄像头编号，例如 0；或选择视频文件")
        browse_button = QPushButton("选择视频")
        browse_button.clicked.connect(self._browse_video)
        self.mirror_checkbox = QCheckBox("镜像预览")
        source_text = str(initial_source)
        self.mirror_checkbox.setChecked(
            source_text.isdigit()
            or source_text.startswith("/dev/")
            or source_text.startswith("/dev/v4l/")
        )
        self.performance_combo = QComboBox()
        for mode in (
            PerformanceMode.ROBUST,
            PerformanceMode.BALANCED,
            PerformanceMode.FAST,
        ):
            profile = PERFORMANCE_PROFILES[mode]
            self.performance_combo.addItem(profile.label, mode.value)
            index = self.performance_combo.count() - 1
            self.performance_combo.setItemData(
                index, profile.description, Qt.ToolTipRole
            )
        profile_index = self.performance_combo.findData(
            get_performance_profile(initial_profile).mode.value
        )
        self.performance_combo.setCurrentIndex(max(0, profile_index))
        self.start_button = QPushButton("开始识别")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self.start_recognition)
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_recognition)
        control_layout.addWidget(QLabel("视频源"))
        control_layout.addWidget(self.source_edit, 1)
        control_layout.addWidget(browse_button)
        control_layout.addWidget(self.mirror_checkbox)
        control_layout.addWidget(QLabel("性能"))
        control_layout.addWidget(self.performance_combo)
        control_layout.addWidget(self.start_button)
        control_layout.addWidget(self.stop_button)
        layout.addWidget(controls)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.stack.addWidget(self._build_capture_page())
        self.stack.addWidget(self._build_result_page())
        self.mirror_checkbox.toggled.connect(
            self.viewer.set_mirror_display
        )
        self.mirror_checkbox.toggled.connect(
            self.live_viewer.set_mirror_display
        )
        self.live_viewer.set_mirror_display(
            self.mirror_checkbox.isChecked()
        )

    def _build_capture_page(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        preview_panel = QFrame()
        preview_panel.setObjectName("panel")
        preview_layout = QVBoxLayout(preview_panel)
        self.preview = CameraPreviewWidget()
        screen = QApplication.primaryScreen()
        compact = (
            screen is not None
            and screen.availableGeometry().width() <= 1100
        )
        self.preview.setMinimumSize(
            500 if compact else 700,
            340 if compact else 500,
        )
        self.preview.setObjectName("preview")
        preview_layout.addWidget(self.preview)
        layout.addWidget(preview_panel, 3)

        right_column = QWidget()
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(14)

        live_panel = QFrame()
        live_panel.setObjectName("panel")
        live_layout = QVBoxLayout(live_panel)
        live_title = QLabel("实时重建模型")
        live_title.setObjectName("sectionTitle")
        self.live_viewer = Cube3DWidget(compact=True)
        self.live_viewer.set_interactive(False)
        self.live_viewer.reset_live_state()
        live_layout.addWidget(live_title)
        live_layout.addWidget(self.live_viewer, 1)
        right_layout.addWidget(live_panel, 1)

        status_panel = QFrame()
        status_panel.setObjectName("panel")
        status_layout = QVBoxLayout(status_panel)
        status_title = QLabel("重建进度")
        status_title.setObjectName("sectionTitle")
        self.status_message = QLabel("等待开始")
        self.status_message.setWordWrap(True)
        self.face_progress = QProgressBar()
        self.face_progress.setRange(0, 1000)
        self.face_progress.setValue(0)
        self.face_progress.setFormat("重建进度 0.0%")
        self.progress_milestones = QLabel(
            "采集 0%  ·  六面覆盖 45%  ·  稳定融合 80%  ·  校验 95%  ·  完成 100%"
        )
        self.progress_milestones.setObjectName("progressHint")
        self.progress_milestones.setWordWrap(True)
        self.progress_stage_label = QLabel(
            "当前阶段：采集观测\n等待有效魔方面进入画面"
        )
        self.progress_stage_label.setObjectName("progressDetail")
        self.progress_stage_label.setWordWrap(True)
        self.observation_label = QLabel("有效观测: 0")
        self.candidate_label = QLabel("中心色候选: 0 / 6")
        self.validation_label = QLabel("最终校验: 等待稳定面")
        self.validation_label.setWordWrap(True)
        self.fps_label = QLabel("处理速度: 0.0 FPS")
        self.performance_label = QLabel(
            "采集 0.0 / 预览 0.0 / 识别 0.0 FPS\n"
            "帧龄 0 ms · 丢帧 0"
        )
        self.performance_label.setWordWrap(True)
        self.mode_label = QLabel("视觉模式: -")
        self.recording_label = QLabel("录制文件: -")
        self.recording_label.setWordWrap(True)
        guide = QLabel(
            "操作提示\n\n"
            "1. 缓慢转动整个魔方，不要转动层。\n"
            "2. 每个面保持清晰可见约 1 秒。\n"
            "3. 避免手指遮住中心块。\n"
            "4. 六面通过物理校验后会自动结束。"
        )
        guide.setObjectName("guide")
        guide.setWordWrap(True)
        status_layout.addWidget(status_title)
        status_layout.addWidget(self.status_message)
        status_layout.addWidget(self.face_progress)
        status_layout.addWidget(self.progress_milestones)
        status_layout.addWidget(self.progress_stage_label)
        status_layout.addSpacing(8)
        status_layout.addWidget(self.observation_label)
        status_layout.addWidget(self.candidate_label)
        status_layout.addWidget(self.validation_label)
        status_layout.addWidget(self.fps_label)
        status_layout.addWidget(self.performance_label)
        status_layout.addWidget(self.mode_label)
        status_layout.addWidget(self.recording_label)
        status_layout.addSpacing(16)
        status_layout.addWidget(guide)
        status_layout.addStretch()
        status_scroll = QScrollArea()
        status_scroll.setWidgetResizable(True)
        status_scroll.setFrameShape(QFrame.NoFrame)
        status_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        status_scroll.setWidget(status_panel)
        right_layout.addWidget(status_scroll, 2)
        layout.addWidget(right_column, 1)
        return page

    def _build_result_page(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        viewer_panel = QFrame()
        viewer_panel.setObjectName("panel")
        viewer_layout = QVBoxLayout(viewer_panel)
        self.viewer = Cube3DWidget()
        viewer_layout.addWidget(self.viewer)
        layout.addWidget(viewer_panel, 3)

        result_panel = QFrame()
        result_panel.setObjectName("panel")
        result_layout = QVBoxLayout(result_panel)
        result_title = QLabel("重建完成")
        result_title.setObjectName("successTitle")
        self.result_summary = QLabel()
        self.result_summary.setWordWrap(True)
        self.solution_status = QLabel("点击“开始还原”生成并演示复原步骤")
        self.solution_status.setObjectName("solutionStatus")
        self.solution_status.setWordWrap(True)
        self.move_instruction = QLabel()
        self.move_instruction.setObjectName("moveInstruction")
        self.move_instruction.setWordWrap(True)
        self.start_solution_button = QPushButton("开始还原")
        self.start_solution_button.setObjectName("primaryButton")
        self.start_solution_button.clicked.connect(self._start_solution)
        solution_navigation = QHBoxLayout()
        self.previous_step_button = QPushButton("上一步")
        self.previous_step_button.setEnabled(False)
        self.previous_step_button.clicked.connect(
            self.viewer.step_backward
        )
        self.next_step_button = QPushButton("下一步")
        self.next_step_button.setEnabled(False)
        self.next_step_button.clicked.connect(self.viewer.step_forward)
        solution_navigation.addWidget(self.previous_step_button)
        solution_navigation.addWidget(self.next_step_button)
        back_button = QPushButton("识别下一个魔方")
        back_button.setObjectName("primaryButton")
        back_button.clicked.connect(self._reset_for_next_capture)
        reset_view_button = QPushButton("复位 3D 视角")
        reset_view_button.clicked.connect(self.viewer.reset_view)
        result_layout.addWidget(result_title)
        result_layout.addWidget(self.result_summary)
        result_layout.addSpacing(12)
        result_layout.addWidget(self.solution_status)
        result_layout.addWidget(self.move_instruction)
        result_layout.addWidget(self.start_solution_button)
        result_layout.addLayout(solution_navigation)
        result_layout.addStretch()
        result_layout.addWidget(reset_view_button)
        result_layout.addWidget(back_button)
        layout.addWidget(result_panel, 1)
        self.viewer.solution_step_changed.connect(
            self._solution_step_changed
        )
        self.viewer.animation_state_changed.connect(
            self._solution_animation_changed
        )
        return page

    def _apply_style(self):
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #0b0f14;
                color: #e8edf3;
                font-family: "Microsoft YaHei UI";
                font-size: 14px;
            }
            QLabel#title { font-size: 28px; font-weight: 700; }
            QLabel#subtitle { color: #8290a1; font-size: 13px; }
            QLabel#progressHint { color: #8290a1; font-size: 12px; }
            QLabel#progressDetail {
                color: #b8c4d1; background: #101720;
                border-radius: 6px; padding: 7px 9px;
            }
            QLabel#sectionTitle { font-size: 18px; font-weight: 700; }
            QLabel#successTitle {
                color: #49d17d; font-size: 24px; font-weight: 700;
            }
            QLabel#solutionStatus {
                color: #aab5c2; background: #101720;
                border-radius: 8px; padding: 10px;
            }
            QLabel#moveInstruction {
                color: #55c9ff; font-size: 18px; font-weight: 700;
                min-height: 52px;
            }
            QLabel#guide {
                color: #aab5c2; background: #101720;
                border-radius: 8px; padding: 12px;
            }
            QLabel#preview {
                color: #6f7c8c; background: #080b0f;
                border: 1px solid #222c38; border-radius: 8px;
            }
            QFrame#panel {
                background: #151b23; border: 1px solid #252f3b;
                border-radius: 10px;
            }
            QLineEdit, QComboBox {
                background: #0f141b; border: 1px solid #303b49;
                border-radius: 7px; padding: 8px 10px;
            }
            QPushButton {
                background: #26303d; border: 1px solid #374454;
                border-radius: 7px; padding: 8px 15px;
            }
            QPushButton:hover { background: #303c4b; }
            QPushButton:disabled { color: #657080; background: #1b222c; }
            QPushButton#primaryButton {
                background: #1769d2; border-color: #2f7de0; font-weight: 700;
            }
            QPushButton#primaryButton:hover { background: #2277e3; }
            QProgressBar {
                color: #f3f7fb;
                background: #0e141b; border: 1px solid #303b49;
                border-radius: 6px; text-align: center; min-height: 22px;
            }
            QProgressBar::chunk { background: #28b76b; border-radius: 5px; }
            """
        )

    def _browse_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            os.getcwd(),
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )
        if path:
            self.source_edit.setText(path)
            self.mirror_checkbox.setChecked(False)

    def start_recognition(self):
        if self.worker is not None and self.worker.isRunning():
            return
        source = self.source_edit.text().strip()
        if not source:
            QMessageBox.warning(self, "视频源", "请输入摄像头编号或视频路径")
            return
        self.stack.setCurrentIndex(0)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.source_edit.setEnabled(False)
        self.performance_combo.setEnabled(False)
        self.latest_preview_frame_id = -1
        self.latest_preview_layer = -1
        self.latest_visual_frame_id = -1
        self.preview.clear_preview()
        self.live_viewer.reset_live_state()
        self.status_message.setText("正在初始化视频与视觉模块")
        self.face_progress.setValue(0)
        self.face_progress.setFormat("重建进度 0.0%")
        self.progress_stage_label.setText(
            "当前阶段：初始化视觉模块\n等待有效魔方面进入画面"
        )
        self.worker = RecognitionWorker(
            source,
            self.recording_directory,
            self.result_directory,
            camera_mirrored=self.mirror_checkbox.isChecked(),
            performance_mode=self.performance_combo.currentData(),
            camera_config=self.camera_config,
            parent=self,
        )
        self.worker.frame_ready.connect(self._update_preview)
        self.worker.visual_state_ready.connect(self._update_visual_state)
        self.worker.status_ready.connect(self._update_status)
        self.worker.reconstruction_complete.connect(
            self._show_reconstruction
        )
        self.worker.failed.connect(self._show_error)
        self.worker.capture_finished.connect(self._capture_finished)
        self.worker.start()

    def stop_recognition(self):
        if self.worker is not None:
            self.status_message.setText("正在停止并保存录制...")
            self.worker.stop()
            self.stop_button.setEnabled(False)

    def _update_preview(self, frame_id, layer, image):
        if frame_id < self.latest_preview_frame_id:
            return
        if (
            frame_id == self.latest_preview_frame_id
            and layer < self.latest_preview_layer
        ):
            return
        self.latest_preview_frame_id = frame_id
        self.latest_preview_layer = layer
        self.preview.set_frame(frame_id, image)

    def _update_visual_state(self, visual_state):
        frame_id = int(visual_state.get("frame_id", -1))
        if frame_id < self.latest_visual_frame_id:
            return
        self.latest_visual_frame_id = frame_id
        self.preview.set_overlay(visual_state.get("overlay", {}))
        live_state = visual_state.get("live_preview", {})
        self.live_viewer.set_live_state(
            live_state.get("facelets", {}),
            live_state.get("confidences", {}),
        )
        self.live_viewer.set_camera_pose(
            live_state.get("model_to_camera"),
            live_state.get("pose_confidence", 0.0),
        )

    def _update_status(self, status):
        self.preview.set_guidance(status.get("guidance_hint", ""))
        self.status_message.setText(
            status.get("message", "正在识别")
        )
        progress = float(status.get("progress_percent", 0.0))
        self.face_progress.setValue(
            int(status.get("progress_value", round(progress * 10.0)))
        )
        self.face_progress.setFormat(f"重建进度 {progress:.1f}%")
        self.progress_stage_label.setText(
            f"当前阶段：{status.get('progress_stage', '采集观测')}\n"
            f"{status.get('progress_detail', '等待有效魔方面进入画面')}"
        )
        self.observation_label.setText(
            f"有效观测: {status.get('accepted', 0)}"
        )
        self.candidate_label.setText(
            f"中心色候选: {status.get('faces', 0)} / 6"
        )
        self.validation_label.setText(
            f"最终校验: {status.get('validation', '正在积累可靠观测')}"
        )
        self.fps_label.setText(
            f"性能模式: {status.get('performance_mode', '均衡')} · "
            f"{status.get('tracking_state', 'LOST')} / "
            f"{status.get('frame_mode', 'full')}"
        )
        timings = status.get("stage_timings", {})
        timing_text = " · ".join(
            f"{name} {timings.get(name, {}).get('p50_ms', 0.0):.0f}/"
            f"{timings.get(name, {}).get('p95_ms', 0.0):.0f}"
            for name in ("feature", "grid", "flow", "fusion", "rebuild")
            if name in timings
        )
        self.performance_label.setText(
            f"采集 {status.get('capture_fps', 0.0):.1f} / "
            f"预览 {status.get('preview_fps', 0.0):.1f} / "
            f"识别 {status.get('vision_fps', 0.0):.1f} FPS\n"
            f"帧龄 {status.get('frame_age_ms', 0.0):.0f} ms · "
            f"视觉丢帧 {status.get('dropped_frames', 0)} · "
            f"录像队列 {status.get('recording_queue_length', 0):.0f}\n"
            f"阶段 p50/p95 ms: {timing_text or '-'}"
        )
        self.mode_label.setText(
            f"视觉模式: {status.get('mode', '-')}"
        )
        self.recording_label.setText(
            f"录制文件: {status.get('recording', '-')}\n"
            f"采集源: {status.get('capture_source', '-')}\n"
            f"采集格式: {status.get('capture_format', '-')}"
        )
        warning = status.get("capture_warning")
        if warning:
            self.status_message.setText(
                f"{self.status_message.text()}\n{warning}"
            )

    def _show_reconstruction(self, result, result_path):
        self.last_result = result
        self.solution_moves = []
        self.solution_animating = False
        self.viewer.set_result(result)
        self.start_solution_button.setText("开始还原")
        self.start_solution_button.setEnabled(True)
        self.solution_status.setText(
            "点击“开始还原”生成并演示复原步骤"
        )
        self.move_instruction.clear()
        self.previous_step_button.setEnabled(False)
        self.next_step_button.setEnabled(False)
        diagnostic = result["physical_diagnostic"]
        orientation = diagnostic["best_standard_orientation"]
        mirrored = orientation.get("mirrored_faces", [])
        mirrored_text = "、".join(mirrored) if mirrored else "无"
        pose = orientation.get("camera_pose") or {}
        visible_regions = {
            "left": "左侧",
            "right": "右侧",
            "up": "上侧",
            "down": "下侧",
        }
        visible_text = "、".join(
            visible_regions.get(region, region)
            for region in pose.get("visible_regions", [])
        ) or "仅主面"
        pose_text = (
            f"第 {pose['anchor_frame']} 帧 / "
            f"{pose['anchor_color']} 中心面 / 邻面位于{visible_text}"
            if pose
            else "未找到带邻面窄边的可靠观测"
        )
        preview_mirror_text = (
            "开启（3D 视图同步水平镜像）"
            if result.get("camera_mirrored", False)
            else "关闭"
        )
        self.result_summary.setText(
            "六个面已完整重建，并通过角块与棱块唯一性校验。\n\n"
            f"有效观测：{result['num_observations']}\n"
            f"物理冲突：{diagnostic['minimum_piece_errors']}\n"
            f"相邻色块约束："
            f"{orientation.get('partial_evidence_comparisons', 0)} 次\n"
            f"相机对齐锚点：{pose_text}\n"
            f"镜像预览：{preview_mirror_text}\n"
            f"面内反射校正：{mirrored_text}\n\n"
            f"状态文件：\n{result_path}"
        )
        self.stack.setCurrentIndex(1)
        self.preview.clear_overlay()

    def _start_solution(self):
        if self.last_result is None or self.solution_animating:
            return
        orientation = (
            self.last_result.get("physical_diagnostic", {})
            .get("best_standard_orientation")
            or {}
        )
        cube_string = orientation.get("cube_string", "")
        try:
            moves = solve_cube(cube_string)
        except (RuntimeError, ValueError) as error:
            QMessageBox.critical(
                self,
                "无法生成解法",
                f"当前重建状态无法求解：\n{error}",
            )
            return

        self.solution_moves = moves
        self.viewer.set_result(self.last_result)
        self.viewer.start_solution(moves)
        self.start_solution_button.setText("重新开始还原")
        if not moves:
            self.solution_status.setText("魔方已经处于还原状态")
            self.move_instruction.setText("无需执行旋转")

    def _solution_step_changed(self, index, total, next_move):
        if total <= 0:
            self.previous_step_button.setEnabled(False)
            self.next_step_button.setEnabled(False)
            return
        if index >= total:
            self.solution_status.setText(
                f"还原完成 · 共执行 {total} 步"
            )
            self.move_instruction.setText("魔方已还原")
        else:
            self.solution_status.setText(
                f"已完成 {index} / {total} 步 · "
                f"下一步 {index + 1}"
            )
            self.move_instruction.setText(
                f"{next_move}  ·  {move_description(next_move)}"
            )
        self._update_solution_buttons(index, total)

    def _solution_animation_changed(self, active):
        self.solution_animating = bool(active)
        if active:
            move = self.viewer.animation_move or ""
            self.solution_status.setText(
                f"正在执行 {move} · 可继续拖拽查看"
            )
        self._update_solution_buttons(
            self.viewer.solution_index,
            len(self.viewer.solution_moves),
        )

    def _update_solution_buttons(self, index, total):
        enabled = not self.solution_animating and total > 0
        self.previous_step_button.setEnabled(enabled and index > 0)
        self.next_step_button.setEnabled(enabled and index < total)
        self.start_solution_button.setEnabled(not self.solution_animating)

    def _show_error(self, message):
        QMessageBox.critical(self, "识别错误", message)
        self._capture_finished()

    def _capture_finished(self):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.source_edit.setEnabled(True)
        self.performance_combo.setEnabled(True)

    def _reset_for_next_capture(self):
        self.viewer.clear_solution()
        self.solution_moves = []
        self.solution_animating = False
        self.stack.setCurrentIndex(0)
        self.preview.clear_preview()
        self.live_viewer.reset_live_state()
        self.status_message.setText("等待开始")
        self.face_progress.setValue(0)
        self.face_progress.setFormat("重建进度 0.0%")
        self.progress_stage_label.setText(
            "当前阶段：采集观测\n等待有效魔方面进入画面"
        )
        self.observation_label.setText("有效观测: 0")
        self.candidate_label.setText("中心色候选: 0 / 6")
        self.validation_label.setText("最终校验: 等待稳定面")
        self.fps_label.setText("处理速度: 0.0 FPS")
        self.performance_label.setText(
            "采集 0.0 / 预览 0.0 / 识别 0.0 FPS\n帧龄 0 ms · 丢帧 0"
        )
        self.mode_label.setText("视觉模式: -")
        self.recording_label.setText("录制文件: -")

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(4000)
        event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default=default_source(),
        help="Camera index or video path",
    )
    parser.add_argument(
        "--profile",
        choices=("robust", "balanced", "fast"),
        default="balanced",
    )
    parser.add_argument("--camera-width", type=int, default=1280)
    parser.add_argument("--camera-height", type=int, default=720)
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--camera-fourcc", default="MJPG")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.getcwd(), "recordings"),
        help="Raw recording directory",
    )
    parser.add_argument(
        "--result-dir",
        default=None,
        help="Reconstructed state directory; defaults to output directory",
    )
    args = parser.parse_args()
    application = QApplication(sys.argv)
    application.setFont(QFont("WenQuanYi Micro Hei", 10))
    camera_config = CameraConfig(
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
        fourcc=args.camera_fourcc,
    )
    window = MainWindow(
        args.source,
        initial_profile=args.profile,
        camera_config=camera_config,
        recording_directory=args.output_dir,
        result_directory=args.result_dir,
    )
    window.show()
    sys.exit(application.exec_())


if __name__ == "__main__":
    main()
