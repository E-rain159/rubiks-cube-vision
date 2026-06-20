from __future__ import annotations

from dataclasses import dataclass
import glob
import os
import platform
from pathlib import Path
import select
import shutil
import signal
import subprocess
import time
from typing import Any

import cv2
import numpy as np


DEFAULT_USB_CAMERA = (
    "/dev/v4l/by-id/"
    "usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0"
)


@dataclass(frozen=True)
class CameraConfig:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    fourcc: str = "MJPG"
    buffer_size: int = 1


@dataclass
class CaptureHandle:
    capture: Any
    source: int | str
    is_camera: bool
    requested: CameraConfig
    actual_width: int
    actual_height: int
    actual_fps: float
    actual_fourcc: str
    warnings: list[str]
    records_internally: bool = False
    recording_path: str | None = None


class FFmpegCameraCapture:
    """V4L2 MJPEG capture with zero-transcode recording and raw frames."""

    def __init__(
        self,
        source: str,
        config: CameraConfig,
        recording_path: str,
    ) -> None:
        self.width = int(config.width)
        self.height = int(config.height)
        self.fps = float(config.fps)
        self.fourcc = config.fourcc.upper()
        self.frame_bytes = self.width * self.height * 3
        self.recording_path = str(Path(recording_path).with_suffix(".avi"))
        Path(self.recording_path).parent.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-thread_queue_size",
            "32",
            "-f",
            "v4l2",
            "-input_format",
            "mjpeg",
            "-video_size",
            f"{self.width}x{self.height}",
            "-framerate",
            f"{self.fps:g}",
            "-i",
            source,
            "-map",
            "0:v",
            "-c:v",
            "copy",
            "-r",
            f"{self.fps:g}",
            "-f",
            "avi",
            self.recording_path,
            "-map",
            "0:v",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.frame_bytes * 2,
        )
        time.sleep(0.15)

    def isOpened(self):
        return self.process.poll() is None and self.process.stdout is not None

    def read(self):
        if not self.isOpened():
            return False, None
        data = bytearray(self.frame_bytes)
        view = memoryview(data)
        offset = 0
        while offset < self.frame_bytes:
            count = self.process.stdout.readinto(view[offset:])
            if not count:
                return False, None
            offset += count
        frame = np.frombuffer(data, dtype=np.uint8).reshape(
            self.height, self.width, 3
        )
        return True, frame

    def set(self, _key, _value):
        return False

    def get(self, key):
        values = {
            cv2.CAP_PROP_FRAME_WIDTH: float(self.width),
            cv2.CAP_PROP_FRAME_HEIGHT: float(self.height),
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*self.fourcc)),
        }
        return values.get(key, 0.0)

    def release(self):
        if self.process.poll() is not None:
            return
        self.process.send_signal(signal.SIGINT)
        deadline = time.monotonic() + 5.0
        stdout = self.process.stdout
        while self.process.poll() is None and time.monotonic() < deadline:
            readable, _, _ = select.select([stdout], [], [], 0.2)
            if readable:
                chunk = os.read(stdout.fileno(), 1024 * 1024)
                if not chunk:
                    break
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=2.0)
        stdout.close()


def _is_linux() -> bool:
    return platform.system() == "Linux"


def _is_video_file(source: str) -> bool:
    path = Path(os.path.expanduser(source))
    return path.is_file() or path.suffix.lower() in {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".m4v",
        ".webm",
    }


def discover_linux_usb_camera() -> str | None:
    if os.path.exists(DEFAULT_USB_CAMERA):
        return DEFAULT_USB_CAMERA
    candidates = sorted(
        glob.glob("/dev/v4l/by-id/*video-index0")
        + glob.glob("/dev/v4l/by-path/*usb*video-index0")
    )
    return candidates[0] if candidates else None


def resolve_capture_source(source: int | str) -> tuple[int | str, bool]:
    if isinstance(source, int):
        if _is_linux():
            preferred = discover_linux_usb_camera()
            if preferred:
                return preferred, True
        return source, True

    text = os.path.expanduser(str(source).strip())
    if _is_video_file(text):
        return text, False
    if text.startswith("/dev/") or text.startswith("/dev/v4l/"):
        if "video-index1" in text or text.endswith("/video3"):
            raise ValueError(f"摄像头源是元数据节点，不能采集视频: {text}")
        return text, True
    if text.isdigit():
        if _is_linux():
            preferred = discover_linux_usb_camera()
            if preferred:
                return preferred, True
        return int(text), True
    return text, False


def _decode_fourcc(value: float) -> str:
    number = int(value)
    return "".join(chr((number >> (8 * index)) & 0xFF) for index in range(4))


def recording_fps(handle: CaptureHandle) -> float:
    fps = handle.actual_fps
    if (
        handle.is_camera
        and not 0.85 * handle.requested.fps
        <= fps
        <= 1.15 * handle.requested.fps
    ):
        fps = handle.requested.fps
    return fps if 5.0 <= fps <= 120.0 else 30.0


def open_capture(
    source: int | str,
    config: CameraConfig | None = None,
    recording_path: str | None = None,
) -> CaptureHandle:
    requested = config or CameraConfig()
    resolved, is_camera = resolve_capture_source(source)
    use_direct_recording = (
        _is_linux()
        and is_camera
        and recording_path is not None
        and requested.fourcc.upper() == "MJPG"
        and shutil.which("ffmpeg") is not None
    )
    if use_direct_recording:
        capture = FFmpegCameraCapture(
            str(resolved), requested, recording_path
        )
    else:
        backend = cv2.CAP_V4L2 if _is_linux() and is_camera else cv2.CAP_ANY
        capture = cv2.VideoCapture(resolved, backend)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"无法打开视频源: {resolved}")

    if is_camera and not use_direct_recording:
        fourcc = requested.fourcc.upper()[:4].ljust(4)
        capture.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*fourcc),
        )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, requested.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, requested.height)
        capture.set(cv2.CAP_PROP_FPS, requested.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, requested.buffer_size)

    actual_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    actual_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
    actual_fourcc = _decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC)).strip("\x00")
    warnings = []
    if is_camera:
        if (actual_width, actual_height) != (
            requested.width,
            requested.height,
        ):
            warnings.append(
                "摄像头分辨率未达到请求值: "
                f"{actual_width}x{actual_height}，"
                f"请求 {requested.width}x{requested.height}"
            )
        if not 0.85 * requested.fps <= actual_fps <= 1.15 * requested.fps:
            warnings.append(
                f"摄像头帧率为 {actual_fps:.1f} FPS，"
                f"请求 {requested.fps:.1f} FPS"
            )
        if actual_fourcc and actual_fourcc.upper() != requested.fourcc.upper():
            warnings.append(
                f"摄像头格式为 {actual_fourcc}，请求 {requested.fourcc}"
            )

    return CaptureHandle(
        capture=capture,
        source=resolved,
        is_camera=is_camera,
        requested=requested,
        actual_width=actual_width,
        actual_height=actual_height,
        actual_fps=actual_fps,
        actual_fourcc=actual_fourcc,
        warnings=warnings,
        records_internally=use_direct_recording,
        recording_path=(
            capture.recording_path if use_direct_recording else recording_path
        ),
    )


def default_source() -> str:
    if _is_linux():
        return discover_linux_usb_camera() or "0"
    return "0"
