from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from .performance import RollingPerformanceStats


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    timestamp: float
    frame: np.ndarray


class LatestFrameBuffer:
    """Single-slot buffer that replaces stale vision frames."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._packet: Optional[FramePacket] = None
        self._last_consumed_id = -1
        self._closed = False
        self.dropped_frames = 0

    def publish(self, packet: FramePacket) -> None:
        with self._condition:
            if (
                self._packet is not None
                and self._packet.frame_id > self._last_consumed_id
            ):
                self.dropped_frames += 1
            self._packet = packet
            self._condition.notify_all()

    def get_after(
        self, last_frame_id: int, timeout: float = 0.1
    ) -> Optional[FramePacket]:
        deadline = time.monotonic() + timeout
        with self._condition:
            while not self._closed:
                if self._packet is not None and self._packet.frame_id > last_frame_id:
                    self._last_consumed_id = self._packet.frame_id
                    return self._packet
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            if self._packet is not None and self._packet.frame_id > last_frame_id:
                self._last_consumed_id = self._packet.frame_id
                return self._packet
            return None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class RealtimeCapturePipeline:
    """Capture and recording threads isolated from vision processing."""

    _STOP = object()

    def __init__(
        self,
        capture: cv2.VideoCapture,
        recording_path: str,
        source_fps: float,
        stats: RollingPerformanceStats,
        preview_callback: Optional[Callable[[FramePacket], None]] = None,
        throttle_file: bool = False,
        recording_queue_size: int = 300,
        recording_managed_externally: bool = False,
    ) -> None:
        self.capture = capture
        self.recording_path = recording_path
        self.source_fps = source_fps if source_fps > 1.0 else 30.0
        self.stats = stats
        self.preview_callback = preview_callback
        self.throttle_file = throttle_file
        self.recording_managed_externally = recording_managed_externally
        self.latest = LatestFrameBuffer()
        self.recording_queue: queue.Queue[FramePacket | object] = queue.Queue(
            maxsize=max(30, recording_queue_size)
        )
        self.stop_event = threading.Event()
        self.eof_event = threading.Event()
        self.error: Optional[BaseException] = None
        self.recording_dropped = 0
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="cube-capture", daemon=True
        )
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="cube-recorder", daemon=True
        )

    def start(self) -> None:
        if not self.recording_managed_externally:
            self._writer_thread.start()
        self._capture_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.latest.close()

    def join(self, timeout: float = 3.0) -> None:
        self._capture_thread.join(timeout)
        if not self.recording_managed_externally:
            self._writer_thread.join(timeout)

    @property
    def capture_thread_alive(self) -> bool:
        return self._capture_thread.is_alive()

    def _capture_loop(self) -> None:
        frame_id = 0
        next_frame_time = time.monotonic()
        try:
            while not self.stop_event.is_set():
                if self.throttle_file:
                    delay = next_frame_time - time.monotonic()
                    if delay > 0:
                        time.sleep(min(delay, 0.02))
                        continue
                ok, frame = self.capture.read()
                if not ok:
                    break
                timestamp = time.monotonic()
                packet = FramePacket(frame_id=frame_id, timestamp=timestamp, frame=frame)
                self.latest.publish(packet)
                self.stats.record_event("capture", timestamp)
                self.stats.set_gauge("vision_queue_length", 1.0)
                if self.preview_callback is not None:
                    self.preview_callback(packet)
                if self.recording_managed_externally:
                    self.stats.record_event("recording", timestamp)
                    self.stats.set_gauge("recording_queue_length", 0.0)
                else:
                    try:
                        self.recording_queue.put_nowait(packet)
                    except queue.Full:
                        self.recording_dropped += 1
                        self.stats.increment("recording_dropped_frames")
                frame_id += 1
                if self.throttle_file:
                    next_frame_time += 1.0 / self.source_fps
                    if next_frame_time < timestamp - 0.25:
                        next_frame_time = timestamp
        except BaseException as exc:
            self.error = exc
        finally:
            # VideoCapture is owned and released by the thread that reads it.
            # Some V4L2 backends abort if another thread releases an active
            # capture object.
            self.capture.release()
            self.eof_event.set()
            self.latest.close()
            if not self.recording_managed_externally:
                try:
                    self.recording_queue.put(self._STOP, timeout=0.5)
                except queue.Full:
                    pass

    def _writer_loop(self) -> None:
        writer: Optional[cv2.VideoWriter] = None
        try:
            while True:
                try:
                    item = self.recording_queue.get(timeout=0.2)
                except queue.Empty:
                    if self.eof_event.is_set() or self.stop_event.is_set():
                        break
                    continue
                if item is self._STOP:
                    break
                packet = item
                if writer is None:
                    height, width = packet.frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        self.recording_path,
                        fourcc,
                        self.source_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            f"无法创建录像文件: {self.recording_path}"
                        )
                writer.write(packet.frame)
                self.stats.record_event("recording", time.monotonic())
                self.stats.set_gauge(
                    "recording_queue_length", float(self.recording_queue.qsize())
                )
        except BaseException as exc:
            self.error = self.error or exc
        finally:
            if writer is not None:
                writer.release()
