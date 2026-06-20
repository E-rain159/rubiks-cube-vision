from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
import statistics
import threading
import time
from typing import Deque, Dict, Iterable


class PerformanceMode(str, Enum):
    ROBUST = "robust"
    BALANCED = "balanced"
    FAST = "fast"


@dataclass(frozen=True)
class PerformanceProfile:
    mode: PerformanceMode
    label: str
    description: str
    analysis_width: int
    keyframe_width: int
    detection_period: int
    particle_count: int
    tracking_weight: float
    max_tracking_age: int
    full_detection_timeout_ms: float
    global_search_interval_ms: float

    @property
    def always_detect(self) -> bool:
        return self.detection_period <= 1


PERFORMANCE_PROFILES: Dict[PerformanceMode, PerformanceProfile] = {
    PerformanceMode.ROBUST: PerformanceProfile(
        mode=PerformanceMode.ROBUST,
        label="鲁棒",
        description="每帧完整检测，800 宽，最高召回率",
        analysis_width=800,
        keyframe_width=800,
        detection_period=1,
        particle_count=24,
        tracking_weight=1.0,
        max_tracking_age=0,
        full_detection_timeout_ms=120.0,
        global_search_interval_ms=0.0,
    ),
    PerformanceMode.BALANCED: PerformanceProfile(
        mode=PerformanceMode.BALANCED,
        label="均衡",
        description="720 宽，完整检测与光流跟踪交替，默认推荐",
        analysis_width=720,
        keyframe_width=720,
        detection_period=3,
        particle_count=18,
        tracking_weight=0.6,
        max_tracking_age=4,
        full_detection_timeout_ms=200.0,
        global_search_interval_ms=900.0,
    ),
    PerformanceMode.FAST: PerformanceProfile(
        mode=PerformanceMode.FAST,
        label="极速",
        description="640 宽跟踪、720 宽关键帧，弱小面召回率可能下降",
        analysis_width=640,
        keyframe_width=720,
        detection_period=4,
        particle_count=12,
        tracking_weight=0.35,
        max_tracking_age=4,
        full_detection_timeout_ms=200.0,
        global_search_interval_ms=750.0,
    ),
}


def get_performance_profile(
    mode: PerformanceMode | PerformanceProfile | str | None,
) -> PerformanceProfile:
    if isinstance(mode, PerformanceProfile):
        return mode
    if mode is None:
        return PERFORMANCE_PROFILES[PerformanceMode.BALANCED]
    try:
        parsed = mode if isinstance(mode, PerformanceMode) else PerformanceMode(str(mode))
    except ValueError:
        parsed = PerformanceMode.BALANCED
    return PERFORMANCE_PROFILES[parsed]


class RollingPerformanceStats:
    """Thread-safe rolling timing/FPS statistics for the live pipeline."""

    def __init__(self, window: int = 180) -> None:
        self._window = max(30, int(window))
        self._lock = threading.Lock()
        self._stage_ms: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._window)
        )
        self._events: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._window)
        )
        self._gauges: Dict[str, float] = {}
        self._counters: Dict[str, int] = defaultdict(int)

    def record_stage(self, name: str, elapsed_ms: float) -> None:
        with self._lock:
            self._stage_ms[name].append(float(elapsed_ms))

    def record_event(self, name: str, timestamp: float | None = None) -> None:
        with self._lock:
            self._events[name].append(float(timestamp or time.monotonic()))

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = float(value)

    def increment(self, name: str, count: int = 1) -> None:
        with self._lock:
            self._counters[name] += int(count)

    @staticmethod
    def _fps(timestamps: Iterable[float]) -> float:
        values = list(timestamps)
        if len(values) < 2:
            return 0.0
        elapsed = values[-1] - values[0]
        return (len(values) - 1) / elapsed if elapsed > 1e-6 else 0.0

    @staticmethod
    def _percentile(values: Iterable[float], percentile: float) -> float:
        ordered = sorted(values)
        if not ordered:
            return 0.0
        position = (len(ordered) - 1) * percentile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction

    def snapshot(self) -> dict:
        with self._lock:
            stages = {
                name: {
                    "p50_ms": float(statistics.median(values)) if values else 0.0,
                    "p95_ms": self._percentile(values, 0.95),
                }
                for name, values in self._stage_ms.items()
            }
            fps = {f"{name}_fps": self._fps(values) for name, values in self._events.items()}
            return {
                **fps,
                **self._gauges,
                **self._counters,
                "stage_timings": stages,
            }
