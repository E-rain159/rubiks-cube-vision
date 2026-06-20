from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rubiks_cube_vision.camera_source import (
    CameraConfig,
    default_source,
    open_capture,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=default_source())
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="MJPG")
    args = parser.parse_args()

    handle = open_capture(
        args.source,
        CameraConfig(
            width=args.width,
            height=args.height,
            fps=args.fps,
            fourcc=args.fourcc,
        ),
    )
    timestamps = []
    failures = 0
    shape = None
    started = time.monotonic()
    try:
        while len(timestamps) < args.frames:
            ok, frame = handle.capture.read()
            now = time.monotonic()
            if not ok or frame is None:
                failures += 1
                if failures > 10:
                    break
                continue
            shape = tuple(int(value) for value in frame.shape)
            timestamps.append(now)
    finally:
        handle.capture.release()

    elapsed = time.monotonic() - started
    intervals = [
        second - first
        for first, second in zip(timestamps, timestamps[1:])
        if second > first
    ]
    measured_fps = (
        (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
        if len(timestamps) >= 2
        else 0.0
    )
    summary = {
        "source": str(handle.source),
        "requested": {
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "fourcc": args.fourcc,
        },
        "actual": {
            "width": handle.actual_width,
            "height": handle.actual_height,
            "fps": handle.actual_fps,
            "fourcc": handle.actual_fourcc,
        },
        "captured_frames": len(timestamps),
        "failures": failures,
        "elapsed_seconds": elapsed,
        "measured_fps": measured_fps,
        "p95_interval_ms": (
            sorted(intervals)[int(0.95 * (len(intervals) - 1))] * 1000.0
            if intervals
            else 0.0
        ),
        "mean_interval_ms": (
            statistics.mean(intervals) * 1000.0 if intervals else 0.0
        ),
        "frame_shape": shape,
        "warnings": handle.warnings,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if (
        len(timestamps) != args.frames
        or failures
        or measured_fps < 29.0
        or shape != (args.height, args.width, 3)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
