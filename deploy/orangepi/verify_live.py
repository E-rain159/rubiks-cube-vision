from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from PyQt5.QtCore import QCoreApplication, QTimer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rubiks_cube_vision.camera_source import CameraConfig, default_source
from rubiks_cube_vision.gui_app import RecognitionWorker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=default_source())
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--profile", choices=("robust", "balanced", "fast"), default="fast")
    parser.add_argument(
        "--recording-dir",
        default="~/Videos/RubiksCubeVision/recordings",
    )
    parser.add_argument(
        "--result-dir",
        default="~/Videos/RubiksCubeVision/results",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    app = QCoreApplication(sys.argv)
    worker = RecognitionWorker(
        source=args.source,
        recording_directory=str(Path(args.recording_dir).expanduser()),
        result_directory=str(Path(args.result_dir).expanduser()),
        camera_mirrored=True,
        performance_mode=args.profile,
        camera_config=CameraConfig(
            width=1280,
            height=720,
            fps=30.0,
            fourcc="MJPG",
        ),
    )
    started = time.monotonic()
    frame_counts = {"preview": 0, "visual": 0, "overlay": 0, "pose": 0}
    last_frame_ids = {"preview": -1, "visual": -1}
    out_of_order_frames = 0
    statuses = []
    failures = []
    completed = []
    stopped_at = None
    max_colored_facelets = 0

    def on_frame(frame_id, layer, _image):
        nonlocal out_of_order_frames
        del layer
        name = "preview"
        if frame_id <= last_frame_ids[name]:
            out_of_order_frames += 1
        last_frame_ids[name] = frame_id
        frame_counts[name] += 1

    def on_visual(state):
        nonlocal out_of_order_frames, max_colored_facelets
        frame_id = int(state.get("frame_id", -1))
        if frame_id <= last_frame_ids["visual"]:
            out_of_order_frames += 1
        last_frame_ids["visual"] = frame_id
        frame_counts["visual"] += 1
        if state.get("overlay", {}).get("polygons"):
            frame_counts["overlay"] += 1
        if (
            state.get("live_preview", {}).get("model_to_camera")
            is not None
        ):
            frame_counts["pose"] += 1
        facelets = state.get("live_preview", {}).get("facelets", {})
        max_colored_facelets = max(
            max_colored_facelets,
            sum(
                color is not None
                for values in facelets.values()
                for color in values
            ),
        )

    def stop_worker():
        nonlocal stopped_at
        stopped_at = time.monotonic()
        worker.stop()

    def force_quit():
        failures.append("worker did not stop within 10 seconds")
        app.quit()

    worker.frame_ready.connect(on_frame)
    worker.visual_state_ready.connect(on_visual)
    worker.status_ready.connect(lambda status: statuses.append(dict(status)))
    worker.failed.connect(failures.append)
    worker.reconstruction_complete.connect(
        lambda _result, path: completed.append(path)
    )
    worker.capture_finished.connect(app.quit)
    QTimer.singleShot(max(1, int(args.duration * 1000)), stop_worker)
    QTimer.singleShot(max(11000, int(args.duration * 1000) + 10000), force_quit)
    worker.start()
    app.exec_()
    if worker.isRunning():
        worker.stop()
        worker.wait(5000)

    ended = time.monotonic()
    last_status = statuses[-1] if statuses else {}
    summary = {
        "duration_seconds": ended - started,
        "requested_duration_seconds": args.duration,
        "profile": args.profile,
        "preview_frames": frame_counts["preview"],
        "visual_frames": frame_counts["visual"],
        "overlay_frames": frame_counts["overlay"],
        "pose_frames": frame_counts["pose"],
        "max_colored_facelets": max_colored_facelets,
        "out_of_order_frames": out_of_order_frames,
        "status_updates": len(statuses),
        "capture_fps": last_status.get("capture_fps", 0.0),
        "preview_fps": last_status.get("preview_fps", 0.0),
        "vision_fps": last_status.get("vision_fps", 0.0),
        "frame_age_ms": last_status.get("frame_age_ms", 0.0),
        "vision_frame_age_ms": last_status.get(
            "vision_frame_age_ms", 0.0
        ),
        "dropped_frames": last_status.get("dropped_frames", 0),
        "recording_dropped_frames": last_status.get(
            "recording_dropped_frames", 0
        ),
        "recording": last_status.get("recording"),
        "capture_format": last_status.get("capture_format"),
        "capture_warning": last_status.get("capture_warning"),
        "progress_percent": last_status.get("progress_percent", 0.0),
        "completed": completed,
        "failures": failures,
        "stop_latency_seconds": (
            ended - stopped_at if stopped_at is not None else None
        ),
        "stage_timings": last_status.get("stage_timings", {}),
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")

    healthy = (
        not failures
        and not completed
        and out_of_order_frames == 0
        and frame_counts["preview"] >= max(1, int(args.duration * 24))
        and frame_counts["visual"] >= max(1, int(args.duration * 8))
        and float(summary["capture_fps"]) >= 27.0
        and float(summary["preview_fps"]) >= 27.0
        and int(summary["recording_dropped_frames"]) == 0
        and float(summary["stop_latency_seconds"] or 99.0) < 5.0
    )
    raise SystemExit(0 if healthy else 1)


if __name__ == "__main__":
    main()
