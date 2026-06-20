import glob
import json
import os
import time
from collections import Counter

import cv2
import numpy as np

from rubiks_cube_vision.cube_tracker import CubeTracker
from rubiks_cube_vision.vision_core import VideoVisionProcessor


def _json_converter(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def run_pipeline(video_path, output_dir, num_frames=50):
    os.makedirs(output_dir, exist_ok=True)
    for pattern in ("*.jpg", "*.json"):
        for path in glob.glob(os.path.join(output_dir, pattern)):
            os.remove(path)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Unable to read frames from {video_path}")

    sample_indices = set(
        np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    )
    tracker = CubeTracker()
    vision = VideoVisionProcessor()
    modes = Counter()
    processed = 0
    found = 0
    missed_run = 0
    max_missed_run = 0
    max_missed_run_after_lock = 0
    first_detection_frame = None
    started = time.perf_counter()

    for frame_index in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(
            frame, (800, int(800 * frame.shape[0] / frame.shape[1]))
        )
        result, observations, debug = vision.process(frame)
        processed += 1
        mode = debug["full_face"]["mode"]
        modes[mode] += 1
        if debug["full_face"]["found"]:
            found += 1
            if first_detection_frame is None:
                first_detection_frame = frame_index
            missed_run = 0
        else:
            missed_run += 1
            max_missed_run = max(max_missed_run, missed_run)
            if first_detection_frame is not None:
                max_missed_run_after_lock = max(
                    max_missed_run_after_lock, missed_run
                )
        if observations:
            tracker.update(observations)

        if frame_index not in sample_indices:
            continue

        debug["tracker"] = {
            "observed": tracker.get_observed_facelets_count(),
            "anchored": tracker.get_anchored_facelets_count(),
            "confirmed": tracker.get_confirmed_facelets_count(),
            "clusters": len(tracker.color_clusters),
            "hypotheses": len(tracker.hypotheses),
        }
        lines = [
            f"Observed: {debug['tracker']['observed']}/54",
            f"Anchored: {debug['tracker']['anchored']}/54",
            f"Confirmed: {debug['tracker']['confirmed']}/54",
            f"Clusters: {debug['tracker']['clusters']}/6",
            f"Mode: {debug['full_face']['mode']}",
        ]
        for index, text in enumerate(lines):
            cv2.putText(
                result,
                text,
                (20, 30 + 30 * index),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )

        stem = f"frame_{frame_index:04d}"
        cv2.imwrite(os.path.join(output_dir, f"{stem}.jpg"), result)
        with open(
            os.path.join(output_dir, f"{stem}.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(debug, handle, indent=2, default=_json_converter)

    cap.release()
    elapsed = time.perf_counter() - started
    summary = {
        "frames": processed,
        "detections": found,
        "detection_rate": found / max(processed, 1),
        "max_consecutive_misses": max_missed_run,
        "first_detection_frame": first_detection_frame,
        "max_consecutive_misses_after_lock": max_missed_run_after_lock,
        "milliseconds_per_frame": 1000.0 * elapsed / max(processed, 1),
        "modes": dict(modes),
        "tracker": {
            "observed": tracker.get_observed_facelets_count(),
            "anchored": tracker.get_anchored_facelets_count(),
            "confirmed": tracker.get_confirmed_facelets_count(),
            "clusters": len(tracker.color_clusters),
        },
    }
    with open(
        os.path.join(output_dir, "summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
    print(
        f"Pipeline complete: {processed} frames processed, "
        f"{len(sample_indices)} samples saved, "
        f"detection rate {summary['detection_rate']:.1%}, "
        f"{summary['milliseconds_per_frame']:.1f} ms/frame."
    )
    return summary


if __name__ == "__main__":
    run_pipeline("Screen Video.mp4", "tests/results")
