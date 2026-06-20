from __future__ import annotations

import argparse
import json
import statistics
import time

import cv2

from rubiks_cube_vision.live_session import LiveCubeSession
from rubiks_cube_vision.performance import get_performance_profile
from rubiks_cube_vision.vision_core import VideoVisionProcessor


EXPECTED_STATES = {
    "Screen Video2.mp4": (
        "FFRUUURFBLRUBRFFBRULDLFDLLUBBLRDURDFDLBRLDDBUFRLUBDDFB"
    ),
    "Screen Video3.mp4": (
        "UUDLULRBDRDLFRFBFDFRBDFULRLUFUDDLDBFBBURLBRRFBLRDBULUF"
    ),
}


def benchmark(video_path, mode="balanced", max_frames=0):
    profile = get_performance_profile(mode)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {video_path}")
    vision = VideoVisionProcessor(performance_profile=profile)
    session = LiveCubeSession()
    timings = []
    frame_modes = {"full": 0, "tracking": 0}
    result = None
    completion_frame = None
    frame_index = 0
    started = time.perf_counter()
    while not max_frames or frame_index < max_frames:
        ok, raw = capture.read()
        if not ok:
            break
        force_detection = vision.should_run_full_detection()
        width = (
            profile.keyframe_width
            if force_detection
            else profile.analysis_width
        )
        frame = cv2.resize(
            raw, (width, int(width * raw.shape[0] / raw.shape[1]))
        )
        vision.prepare_frame_shape(frame.shape)
        frame_started = time.perf_counter()
        _, observations, debug = vision.process(
            frame, force_detection=force_detection
        )
        timings.append((time.perf_counter() - frame_started) * 1000.0)
        frame_modes[debug.get("frame_mode", "full")] += 1
        for face in observations:
            face["frame_id"] = frame_index
            face["timestamp"] = frame_index / 30.0
        session.add_frame(frame_index, observations, debug)
        if session.should_attempt():
            result, _ = session.attempt_reconstruction(video_path)
            if result is not None:
                completion_frame = frame_index
                break
        frame_index += 1
    capture.release()
    elapsed = time.perf_counter() - started
    cube_string = None
    if result is not None:
        orientation = result["physical_diagnostic"]["best_standard_orientation"]
        cube_string = orientation["cube_string"]
    expected = EXPECTED_STATES.get(video_path.replace("\\", "/").split("/")[-1])
    ordered = sorted(timings)
    summary = {
        "video": video_path,
        "mode": profile.mode.value,
        "frames": len(timings),
        "completion_frame": completion_frame,
        "completed": result is not None,
        "cube_string": cube_string,
        "matches_expected": expected is None or cube_string == expected,
        "accepted_observations": len(session.observations),
        "mean_vision_ms": statistics.mean(timings) if timings else 0.0,
        "p95_vision_ms": (
            ordered[int(0.95 * (len(ordered) - 1))] if ordered else 0.0
        ),
        "effective_vision_fps": (
            1000.0 / statistics.mean(timings) if timings else 0.0
        ),
        "wall_seconds": elapsed,
        "frame_modes": frame_modes,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the CPU-only Rubik vision pipeline."
    )
    parser.add_argument("video")
    parser.add_argument(
        "--mode",
        choices=("robust", "balanced", "fast"),
        default="balanced",
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output")
    args = parser.parse_args()
    summary = benchmark(args.video, args.mode, args.max_frames)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
