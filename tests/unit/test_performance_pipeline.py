import time
import unittest
from unittest import mock

import cv2
import numpy as np

from rubiks_cube_vision.performance import (
    PerformanceMode,
    RollingPerformanceStats,
    get_performance_profile,
)
from rubiks_cube_vision.realtime_pipeline import (
    FramePacket,
    LatestFrameBuffer,
    RealtimeCapturePipeline,
)
from rubiks_cube_vision.vision_core import (
    VideoVisionProcessor,
    _find_neutral_face_grids,
    _grid_appearance,
)


class PerformancePipelineTests(unittest.TestCase):
    def test_pure_white_face_produces_neutral_grid(self):
        frame = np.full((300, 420, 3), 18, dtype=np.uint8)
        cv2.rectangle(frame, (150, 75), (270, 195), (185, 185, 185), -1)
        for position in (190, 230):
            cv2.line(frame, (position, 75), (position, 195), (110, 110, 110), 3)
        for position in (115, 155):
            cv2.line(frame, (150, position), (270, position), (110, 110, 110), 3)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        grids = _find_neutral_face_grids(frame, hsv)

        self.assertTrue(grids)
        self.assertGreaterEqual(grids[0]["bright_neutral_cells"], 8)
        self.assertTrue(grids[0]["neutral_face"])

    def test_chromatic_grid_does_not_require_black_sticker_borders(self):
        hsv = np.zeros((180, 240, 3), dtype=np.uint8)
        hsv[:, :, 0] = 60
        hsv[:, :, 1] = 180
        hsv[:, :, 2] = 190
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grid = {
            "H": np.array(
                [
                    [36.0, 0.0, 120.0],
                    [0.0, 36.0, 90.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "O": np.array([120.0, 90.0]),
            "S1": np.array([36.0, 0.0]),
            "S2": np.array([0.0, 36.0]),
        }

        appearance = _grid_appearance(
            frame, grid, gray=gray, hsv=hsv
        )

        self.assertLess(appearance["contrast"], 14.0)
        self.assertTrue(appearance["chromatic_valid"])
        self.assertTrue(appearance["valid"])

    def test_stickerless_mode_requires_repeated_chromatic_evidence(self):
        vision = VideoVisionProcessor(performance_profile="fast")
        candidate = {
            "full_face": {
                "rejection_reason": "low_grid_contrast",
                "chromatic_valid": True,
            }
        }

        self.assertFalse(vision._update_stickerless_mode(candidate))
        self.assertFalse(vision._update_stickerless_mode(candidate))
        self.assertFalse(vision.stickerless_mode)
        self.assertTrue(vision._update_stickerless_mode(candidate))
        self.assertTrue(vision.stickerless_mode)

    def test_stickerless_evidence_decays_after_unrelated_frame(self):
        vision = VideoVisionProcessor(performance_profile="fast")
        candidate = {
            "full_face": {
                "rejection_reason": "low_grid_contrast",
                "chromatic_valid": True,
            }
        }

        vision._update_stickerless_mode(candidate)
        vision._update_stickerless_mode({"full_face": {}})

        self.assertEqual(vision.chromatic_evidence_score, 0)
        self.assertFalse(vision.stickerless_mode)

    def test_grid_flow_tracks_texture_inside_stickerless_face(self):
        previous = np.full((240, 320), 180, dtype=np.uint8)
        for row in range(3):
            for column in range(3):
                x0 = 105 + column * 34
                y0 = 65 + row * 34
                shade = 50 + 20 * ((row + column) % 3)
                cv2.rectangle(
                    previous,
                    (x0, y0),
                    (x0 + 28, y0 + 28),
                    shade,
                    -1,
                )
        current = cv2.warpAffine(
            previous,
            np.float32([[1, 0, 17], [0, 1, 11]]),
            (320, 240),
        )
        grid = {
            "H": np.array(
                [
                    [34.0, 0.0, 148.0],
                    [0.0, 34.0, 108.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "O": np.array([148.0, 108.0]),
            "S1": np.array([34.0, 0.0]),
            "S2": np.array([0.0, 34.0]),
        }
        vision = VideoVisionProcessor(performance_profile="fast")
        vision.previous_gray = previous

        flow = vision._track_grid_motion(current, grid)

        self.assertIsNotNone(flow["transform"])
        self.assertGreaterEqual(flow["count"], 8)
        self.assertGreater(flow["quality"], 0.6)
        projected = cv2.perspectiveTransform(
            np.array([[[148.0, 108.0]]], dtype=np.float32),
            flow["transform"],
        )[0, 0]
        np.testing.assert_allclose(projected, [165.0, 119.0], atol=2.0)

    def test_balanced_is_default(self):
        profile = get_performance_profile(None)
        self.assertEqual(profile.mode, PerformanceMode.BALANCED)
        self.assertEqual(profile.analysis_width, 720)
        self.assertEqual(profile.keyframe_width, 720)
        self.assertGreater(profile.tracking_weight, 0.0)
        self.assertLess(profile.tracking_weight, 1.0)

    def test_latest_frame_buffer_discards_stale_frames(self):
        buffer = LatestFrameBuffer()
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        buffer.publish(FramePacket(1, time.monotonic(), frame))
        buffer.publish(FramePacket(2, time.monotonic(), frame))
        packet = buffer.get_after(-1, timeout=0.01)
        self.assertIsNotNone(packet)
        self.assertEqual(packet.frame_id, 2)
        self.assertEqual(buffer.dropped_frames, 1)

    def test_stop_does_not_release_capture_from_controlling_thread(self):
        capture = mock.Mock()
        pipeline = RealtimeCapturePipeline(
            capture=capture,
            recording_path="unused.mp4",
            source_fps=30.0,
            stats=RollingPerformanceStats(),
        )

        pipeline.stop()

        capture.release.assert_not_called()

    def test_capture_is_released_by_capture_thread(self):
        capture = mock.Mock()
        capture.read.return_value = (False, None)
        pipeline = RealtimeCapturePipeline(
            capture=capture,
            recording_path="unused.mp4",
            source_fps=30.0,
            stats=RollingPerformanceStats(),
        )

        pipeline.start()
        pipeline.join()

        capture.release.assert_called_once()
        self.assertFalse(pipeline.capture_thread_alive)

    def test_external_recorder_skips_opencv_writer_thread(self):
        capture = mock.Mock()
        capture.read.return_value = (False, None)
        pipeline = RealtimeCapturePipeline(
            capture=capture,
            recording_path="unused.avi",
            source_fps=30.0,
            stats=RollingPerformanceStats(),
            recording_managed_externally=True,
        )

        pipeline.start()
        pipeline.join()

        self.assertFalse(pipeline._writer_thread.is_alive())
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
