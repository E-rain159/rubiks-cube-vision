import unittest

from rubiks_cube_vision.camera_source import (
    CameraConfig,
    CaptureHandle,
    recording_fps,
)


class LiveConfigurationTests(unittest.TestCase):
    def test_requested_camera_fps_is_valid_recording_fallback(self):
        config = CameraConfig(fps=30.0)
        handle = CaptureHandle(
            capture=None,
            source="/dev/video2",
            is_camera=True,
            requested=config,
            actual_width=1280,
            actual_height=720,
            actual_fps=60.0,
            actual_fourcc="MJPG",
            warnings=[],
        )
        self.assertEqual(recording_fps(handle), 30.0)


if __name__ == "__main__":
    unittest.main()
