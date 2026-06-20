import os
import tempfile
import unittest
from unittest import mock

import cv2

from rubiks_cube_vision.camera_source import (
    CameraConfig,
    open_capture,
    resolve_capture_source,
)


class FakeCapture:
    def __init__(self, source, backend):
        self.source = source
        self.backend = backend
        self.values = {
            cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*"MJPG")),
        }
        self.set_calls = []
        self.released = False

    def isOpened(self):
        return True

    def set(self, key, value):
        self.set_calls.append((key, value))
        self.values[key] = value
        return True

    def get(self, key):
        return self.values.get(key, 0.0)

    def release(self):
        self.released = True


class CameraSourceTests(unittest.TestCase):
    @mock.patch(
        "rubiks_cube_vision.camera_source.platform.system",
        return_value="Linux",
    )
    @mock.patch(
        "rubiks_cube_vision.camera_source.discover_linux_usb_camera",
        return_value="/dev/v4l/by-id/test-video-index0",
    )
    def test_linux_numeric_source_prefers_usb_camera(self, _discover, _system):
        source, is_camera = resolve_capture_source("0")
        self.assertEqual(source, "/dev/v4l/by-id/test-video-index0")
        self.assertTrue(is_camera)

    @mock.patch(
        "rubiks_cube_vision.camera_source.platform.system",
        return_value="Linux",
    )
    def test_linux_metadata_node_is_rejected(self, _system):
        with self.assertRaises(ValueError):
            resolve_capture_source("/dev/v4l/by-id/test-video-index1")

    @mock.patch(
        "rubiks_cube_vision.camera_source.platform.system",
        return_value="Windows",
    )
    def test_existing_video_file_is_not_camera(self, _system):
        handle, path = tempfile.mkstemp(suffix=".mp4")
        os.close(handle)
        try:
            source, is_camera = resolve_capture_source(path)
            self.assertEqual(source, path)
            self.assertFalse(is_camera)
        finally:
            os.unlink(path)

    @mock.patch(
        "rubiks_cube_vision.camera_source.platform.system",
        return_value="Linux",
    )
    @mock.patch(
        "rubiks_cube_vision.camera_source.cv2.VideoCapture",
        side_effect=FakeCapture,
    )
    def test_v4l2_camera_receives_requested_settings(
        self, video_capture, _system
    ):
        config = CameraConfig(
            width=1280,
            height=720,
            fps=30.0,
            fourcc="MJPG",
            buffer_size=1,
        )
        result = open_capture("/dev/video2", config)
        self.assertEqual(result.source, "/dev/video2")
        self.assertTrue(result.is_camera)
        self.assertEqual(result.warnings, [])
        self.assertEqual(
            video_capture.call_args.args,
            ("/dev/video2", cv2.CAP_V4L2),
        )
        configured_properties = {
            key for key, _value in result.capture.set_calls
        }
        self.assertIn(cv2.CAP_PROP_FRAME_WIDTH, configured_properties)
        self.assertIn(cv2.CAP_PROP_FRAME_HEIGHT, configured_properties)
        self.assertIn(cv2.CAP_PROP_FPS, configured_properties)
        self.assertIn(cv2.CAP_PROP_FOURCC, configured_properties)
        self.assertIn(cv2.CAP_PROP_BUFFERSIZE, configured_properties)

    @mock.patch(
        "rubiks_cube_vision.camera_source.platform.system",
        return_value="Linux",
    )
    @mock.patch(
        "rubiks_cube_vision.camera_source.shutil.which",
        return_value="/usr/bin/ffmpeg",
    )
    @mock.patch("rubiks_cube_vision.camera_source.FFmpegCameraCapture")
    def test_linux_camera_uses_direct_mjpeg_recording(
        self, ffmpeg_capture, _which, _system
    ):
        capture = FakeCapture("/dev/video2", cv2.CAP_V4L2)
        capture.recording_path = "/tmp/capture.avi"
        ffmpeg_capture.return_value = capture

        result = open_capture(
            "/dev/video2",
            CameraConfig(),
            recording_path="/tmp/capture.mp4",
        )

        self.assertTrue(result.records_internally)
        self.assertEqual(result.recording_path, "/tmp/capture.avi")
        ffmpeg_capture.assert_called_once()


if __name__ == "__main__":
    unittest.main()
