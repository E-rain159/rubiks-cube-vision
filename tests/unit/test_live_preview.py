import time
import unittest
from unittest import mock

import cv2
import numpy as np
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication

from rubiks_cube_vision.live_preview import (
    LivePreviewController,
    OPENCV_TO_VIEWER,
    _blend_rotation,
    _face_object_corners,
    _observation_outer_corners,
    build_overlay_payload,
)
from rubiks_cube_vision.cube_solver import FACE_BASIS
from rubiks_cube_vision.preview_widget import CameraPreviewWidget
from rubiks_cube_vision.gui_app import MainWindow


PROTOTYPES = {
    "white": [220, 128, 128],
    "yellow": [210, 118, 195],
    "red": [105, 185, 155],
    "orange": [165, 180, 175],
    "green": [125, 82, 150],
    "blue": [95, 150, 72],
}


def preview_face(confidence=0.8, support=5):
    colors = [
        "white",
        "red",
        "green",
        "blue",
        "white",
        "orange",
        "yellow",
        "green",
        "red",
    ]
    votes = []
    names = list(PROTOTYPES)
    for color in colors:
        row = [0.01] * 6
        row[names.index(color)] = 1.0
        votes.append(row)
    return {
        "faces": {
            "U": {
                "center_name": "white",
                "state_names": colors,
                "confidence": [confidence] * 9,
                "cell_observations": [support] * 9,
                "accepted_observations": 8,
                "confirmed": True,
                "votes": votes,
            }
        },
        "color_prototypes_lab": PROTOTYPES,
    }


class LivePreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_low_confidence_cells_remain_black(self):
        controller = LivePreviewController()
        controller.update_reconstruction(preview_face(confidence=0.4))
        state = controller.state
        self.assertEqual(state.facelets["U"][4], "white")
        self.assertTrue(
            all(
                color is None
                for index, color in enumerate(state.facelets["U"])
                if index != 4
            )
        )

    def test_confirmed_face_is_not_replaced_by_small_confidence_change(self):
        controller = LivePreviewController()
        first = preview_face(confidence=0.70)
        controller.update_reconstruction(first)
        replacement = preview_face(confidence=0.76)
        replacement["faces"]["U"]["state_names"][0] = "blue"
        controller.update_reconstruction(replacement)
        self.assertEqual(
            controller.raw_faces["U"]["state_names"][0], "white"
        )

    def test_synthetic_face_produces_camera_pose(self):
        controller = LivePreviewController()
        controller.update_reconstruction(preview_face())
        object_points = np.asarray(
            _face_object_corners("U"), dtype=np.float64
        )
        camera = np.array(
            [[760.0, 0.0, 400.0], [0.0, 760.0, 300.0], [0, 0, 1]],
            dtype=np.float64,
        )
        rvec = np.array(
            [[-np.pi / 2.0 + 0.12], [0.08], [0.03]],
            dtype=np.float64,
        )
        tvec = np.array([[0.0], [0.0], [7.0]], dtype=np.float64)
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera, np.zeros(4)
        )
        source = np.array(
            [[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(
            source, projected.reshape(-1, 2).astype(np.float32)
        )
        colors = preview_face()["faces"]["U"]["state_names"]
        observation = {
            "source": "full_face",
            "lab_colors": [PROTOTYPES[color] for color in colors],
            "H": homography,
            "O": np.array([400.0, 300.0]),
            "S1": np.array([100.0, 0.0]),
            "S2": np.array([0.0, 100.0]),
        }
        state = controller.update_frame(
            [observation], (600, 800, 3), 10, time.monotonic()
        )
        self.assertIsNotNone(state["model_to_camera"])
        self.assertGreater(state["pose_confidence"], 0.0)
        self.assertEqual(state["facelets"]["U"][0], "white")
        visible_normal = (
            np.asarray(state["model_to_camera"])
            @ np.asarray(FACE_BASIS["U"][0], dtype=float)
        )
        self.assertGreater(visible_normal[2], 0.0)

    def test_unconfirmed_center_face_can_drive_live_pose(self):
        controller = LivePreviewController()
        controller.update_reconstruction(
            {
                "faces": {},
                "color_prototypes_lab": PROTOTYPES,
            }
        )
        object_points = np.asarray(
            _face_object_corners("R"), dtype=np.float64
        )
        camera = np.array(
            [[760.0, 0.0, 400.0], [0.0, 760.0, 300.0], [0, 0, 1]],
            dtype=np.float64,
        )
        camera_rotation = np.array(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        )
        rvec, _ = cv2.Rodrigues(camera_rotation)
        tvec = np.array([[0.0], [0.0], [7.0]], dtype=np.float64)
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera, np.zeros(4)
        )
        source = np.array(
            [[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(
            source, projected.reshape(-1, 2).astype(np.float32)
        )
        observation = {
            "source": "full_face",
            "lab_colors": [PROTOTYPES["green"]] * 9,
            "H": homography,
            "O": np.array([400.0, 300.0]),
            "S1": np.array([100.0, 0.0]),
            "S2": np.array([0.0, 100.0]),
        }

        state = controller.update_frame(
            [observation], (600, 800, 3), 10, time.monotonic()
        )

        self.assertIsNotNone(state["model_to_camera"])
        self.assertGreater(state["pose_confidence"], 0.0)
        visible_normal = (
            np.asarray(state["model_to_camera"])
            @ np.asarray(FACE_BASIS["R"][0], dtype=float)
        )
        self.assertGreater(visible_normal[2], 0.0)

    def test_opencv_camera_axis_maps_visible_green_face_forward(self):
        camera_rotation = np.array(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        )
        viewer_rotation = OPENCV_TO_VIEWER @ camera_rotation
        green_normal = np.asarray(FACE_BASIS["R"][0], dtype=float)
        blue_normal = np.asarray(FACE_BASIS["L"][0], dtype=float)
        self.assertGreater((viewer_rotation @ green_normal)[2], 0.0)
        self.assertLess((viewer_rotation @ blue_normal)[2], 0.0)

    def test_face_transform_reorders_pose_corners(self):
        observation = {
            "H": np.array(
                [[20.0, 0.0, 100.0], [0.0, 20.0, 80.0], [0.0, 0.0, 1.0]]
            )
        }
        original = _observation_outer_corners(observation, transform=0)
        rotated = _observation_outer_corners(observation, transform=1)
        np.testing.assert_allclose(rotated[0], original[3])
        np.testing.assert_allclose(rotated[1], original[0])

    def test_non_finite_rotation_is_ignored(self):
        controller = LivePreviewController()
        controller._accept_rotation(np.eye(3), 0.8, 1.0)
        previous = controller.rotation.copy()
        controller._accept_rotation(
            np.full((3, 3), np.nan), 0.9, 2.0
        )
        np.testing.assert_allclose(controller.rotation, previous)

    def test_svd_failure_keeps_previous_rotation(self):
        previous = np.eye(3)
        original_svd = np.linalg.svd
        calls = 0

        def fail_blended_svd(matrix):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise np.linalg.LinAlgError("did not converge")
            return original_svd(matrix)

        with mock.patch(
            "rubiks_cube_vision.live_preview.np.linalg.svd",
            side_effect=fail_blended_svd,
        ):
            blended = _blend_rotation(previous, previous, 0.28)
        np.testing.assert_allclose(blended, previous)

    def test_non_finite_projection_does_not_raise(self):
        controller = LivePreviewController()
        controller.update_reconstruction(preview_face())
        colors = preview_face()["faces"]["U"]["state_names"]
        observation = {
            "source": "full_face",
            "lab_colors": [PROTOTYPES[color] for color in colors],
            "H": np.full((3, 3), np.nan),
            "O": np.array([400.0, 300.0]),
            "S1": np.array([100.0, 0.0]),
            "S2": np.array([0.0, 100.0]),
        }
        state = controller.update_frame(
            [observation], (600, 800, 3), 11, time.monotonic()
        )
        self.assertIsNone(state["model_to_camera"])

    def test_overlay_metadata_and_expiry(self):
        observation = {
            "source": "full_face",
            "visible_mask": [True] + [False] * 8,
            "polygons": [
                np.array(
                    [[10, 10], [30, 10], [30, 30], [10, 30]],
                    dtype=np.float32,
                )
            ]
            + [np.zeros((4, 2), dtype=np.float32)] * 8,
        }
        overlay = build_overlay_payload(
            [observation], (100, 200, 3), 4, 1.0, "LOCKED", "full"
        )
        self.assertEqual(overlay["polygons"][0]["kind"], "detected")
        widget = CameraPreviewWidget()
        widget.set_overlay(overlay)
        self.assertIsNotNone(widget.overlay)
        widget.overlay_groups = {
            source: (items, received_at - 0.36)
            for source, (items, received_at)
            in widget.overlay_groups.items()
        }
        widget._expire_overlay()
        self.assertIsNone(widget.overlay)

    def test_overlay_contains_primary_and_secondary_faces(self):
        polygon = np.array(
            [[10, 10], [30, 10], [30, 30], [10, 30]],
            dtype=np.float32,
        )
        observations = [
            {
                "source": source,
                "visible_mask": [True] + [False] * 8,
                "polygons": [polygon] + [np.zeros((4, 2))] * 8,
            }
            for source in ("full_face", "secondary_face_1")
        ]

        overlay = build_overlay_payload(
            observations, (100, 200, 3), 4, 1.0, "LOCKED", "full"
        )

        self.assertEqual(len(overlay["polygons"]), 2)

    def test_secondary_overlay_survives_primary_only_update(self):
        polygon = np.array(
            [[10, 10], [30, 10], [30, 30], [10, 30]],
            dtype=np.float32,
        )
        widget = CameraPreviewWidget()
        first = build_overlay_payload(
            [
                {
                    "source": source,
                    "visible_mask": [True] + [False] * 8,
                    "polygons": [polygon] + [np.zeros((4, 2))] * 8,
                }
                for source in ("full_face", "secondary_face_1")
            ],
            (100, 200, 3),
            4,
            1.0,
            "LOCKED",
            "full",
        )
        primary_only = build_overlay_payload(
            [
                {
                    "source": "full_face",
                    "visible_mask": [True] + [False] * 8,
                    "polygons": [polygon] + [np.zeros((4, 2))] * 8,
                }
            ],
            (100, 200, 3),
            5,
            1.1,
            "LOCKED",
            "tracking",
        )

        widget.set_overlay(first)
        widget.set_overlay(primary_only)

        sources = {
            item.get("source")
            for item in widget.overlay["polygons"]
        }
        self.assertEqual(sources, {"full_face", "secondary_face_1"})

    def test_newest_frame_wins(self):
        widget = CameraPreviewWidget()
        image = QImage(2, 2, QImage.Format_RGB888)
        widget.set_frame(5, image)
        widget.set_frame(4, QImage(3, 3, QImage.Format_RGB888))
        self.assertEqual(widget.frame_id, 5)
        self.assertEqual(widget.image.width(), 2)

    def test_guidance_label_is_updated_and_cleared(self):
        widget = CameraPreviewWidget()

        widget.set_guidance("请展示橙面")
        self.assertEqual(widget.guidance_label.text(), "请展示橙面")
        self.assertFalse(widget.guidance_label.isHidden())

        widget.clear_preview()
        self.assertEqual(widget.guidance_label.text(), "")
        self.assertTrue(widget.guidance_label.isHidden())

    def test_live_viewer_mirror_follows_preview_checkbox(self):
        window = MainWindow(initial_source="0")
        window.mirror_checkbox.setChecked(True)
        self.assertTrue(window.live_viewer.preview_mirrored)
        window.mirror_checkbox.setChecked(False)
        self.assertFalse(window.live_viewer.preview_mirrored)
        window.close()


if __name__ == "__main__":
    unittest.main()
