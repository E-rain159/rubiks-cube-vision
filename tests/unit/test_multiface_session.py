import unittest

from rubiks_cube_vision.live_session import LiveCubeSession
from rubiks_cube_vision.vision_core import _grid_adjacency_error


def _face(source, visible_indices, matched_facelets, contrast):
    visible_mask = [index in visible_indices for index in range(9)]
    return {
        "source": source,
        "visible_mask": visible_mask,
        "lab_colors": [
            [180.0, 128.0 + index, 128.0]
            if visible
            else None
            for index, visible in enumerate(visible_mask)
        ],
        "confidences": [0.9 if visible else 0.0 for visible in visible_mask],
        "S1": [30.0, 0.0],
        "S2": [0.0, 30.0],
        "quality": 0.92,
        "plane_consistency": 0.93,
        "plane_outliers": 0,
        "area_consistency": 0.80,
        "center_residual": 0.04,
        "matched_facelets": matched_facelets,
        "appearance_contrast": contrast,
    }


class MultiFaceSessionTests(unittest.TestCase):
    def test_guidance_prioritizes_missing_face(self):
        preview = {
            "faces": {
                face: {"confirmed": True, "confidence": [0.9] * 9}
                for face in ("U", "R", "F", "D", "L")
            }
        }

        hint = LiveCubeSession._guidance_hint(preview)

        self.assertEqual(hint, "请展示橙面")

    def test_guidance_requests_weak_non_opposite_junction(self):
        preview = {
            "faces": {
                face: {
                    "confirmed": True,
                    "confidence": [confidence] * 9,
                    "cell_observations": [5] * 9,
                }
                for face, confidence in {
                    "U": 0.9,
                    "R": 0.55,
                    "F": 0.60,
                    "D": 0.88,
                    "L": 0.58,
                    "B": 0.85,
                }.items()
            }
        }

        hint = LiveCubeSession._guidance_hint(
            preview, validation_stage=2
        )

        self.assertEqual(hint, "请展示绿红交界面")

    def test_progress_is_fine_grained_and_never_moves_backward(self):
        session = LiveCubeSession(minimum_observations=100)
        session.observations = [{} for _ in range(37)]

        collecting = session.progress_snapshot()
        self.assertEqual(collecting["progress_value"], 56)
        self.assertAlmostEqual(
            collecting["progress_percent"], 5.55, places=2
        )

        validating = session._progress(
            6,
            4,
            "正在校验",
            progress_stage="物理校验",
            validation_stage=2,
        )
        regressed = session._progress(
            3,
            2,
            "观测波动",
            progress_stage="覆盖六个面",
            validation_stage=0,
        )
        self.assertGreater(validating["progress_value"], 56)
        self.assertEqual(
            regressed["progress_value"], validating["progress_value"]
        )

        complete = session._progress(
            6,
            6,
            "完成",
            complete=True,
            progress_stage="重建完成",
            validation_stage=4,
        )
        self.assertEqual(complete["progress_value"], 1000)

    def test_grid_adjacency_rejects_floating_face(self):
        primary = {
            "O": [0.0, 0.0],
            "S1": [10.0, 0.0],
            "S2": [0.0, 10.0],
            "H": None,
        }
        adjacent = {
            "O": [30.0, 0.0],
            "S1": [10.0, 0.0],
            "S2": [0.0, 10.0],
            "H": None,
        }
        floating = {
            "O": [80.0, 0.0],
            "S1": [10.0, 0.0],
            "S2": [0.0, 10.0],
            "H": None,
        }

        self.assertLess(_grid_adjacency_error(primary, adjacent), 0.01)
        self.assertGreater(_grid_adjacency_error(primary, floating), 1.20)

    def test_one_frame_stores_primary_and_secondary_faces(self):
        primary = _face("full_face", set(range(9)), 9, 45.0)
        secondary_one = _face(
            "secondary_face_1", set(range(8)), 8, 35.0
        )
        secondary_two = _face(
            "secondary_face_2", {0, 1, 3, 4, 6, 7}, 6, 24.0
        )
        session = LiveCubeSession()

        accepted = session.add_frame(
            12,
            [primary, secondary_one, secondary_two],
            {"full_face": {"appearance_contrast": 45.0, "mode": "detected"}},
        )

        self.assertTrue(accepted)
        self.assertEqual(
            [item["source"] for item in session.observations],
            ["full_face", "secondary_face_1", "secondary_face_2"],
        )
        self.assertGreater(
            session.observations[0]["weight"],
            session.observations[2]["weight"],
        )

    def test_chromatic_full_face_can_have_low_border_contrast(self):
        face = _face("full_face", set(range(9)), 9, 3.0)
        face["chromatic_valid"] = True
        session = LiveCubeSession()

        accepted = session.add_frame(
            12,
            [face],
            {
                "full_face": {
                    "appearance_contrast": 3.0,
                    "chromatic_valid": True,
                    "mode": "detected",
                }
            },
        )

        self.assertTrue(accepted)
        self.assertTrue(session.observations[0]["chromatic_valid"])

    def test_low_contrast_face_without_chromatic_evidence_is_rejected(self):
        face = _face("full_face", set(range(9)), 9, 3.0)
        session = LiveCubeSession()

        accepted = session.add_frame(
            12,
            [face],
            {
                "full_face": {
                    "appearance_contrast": 3.0,
                    "chromatic_valid": False,
                    "mode": "detected",
                }
            },
        )

        self.assertFalse(accepted)

    def test_static_single_face_delays_repeated_reconstruction(self):
        session = LiveCubeSession()
        session.observations = [{} for _ in range(100)]
        session.last_attempt_size = 72
        session.last_attempt_time = 0.0
        session.last_progress["faces"] = 1
        session.center_version = 1
        session.last_attempt_center_version = 1

        self.assertFalse(session.should_attempt())

    def test_new_center_color_triggers_early_reconstruction(self):
        session = LiveCubeSession()
        session.observations = [{} for _ in range(84)]
        session.last_attempt_size = 72
        session.last_attempt_time = 0.0
        session.last_progress["faces"] = 1
        session.center_version = 2
        session.last_attempt_center_version = 1

        self.assertTrue(session.should_attempt())

    def test_snapshot_keeps_separate_uniform_face_evidence(self):
        session = LiveCubeSession()
        session.max_reconstruction_observations = 12
        session.max_uniform_evidence_observations = 60
        session.center_prototypes = [
            [120.0 + color * 15.0, 128.0, 128.0]
            for color in range(6)
        ]
        for color in range(6):
            for frame in range(20):
                center = [120.0 + color * 15.0, 128.0, 128.0]
                session.observations.append(
                    {
                        "frame": color * 100 + frame,
                        "labs": [center] * 9,
                        "quality": 0.9,
                        "contrast": 30.0,
                    }
                )

        snapshot = session.begin_attempt_snapshot()

        self.assertEqual(len(snapshot["observations"]), 12)
        self.assertEqual(len(snapshot["uniform_observations"]), 60)
        represented = {
            round(observation["labs"][4][0])
            for observation in snapshot["uniform_observations"]
        }
        self.assertEqual(len(represented), 6)


if __name__ == "__main__":
    unittest.main()
