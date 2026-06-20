import unittest

import numpy as np

from rubiks_cube_vision.cube_reconstructor import CubeVideoReconstructor


class PhysicalReconstructionTests(unittest.TestCase):
    @staticmethod
    def _uniform_reconstructor():
        reconstructor = CubeVideoReconstructor()
        reconstructor.color_names = {
            0: "white",
            1: "green",
            2: "red",
            3: "yellow",
            4: "blue",
            5: "orange",
        }
        reconstructor.face_results = {}
        reconstructor.observations = []
        for color in range(6):
            votes = np.full((9, 6), 0.2, dtype=float)
            votes[:, (color + 1) % 6] = 1.0
            reconstructor.face_results[color] = {
                "state": [(color + 1) % 6] * 9,
                "votes": votes.tolist(),
                "confidence": [0.1] * 9,
                "cell_observations": [1] * 9,
                "accepted_observations": 1,
                "mean_alignment_error": 0.3,
            }
            for frame in range(0, 18, 3):
                labels = [color] * 9
                if frame == 0:
                    labels[0] = (color + 1) % 6
                reconstructor.observations.append(
                    {
                        "frame": frame + color * 100,
                        "center_color": color,
                        "labels": labels,
                        "color_confidence": [0.9] * 9,
                        "quality": 0.9,
                        "contrast": 30.0,
                    }
                )
        return reconstructor

    def test_piece_assignment_enforces_orientation_and_parity(self):
        reconstructor = CubeVideoReconstructor()
        reconstructor.color_names = {
            0: "white",
            1: "green",
            2: "red",
            3: "yellow",
            4: "blue",
            5: "orange",
        }
        mapping = reconstructor._preferred_color_mapping()
        self.assertEqual(
            mapping,
            {0: "U", 1: "R", 2: "F", 3: "D", 4: "L", 5: "B"},
        )

        # Every facelet strongly favors its solved face color. This exercises
        # the constrained corner/edge assignment without video dependencies.
        reconstructor.face_results = {}
        face_order = ["U", "R", "F", "D", "L", "B"]
        face_to_color = {face: color for color, face in mapping.items()}
        for face in face_order:
            color = face_to_color[face]
            votes = np.full((9, 6), 1e-4, dtype=float)
            votes[:, color] = 1.0
            reconstructor.face_results[color] = {
                "state": [color] * 9,
                "votes": votes.tolist(),
            }

        corrected = reconstructor._correct_orientation_candidate(
            mapping, (0, 0, 0, 0, 0, 0)
        )
        self.assertIsNotNone(corrected)
        self.assertEqual(corrected["corrections"], [])
        self.assertEqual(
            "".join(corrected["cube_labels"]),
            "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9,
        )

    def test_vectorized_orientation_validation_finds_solved_cube(self):
        reconstructor = CubeVideoReconstructor()
        reconstructor.color_names = {
            0: "white",
            1: "green",
            2: "red",
            3: "yellow",
            4: "blue",
            5: "orange",
        }
        mapping = reconstructor._preferred_color_mapping()
        reconstructor.face_results = {
            color: {
                "state": [color] * 9,
                "votes": np.eye(6, dtype=float)[color][None, :]
                .repeat(9, axis=0)
                .tolist(),
            }
            for color in mapping
        }

        diagnostic = reconstructor.analyze_physical_consistency()

        self.assertTrue(diagnostic["physically_valid"])
        self.assertEqual(diagnostic["minimum_piece_errors"], 0)
        self.assertIsNotNone(diagnostic["best_standard_orientation"])

    def test_six_uniform_faces_override_contaminated_fusion(self):
        reconstructor = self._uniform_reconstructor()

        applied = reconstructor.apply_solved_cube_evidence()

        self.assertTrue(applied)
        for color, result in reconstructor.face_results.items():
            self.assertEqual(result["state"], [color] * 9)
            self.assertTrue(result["solved_override"])
            self.assertGreaterEqual(result["uniform_support"], 6)
        diagnostic = reconstructor.analyze_physical_consistency()
        self.assertTrue(diagnostic["physically_valid"])
        fast_diagnostic = reconstructor.solved_physical_diagnostic()
        self.assertTrue(fast_diagnostic["physically_valid"])
        self.assertEqual(
            fast_diagnostic["best_standard_orientation"]["cube_string"],
            "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9,
        )

    def test_uniform_override_requires_all_six_faces(self):
        reconstructor = self._uniform_reconstructor()
        reconstructor.observations = [
            item
            for item in reconstructor.observations
            if item["center_color"] != 5
        ]

        self.assertFalse(reconstructor.apply_solved_cube_evidence())
        self.assertFalse(
            any(
                result.get("solved_override", False)
                for result in reconstructor.face_results.values()
            )
        )


if __name__ == "__main__":
    unittest.main()
