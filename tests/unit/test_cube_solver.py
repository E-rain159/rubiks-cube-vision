import unittest

from rubiks_cube_vision.cube_solver import (
    apply_move,
    apply_moves,
    inverse_move,
    is_solved,
    solve_cube,
)


SOLVED = "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9


class CubeSolverTests(unittest.TestCase):
    def test_move_and_inverse_cancel(self):
        for move in ("U", "R", "F", "D", "L", "B", "U2", "R'", "F2"):
            moved = apply_move(SOLVED, move)
            self.assertEqual(
                apply_move(moved, inverse_move(move)),
                SOLVED,
                move,
            )

    def test_four_quarter_turns_cancel(self):
        for face in "URFDLB":
            state = SOLVED
            for _ in range(4):
                state = apply_move(state, face)
            self.assertEqual(state, SOLVED, face)

    def test_solver_completes_a_scramble(self):
        scrambled = apply_moves(
            SOLVED,
            ["R", "U", "F2", "L'", "D", "B2", "R2", "U'"],
        )
        solution = solve_cube(scrambled)
        self.assertTrue(is_solved(apply_moves(scrambled, solution)))

    def test_solver_returns_no_moves_for_solved_cube(self):
        self.assertEqual(solve_cube(SOLVED), [])


if __name__ == "__main__":
    unittest.main()
