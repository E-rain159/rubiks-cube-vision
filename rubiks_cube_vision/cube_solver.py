import re

import numpy as np


FACE_ORDER = ["U", "R", "F", "D", "L", "B"]

FACE_BASIS = {
    "F": (
        np.array([0, 0, 1], dtype=int),
        np.array([1, 0, 0], dtype=int),
        np.array([0, -1, 0], dtype=int),
    ),
    "B": (
        np.array([0, 0, -1], dtype=int),
        np.array([-1, 0, 0], dtype=int),
        np.array([0, -1, 0], dtype=int),
    ),
    "R": (
        np.array([1, 0, 0], dtype=int),
        np.array([0, 0, -1], dtype=int),
        np.array([0, -1, 0], dtype=int),
    ),
    "L": (
        np.array([-1, 0, 0], dtype=int),
        np.array([0, 0, 1], dtype=int),
        np.array([0, -1, 0], dtype=int),
    ),
    "U": (
        np.array([0, 1, 0], dtype=int),
        np.array([1, 0, 0], dtype=int),
        np.array([0, 0, 1], dtype=int),
    ),
    "D": (
        np.array([0, -1, 0], dtype=int),
        np.array([1, 0, 0], dtype=int),
        np.array([0, 0, -1], dtype=int),
    ),
}

MOVE_PATTERN = re.compile(r"^[URFDLB](?:2|')?$")


def parse_solution(text):
    moves = [token.strip() for token in str(text).split() if token.strip()]
    if any(not MOVE_PATTERN.match(token) for token in moves):
        raise ValueError(f"Unsupported solution sequence: {text}")
    return moves


def solve_cube(cube_string):
    if len(cube_string) != 54:
        raise ValueError("Cube state must contain 54 facelets.")
    if is_solved(cube_string):
        return []
    try:
        import kociemba
    except ImportError as error:
        raise RuntimeError(
            "The kociemba package is required for solving."
        ) from error
    return parse_solution(kociemba.solve(cube_string))


def inverse_move(move):
    if move.endswith("2"):
        return move
    if move.endswith("'"):
        return move[0]
    return move + "'"


def move_turns(move):
    if not MOVE_PATTERN.match(move):
        raise ValueError(f"Invalid move: {move}")
    if move.endswith("2"):
        return 2
    if move.endswith("'"):
        return -1
    return 1


def move_angle_degrees(move):
    # Clockwise is defined while looking at the face from outside the cube.
    return -90.0 * move_turns(move)


def _quarter_turn(vector, axis, direction):
    """Rotate an integer vector by +/- 90 degrees around an integer axis."""
    vector = np.asarray(vector, dtype=int)
    axis = np.asarray(axis, dtype=int)
    if direction == 1:
        rotated = np.cross(axis, vector) + axis * int(np.dot(axis, vector))
    elif direction == -1:
        rotated = np.cross(vector, axis) + axis * int(np.dot(axis, vector))
    else:
        raise ValueError("direction must be +/-1")
    return np.rint(rotated).astype(int)


def _sticker_records(cube_string):
    records = []
    cursor = 0
    for face in FACE_ORDER:
        normal, axis_u, axis_v = FACE_BASIS[face]
        for index in range(9):
            row, column = divmod(index, 3)
            position = (
                normal
                + axis_u * (column - 1)
                + axis_v * (row - 1)
            )
            records.append(
                {
                    "value": cube_string[cursor],
                    "position": position,
                    "normal": normal.copy(),
                }
            )
            cursor += 1
    return records


def _records_to_string(records):
    by_slot = {}
    normal_to_face = {
        tuple(normal.tolist()): face
        for face, (normal, _, _) in FACE_BASIS.items()
    }
    for record in records:
        normal = np.rint(record["normal"]).astype(int)
        position = np.rint(record["position"]).astype(int)
        face = normal_to_face[tuple(normal.tolist())]
        _, axis_u, axis_v = FACE_BASIS[face]
        column = int(np.dot(position, axis_u)) + 1
        row = int(np.dot(position, axis_v)) + 1
        by_slot[(face, row * 3 + column)] = record["value"]
    return "".join(
        by_slot[(face, index)]
        for face in FACE_ORDER
        for index in range(9)
    )


def apply_move(cube_string, move):
    face = move[0]
    turns = move_turns(move)
    normal = FACE_BASIS[face][0]
    records = _sticker_records(cube_string)
    quarter_direction = -1 if turns > 0 else 1
    repetitions = abs(turns)
    for record in records:
        if int(np.dot(record["position"], normal)) != 1:
            continue
        for _ in range(repetitions):
            record["position"] = _quarter_turn(
                record["position"], normal, quarter_direction
            )
            record["normal"] = _quarter_turn(
                record["normal"], normal, quarter_direction
            )
    return _records_to_string(records)


def apply_moves(cube_string, moves):
    for move in moves:
        cube_string = apply_move(cube_string, move)
    return cube_string


def is_solved(cube_string):
    if len(cube_string) != 54:
        return False
    return all(
        len(set(cube_string[offset : offset + 9])) == 1
        for offset in range(0, 54, 9)
    )


def move_description(move):
    face_names = {
        "U": "上层",
        "R": "右层",
        "F": "前层",
        "D": "下层",
        "L": "左层",
        "B": "后层",
    }
    if move.endswith("2"):
        action = "旋转 180°"
    elif move.endswith("'"):
        action = "逆时针旋转 90°"
    else:
        action = "顺时针旋转 90°"
    return f"{face_names[move[0]]} {action}"
