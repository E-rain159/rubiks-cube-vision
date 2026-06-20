import math
import time

import numpy as np
from PyQt5.QtCore import QPointF, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget

from .cube_solver import (
    FACE_BASIS,
    apply_move,
    inverse_move,
    move_angle_degrees,
)


FACE_ORDER = ["U", "R", "F", "D", "L", "B"]
COLOR_VALUES = {
    "black": "#050608",
    "white": "#f4f4f0",
    "yellow": "#f5d90a",
    "red": "#a91524",
    "orange": "#ff6a28",
    "green": "#21a64a",
    "blue": "#1769d2",
}


class Cube3DWidget(QWidget):
    """Small software-rendered 3D cube with mouse orbit controls."""

    solution_step_changed = pyqtSignal(int, int, str)
    animation_state_changed = pyqtSignal(bool)

    def __init__(self, parent=None, compact=False):
        super().__init__(parent)
        self.compact = bool(compact)
        self.setMinimumSize(260, 240) if compact else self.setMinimumSize(
            520, 480
        )
        self.setMouseTracking(True)
        self.interactive = not compact
        self.zoom = 1.0
        self.base_rotation = np.eye(3, dtype=float)
        self.initial_rotation = np.eye(3, dtype=float)
        self.user_rotation = np.eye(3, dtype=float)
        self.preview_mirrored = False
        self.last_trackball_vector = None
        self.face_colors = {
            face: [face] * 9 for face in FACE_ORDER
        }
        self.letter_to_color = {
            "U": "white",
            "R": "green",
            "F": "orange",
            "D": "yellow",
            "L": "blue",
            "B": "red",
        }
        self.cube_string = "".join(face * 9 for face in FACE_ORDER)
        self.solution_moves = []
        self.solution_index = 0
        self.animation_move = None
        self.animation_angle = 0.0
        self.animation_started = 0.0
        self.animation_duration = 0.48
        self.animation_target_index = None
        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(16)
        self.animation_timer.timeout.connect(self._advance_animation)

    def set_result(self, result):
        diagnostic = result.get("physical_diagnostic", {})
        orientation = diagnostic.get("best_standard_orientation") or {}
        mapping = orientation.get("color_to_face", {})
        cube_string = orientation.get("cube_string", "")
        if len(cube_string) != 54 or len(mapping) != 6:
            return
        self.preview_mirrored = bool(
            result.get("camera_mirrored", False)
        )
        self.letter_to_color = {
            face: color for color, face in mapping.items()
        }
        self.face_colors = {
            face: list(cube_string[index * 9 : index * 9 + 9])
            for index, face in enumerate(FACE_ORDER)
        }
        self.cube_string = cube_string
        self.clear_solution()
        pose = orientation.get("camera_pose") or {}
        matrix = np.asarray(
            pose.get("model_to_camera", np.eye(3)), dtype=float
        )
        if matrix.shape == (3, 3):
            self.base_rotation = matrix
        regions = set(pose.get("visible_regions", []))
        initial_yaw = (
            -18.0 if "right" in regions else 18.0 if "left" in regions else 0.0
        )
        initial_pitch = (
            15.0 if "up" in regions else -15.0 if "down" in regions else 0.0
        )
        self.initial_rotation = (
            self._rotate_x(initial_pitch)
            @ self._rotate_y(initial_yaw)
            @ self.base_rotation
        )
        self.user_rotation = np.eye(3, dtype=float)
        self.interactive = True
        self.update()

    def set_live_state(self, facelets, confidences=None):
        del confidences
        self.face_colors = {
            face: list(facelets.get(face, [None] * 9))
            for face in FACE_ORDER
        }
        self.update()

    def set_camera_pose(self, rotation, confidence=1.0):
        if rotation is None or float(confidence) <= 0.0:
            return
        matrix = np.asarray(rotation, dtype=float)
        if matrix.shape != (3, 3):
            return
        self.initial_rotation = matrix
        self.user_rotation = np.eye(3, dtype=float)
        self.update()

    def set_interactive(self, enabled):
        self.interactive = bool(enabled)
        if not self.interactive:
            self.last_trackball_vector = None
            self.unsetCursor()

    def reset_live_state(self):
        self.face_colors = {face: [None] * 9 for face in FACE_ORDER}
        self.initial_rotation = (
            self._rotate_x(20.0) @ self._rotate_y(-28.0)
        )
        self.user_rotation = np.eye(3, dtype=float)
        self.update()

    def clear_solution(self):
        self.animation_timer.stop()
        self.solution_moves = []
        self.solution_index = 0
        self.animation_move = None
        self.animation_angle = 0.0
        self.animation_target_index = None
        self.animation_state_changed.emit(False)
        self.solution_step_changed.emit(0, 0, "")
        self.update()

    def start_solution(self, moves):
        self.animation_timer.stop()
        self.solution_moves = list(moves)
        self.solution_index = 0
        self.animation_move = None
        self.animation_angle = 0.0
        self.animation_target_index = None
        self.animation_state_changed.emit(False)
        self._emit_solution_state()
        self.update()

    def can_step_forward(self):
        return (
            self.animation_move is None
            and self.solution_index < len(self.solution_moves)
        )

    def can_step_backward(self):
        return self.animation_move is None and self.solution_index > 0

    def step_forward(self):
        if not self.can_step_forward():
            return False
        return self._start_move_animation(
            self.solution_moves[self.solution_index],
            self.solution_index + 1,
        )

    def step_backward(self):
        if not self.can_step_backward():
            return False
        return self._start_move_animation(
            inverse_move(self.solution_moves[self.solution_index - 1]),
            self.solution_index - 1,
        )

    def _start_move_animation(self, move, target_index):
        if self.animation_move is not None:
            return False
        self.animation_move = move
        self.animation_angle = 0.0
        self.animation_target_index = int(target_index)
        self.animation_started = time.perf_counter()
        self.animation_state_changed.emit(True)
        self.animation_timer.start()
        self.update()
        return True

    @staticmethod
    def _ease_in_out(value):
        value = float(np.clip(value, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    def _advance_animation(self):
        if self.animation_move is None:
            self.animation_timer.stop()
            return
        elapsed = time.perf_counter() - self.animation_started
        progress = min(1.0, elapsed / self.animation_duration)
        self.animation_angle = (
            move_angle_degrees(self.animation_move)
            * self._ease_in_out(progress)
        )
        self.update()
        if progress < 1.0:
            return
        self.animation_timer.stop()
        self.cube_string = apply_move(
            self.cube_string, self.animation_move
        )
        self._sync_face_colors()
        self.solution_index = self.animation_target_index
        self.animation_move = None
        self.animation_angle = 0.0
        self.animation_target_index = None
        self.animation_state_changed.emit(False)
        self._emit_solution_state()
        self.update()

    def _sync_face_colors(self):
        self.face_colors = {
            face: list(self.cube_string[index * 9 : index * 9 + 9])
            for index, face in enumerate(FACE_ORDER)
        }

    def _emit_solution_state(self):
        next_move = (
            self.solution_moves[self.solution_index]
            if self.solution_index < len(self.solution_moves)
            else ""
        )
        self.solution_step_changed.emit(
            self.solution_index, len(self.solution_moves), next_move
        )

    def reset_view(self):
        self.user_rotation = np.eye(3, dtype=float)
        self.zoom = 1.0
        self.update()

    def set_mirror_display(self, enabled):
        self.preview_mirrored = bool(enabled)
        self.update()

    def _screen_x_flipped(self):
        # The detector's image-space basis and the software camera basis have
        # opposite handedness. Correct that once, then optionally mirror the
        # whole 3D view to follow a mirrored preview.
        return not self.preview_mirrored

    @staticmethod
    def _rotate_y(degrees):
        angle = math.radians(degrees)
        return np.array(
            [
                [math.cos(angle), 0.0, math.sin(angle)],
                [0.0, 1.0, 0.0],
                [-math.sin(angle), 0.0, math.cos(angle)],
            ],
            dtype=float,
        )

    @staticmethod
    def _rotate_x(degrees):
        angle = math.radians(degrees)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(angle), -math.sin(angle)],
                [0.0, math.sin(angle), math.cos(angle)],
            ],
            dtype=float,
        )

    @staticmethod
    def _rotate_axis(axis, degrees):
        axis = np.asarray(axis, dtype=float)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        angle = math.radians(degrees)
        x, y, z = axis
        cross_matrix = np.array(
            [
                [0.0, -z, y],
                [z, 0.0, -x],
                [-y, x, 0.0],
            ],
            dtype=float,
        )
        return (
            np.eye(3, dtype=float)
            + math.sin(angle) * cross_matrix
            + (1.0 - math.cos(angle)) * (cross_matrix @ cross_matrix)
        )

    def _rotation_matrix(self):
        return self.user_rotation @ self.initial_rotation

    def _trackball_vector(self, position):
        radius = max(1.0, 0.46 * min(self.width(), self.height()))
        x = (position.x() - self.width() * 0.5) / radius
        y = (self.height() * 0.5 - position.y()) / radius
        if self._screen_x_flipped():
            x = -x
        length_squared = x * x + y * y
        if length_squared <= 1.0:
            z = math.sqrt(1.0 - length_squared)
            return np.array([x, y, z], dtype=float)
        scale = 1.0 / math.sqrt(length_squared)
        return np.array([x * scale, y * scale, 0.0], dtype=float)

    @staticmethod
    def _rotation_between(start, end):
        axis = np.cross(start, end)
        sine = float(np.linalg.norm(axis))
        cosine = float(np.clip(np.dot(start, end), -1.0, 1.0))
        if sine < 1e-8:
            return np.eye(3, dtype=float)
        axis /= sine
        angle = math.atan2(sine, cosine)
        x, y, z = axis
        cross_matrix = np.array(
            [
                [0.0, -z, y],
                [z, 0.0, -x],
                [-y, x, 0.0],
            ],
            dtype=float,
        )
        return (
            np.eye(3, dtype=float)
            + math.sin(angle) * cross_matrix
            + (1.0 - math.cos(angle)) * (cross_matrix @ cross_matrix)
        )

    def _face_basis(self):
        return {
            face: tuple(np.asarray(value, dtype=float) for value in basis)
            for face, basis in FACE_BASIS.items()
        }

    def _project(self, point):
        camera_distance = 5.8
        denominator = max(2.0, camera_distance - point[2])
        scale = (
            min(self.width(), self.height())
            * 0.33
            * self.zoom
            * camera_distance
            / denominator
        )
        screen_x = -point[0] if self._screen_x_flipped() else point[0]
        return QPointF(
            self.width() * 0.5 + screen_x * scale,
            self.height() * 0.51 - point[1] * scale,
        )

    def _render_quads(self):
        rotation = self._rotation_matrix()
        quads = []
        cell_step = 2.0 / 3.0
        half = cell_step * 0.43
        for face, (normal, axis_u, axis_v) in self._face_basis().items():
            for index, value in enumerate(self.face_colors[face]):
                row, column = divmod(index, 3)
                center = (
                    normal * 1.015
                    + axis_u * ((column - 1) * cell_step)
                    + axis_v * ((row - 1) * cell_step)
                )
                sticker_rotation = np.eye(3, dtype=float)
                if self.animation_move is not None:
                    move_normal = self._face_basis()[
                        self.animation_move[0]
                    ][0]
                    cubie_position = (
                        normal
                        + axis_u * (column - 1)
                        + axis_v * (row - 1)
                    )
                    if float(np.dot(cubie_position, move_normal)) > 0.5:
                        sticker_rotation = self._rotate_axis(
                            move_normal, self.animation_angle
                        )
                rotated_normal = rotation @ (sticker_rotation @ normal)
                if rotated_normal[2] <= 0.02:
                    continue
                points = [
                    center - axis_u * half - axis_v * half,
                    center + axis_u * half - axis_v * half,
                    center + axis_u * half + axis_v * half,
                    center - axis_u * half + axis_v * half,
                ]
                rotated = [
                    rotation @ (sticker_rotation @ point)
                    for point in points
                ]
                color_name = (
                    value
                    if value in COLOR_VALUES
                    else self.letter_to_color.get(value, "black")
                )
                if color_name is None:
                    color_name = "black"
                quads.append(
                    (
                        float(np.mean([point[2] for point in rotated])),
                        QPolygonF([self._project(point) for point in rotated]),
                        QColor(COLOR_VALUES[color_name]),
                    )
                )
        return sorted(quads, key=lambda item: item[0])

    def _arrow_move(self):
        if self.animation_move is not None:
            return self.animation_move
        if self.solution_index < len(self.solution_moves):
            return self.solution_moves[self.solution_index]
        return None

    def _draw_move_arrow(self, painter):
        move = self._arrow_move()
        if move is None:
            return
        normal, axis_u, axis_v = self._face_basis()[move[0]]
        rotation = self._rotation_matrix()
        samples = np.linspace(-2.35, 0.85, 34)
        if move.endswith("'"):
            samples = samples[::-1]
        points = []
        for angle in samples:
            point = (
                normal * 1.22
                + axis_u * (0.98 * math.cos(angle))
                + axis_v * (0.98 * math.sin(angle))
            )
            points.append(self._project(rotation @ point))

        painter.setBrush(Qt.NoBrush)
        painter.setPen(
            QPen(QColor("#55c9ff"), 4.0, Qt.SolidLine, Qt.RoundCap)
        )
        painter.drawPolyline(QPolygonF(points))
        tip = points[-1]
        previous = points[-3]
        dx = tip.x() - previous.x()
        dy = tip.y() - previous.y()
        length = max(math.hypot(dx, dy), 1.0)
        ux, uy = dx / length, dy / length
        side_x, side_y = -uy, ux
        size = 13.0
        arrow = QPolygonF(
            [
                tip,
                QPointF(
                    tip.x() - ux * size + side_x * size * 0.55,
                    tip.y() - uy * size + side_y * size * 0.55,
                ),
                QPointF(
                    tip.x() - ux * size - side_x * size * 0.55,
                    tip.y() - uy * size - side_y * size * 0.55,
                ),
            ]
        )
        painter.setBrush(QColor("#55c9ff"))
        painter.drawPolygon(arrow)
        if move.endswith("2"):
            label_point = points[len(points) // 2]
            painter.setPen(QColor("#d9f4ff"))
            painter.drawText(label_point + QPointF(8.0, -8.0), "×2")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#11161d"))
        painter.setPen(QPen(QColor("#080a0d"), 5.0, Qt.SolidLine, Qt.RoundCap))
        for _, polygon, color in self._render_quads():
            painter.setBrush(color)
            painter.drawPolygon(polygon)
        self._draw_move_arrow(painter)
        painter.setPen(QColor("#9aa7b6"))
        if not self.compact:
            painter.drawText(
                18,
                self.height() - 20,
                "按住魔方拖动 · 滚轮缩放 · 双击复位",
            )

    def mousePressEvent(self, event):
        if not self.interactive:
            return
        if event.button() == Qt.LeftButton:
            self.last_trackball_vector = self._trackball_vector(event.pos())
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if not self.interactive:
            return
        if self.last_trackball_vector is None:
            return
        current = self._trackball_vector(event.pos())
        delta_rotation = self._rotation_between(
            self.last_trackball_vector, current
        )
        self.user_rotation = delta_rotation @ self.user_rotation
        self.last_trackball_vector = current
        self.update()

    def mouseReleaseEvent(self, event):
        if not self.interactive:
            return
        if event.button() == Qt.LeftButton:
            self.last_trackball_vector = None
            self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        if not self.interactive:
            return
        self.reset_view()

    def wheelEvent(self, event):
        if not self.interactive:
            return
        factor = 1.0 + event.angleDelta().y() / 1200.0
        self.zoom = float(np.clip(self.zoom * factor, 0.55, 1.8))
        self.update()
