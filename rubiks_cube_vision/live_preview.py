from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import time

import cv2
import numpy as np

from .cube_reconstructor import _transform_grid
from .cube_solver import FACE_BASIS, FACE_ORDER


COLOR_TO_FACE = {
    "white": "U",
    "green": "R",
    "red": "F",
    "yellow": "D",
    "blue": "L",
    "orange": "B",
}

# OpenCV camera coordinates use +Y down and +Z away from the camera. The
# software renderer uses +Y up and +Z toward the viewer.
OPENCV_TO_VIEWER = np.diag([1.0, -1.0, -1.0])


@dataclass
class LivePreviewState:
    frame_id: int = -1
    timestamp: float = 0.0
    facelets: dict[str, list[str | None]] = field(
        default_factory=lambda: {face: [None] * 9 for face in FACE_ORDER}
    )
    confidences: dict[str, list[float]] = field(
        default_factory=lambda: {face: [0.0] * 9 for face in FACE_ORDER}
    )
    support: dict[str, list[int]] = field(
        default_factory=lambda: {face: [0] * 9 for face in FACE_ORDER}
    )
    model_to_camera: list[list[float]] | None = None
    pose_confidence: float = 0.0

    def as_dict(self):
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "facelets": self.facelets,
            "confidences": self.confidences,
            "support": self.support,
            "model_to_camera": self.model_to_camera,
            "pose_confidence": self.pose_confidence,
        }


def build_overlay_payload(
    observations,
    frame_shape,
    frame_id,
    timestamp,
    tracking_state,
    frame_mode,
):
    height, width = frame_shape[:2]
    polygons = []
    for observation in observations:
        if observation.get("type") == "partial_edge":
            for edge in observation.get("edge_slots", []):
                polygon = np.asarray(edge["polygon"], dtype=float)
                polygons.append(
                    {
                        "kind": "partial",
                        "source": observation.get("source", "partial"),
                        "points": _normalize_polygon(polygon, width, height),
                    }
                )
            continue
        source = observation.get("source", "")
        if source != "full_face" and not source.startswith("secondary_face"):
            continue
        kind = "tracking" if observation.get("tracking_only") else "detected"
        for visible, polygon in zip(
            observation.get("visible_mask", []),
            observation.get("polygons", []),
        ):
            if visible:
                polygons.append(
                    {
                        "kind": kind,
                        "source": source,
                        "points": _normalize_polygon(
                            np.asarray(polygon, dtype=float), width, height
                        ),
                    }
                )
    return {
        "frame_id": int(frame_id),
        "timestamp": float(timestamp),
        "tracking_state": tracking_state,
        "frame_mode": frame_mode,
        "polygons": polygons,
    }


def _normalize_polygon(polygon, width, height):
    return [
        [
            float(np.clip(point[0] / max(width, 1), 0.0, 1.0)),
            float(np.clip(point[1] / max(height, 1), 0.0, 1.0)),
        ]
        for point in polygon
    ]


class LivePreviewController:
    """Stabilizes partial reconstruction colors and camera pose for the GUI."""

    minimum_confidence = 0.55
    minimum_probability = 0.65
    minimum_support = 3

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = LivePreviewState()
        self.prototypes = {}
        self.raw_faces = {}
        self.face_transforms = {}
        self.rotation = None
        self.last_pose_time = 0.0
        self.pending_rotation = None
        self.pending_rotation_frames = 0

    def update_reconstruction(self, preview):
        if not preview:
            return
        self.prototypes = {
            name: np.asarray(lab, dtype=np.float32)
            for name, lab in preview.get("color_prototypes_lab", {}).items()
        }
        for face, candidate in preview.get("faces", {}).items():
            if not candidate.get("confirmed", False):
                continue
            old = self.raw_faces.get(face)
            new_confidence = float(np.mean(candidate.get("confidence", [0.0])))
            old_confidence = (
                float(np.mean(old.get("confidence", [0.0]))) if old else -1.0
            )
            if old is not None and new_confidence < old_confidence + 0.12:
                continue
            self.raw_faces[face] = candidate
        self._refresh_facelets()

    def update_frame(self, observations, frame_shape, frame_id, timestamp):
        classified = self._classify_visible_faces(observations)
        rotation, confidence, transforms = self._estimate_pose(
            classified, frame_shape
        )
        if transforms:
            for face, transform in transforms.items():
                if face in self.raw_faces:
                    self.face_transforms[face] = int(transform)
                else:
                    self.face_transforms.setdefault(face, int(transform))
            self._refresh_facelets()
        if rotation is not None:
            self._accept_rotation(rotation, confidence, timestamp)
        elif timestamp - self.last_pose_time > 0.8:
            self.state.pose_confidence = 0.0
        self.state.frame_id = int(frame_id)
        self.state.timestamp = float(timestamp)
        if self.rotation is not None:
            self.state.model_to_camera = self.rotation.tolist()
        return self.state.as_dict()

    def _refresh_facelets(self):
        for face in FACE_ORDER:
            candidate = self.raw_faces.get(face)
            transform = self.face_transforms.get(face)
            if candidate is None:
                continue
            colors = list(candidate.get("state_names", [None] * 9))
            confidence = list(candidate.get("confidence", [0.0] * 9))
            support = list(candidate.get("cell_observations", [0] * 9))
            votes = np.asarray(candidate.get("votes", []), dtype=float)
            probabilities = []
            if votes.shape == (9, 6):
                totals = np.maximum(votes.sum(axis=1), 1e-9)
                probabilities = (votes.max(axis=1) / totals).tolist()
            else:
                probabilities = [1.0] * 9
            if transform is not None:
                colors = _transform_grid(colors, transform).tolist()
                confidence = _transform_grid(confidence, transform).tolist()
                support = _transform_grid(support, transform).tolist()
                probabilities = _transform_grid(
                    probabilities, transform
                ).tolist()
            visible_colors = [None] * 9
            visible_confidence = [0.0] * 9
            visible_support = [0] * 9
            for index, color in enumerate(colors):
                cell_confidence = float(confidence[index])
                cell_support = int(support[index])
                probability = float(probabilities[index])
                if (
                    transform is not None
                    and cell_confidence >= self.minimum_confidence
                    and cell_support >= self.minimum_support
                    and probability >= self.minimum_probability
                ):
                    visible_colors[index] = color
                    visible_confidence[index] = cell_confidence
                    visible_support[index] = cell_support
            # The center identity is reliable before the in-plane orientation.
            visible_colors[4] = candidate.get("center_name")
            visible_confidence[4] = max(visible_confidence[4], 1.0)
            visible_support[4] = max(
                visible_support[4], int(candidate.get("accepted_observations", 0))
            )
            self.state.facelets[face] = visible_colors
            self.state.confidences[face] = visible_confidence
            self.state.support[face] = visible_support

    def _classify_visible_faces(self, observations):
        if len(self.prototypes) != 6:
            return []
        names = list(self.prototypes)
        prototype_values = np.asarray(
            [self.prototypes[name] for name in names], dtype=np.float32
        )
        classified = []
        for observation in observations:
            source = observation.get("source", "")
            if source != "full_face" and not source.startswith("secondary_face"):
                continue
            labs = observation.get("lab_colors", [])
            if len(labs) != 9 or labs[4] is None:
                continue
            labels = []
            for lab in labs:
                if lab is None:
                    labels.append(None)
                    continue
                distances = np.linalg.norm(
                    _weighted_lab(prototype_values)
                    - _weighted_lab(np.asarray(lab, dtype=np.float32)),
                    axis=1,
                )
                labels.append(names[int(np.argmin(distances))])
            center_name = labels[4]
            face = COLOR_TO_FACE.get(center_name)
            if face is None:
                continue
            classified.append(
                {
                    "face": face,
                    "labels": labels,
                    "observation": observation,
                }
            )
        return classified

    def _estimate_pose(self, classified, frame_shape):
        if not classified:
            return None, 0.0, {}
        choices = []
        for item in classified[:3]:
            raw_face = self.raw_faces.get(item["face"])
            raw = raw_face.get("state_names", []) if raw_face else []
            if len(raw) != 9:
                choices.append((item, list(range(4)), 0.18))
                continue
            scored = []
            for transform in range(4):
                candidate = _transform_grid(raw, transform).tolist()
                comparisons = [
                    candidate[index] == item["labels"][index]
                    for index in range(9)
                    if item["labels"][index] is not None
                ]
                mismatch = (
                    1.0 - sum(comparisons) / len(comparisons)
                    if comparisons
                    else 1.0
                )
                scored.append((mismatch, transform))
            best_mismatch = min(score[0] for score in scored)
            valid = [
                transform
                for mismatch, transform in scored
                if mismatch <= best_mismatch + 0.12
            ]
            choices.append((item, valid, best_mismatch))
        if not choices:
            return None, 0.0, {}

        height, width = frame_shape[:2]
        focal = 0.95 * max(width, height)
        camera_matrix = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0, 0, 1]],
            dtype=np.float64,
        )
        best = None
        for transforms in itertools.product(*(item[1] for item in choices)):
            object_points = []
            image_points = []
            transform_map = {}
            mismatch_cost = 0.0
            for (item, _, mismatch), transform in zip(choices, transforms):
                transform_map[item["face"]] = transform
                mismatch_cost += mismatch
                object_points.extend(_face_object_corners(item["face"]))
                image_points.extend(
                    _observation_outer_corners(
                        item["observation"], transform=transform
                    )
                )
            object_points = np.asarray(object_points, dtype=np.float64)
            image_points = np.asarray(image_points, dtype=np.float64)
            if (
                object_points.shape[0] < 4
                or object_points.shape[0] != image_points.shape[0]
                or not np.all(np.isfinite(object_points))
                or not np.all(np.isfinite(image_points))
            ):
                continue
            if len(choices) == 1:
                flag = cv2.SOLVEPNP_IPPE
            else:
                flag = cv2.SOLVEPNP_ITERATIVE
            for rvec, tvec in _solve_pose_candidates(
                object_points,
                image_points,
                camera_matrix,
                flag,
            ):
                try:
                    camera_rotation, _ = cv2.Rodrigues(rvec)
                    camera_rotation = _sanitize_rotation(camera_rotation)
                    projected, _ = cv2.projectPoints(
                        object_points,
                        rvec,
                        tvec,
                        camera_matrix,
                        np.zeros(4, dtype=np.float64),
                    )
                except (cv2.error, np.linalg.LinAlgError):
                    continue
                if (
                    camera_rotation is None
                    or not np.all(np.isfinite(projected))
                    or float(np.asarray(tvec).reshape(-1)[2]) <= 0.0
                ):
                    continue
                visible_normals = [
                    camera_rotation
                    @ np.asarray(FACE_BASIS[item["face"]][0], dtype=float)
                    for item, _, _ in choices
                ]
                # A visible sticker face points back toward the camera in
                # OpenCV coordinates. Reject the planar opposite-face branch.
                if any(normal[2] >= -0.01 for normal in visible_normals):
                    continue
                viewer_rotation = _sanitize_rotation(
                    OPENCV_TO_VIEWER @ camera_rotation
                )
                if viewer_rotation is None:
                    continue
                reprojection = float(
                    np.mean(
                        np.linalg.norm(
                            projected.reshape(-1, 2) - image_points, axis=1
                        )
                    )
                )
                if not math.isfinite(reprojection):
                    continue
                continuity = (
                    _rotation_angle_degrees(
                        self.rotation, viewer_rotation
                    )
                    if self.rotation is not None
                    else 0.0
                )
                cost = (
                    reprojection
                    + 18.0 * mismatch_cost
                    + 0.12 * continuity
                )
                if not math.isfinite(cost):
                    continue
                if best is None or cost < best[0]:
                    best = (
                        cost,
                        viewer_rotation,
                        reprojection,
                        transform_map,
                    )
        if best is None:
            return None, 0.0, {}
        confidence = float(
            np.clip(
                (len(choices) / 3.0)
                * math.exp(-best[2] / max(8.0, 0.02 * max(width, height))),
                0.05,
                1.0,
            )
        )
        return best[1], confidence, best[3]

    def _accept_rotation(self, rotation, confidence, timestamp):
        rotation = _sanitize_rotation(rotation)
        if rotation is None or not math.isfinite(float(confidence)):
            return
        if self.rotation is None:
            self.rotation = rotation
        else:
            jump = _rotation_angle_degrees(self.rotation, rotation)
            if jump > 35.0:
                pending_jump = (
                    _rotation_angle_degrees(self.pending_rotation, rotation)
                    if self.pending_rotation is not None
                    else 999.0
                )
                if pending_jump <= 12.0:
                    self.pending_rotation_frames += 1
                else:
                    self.pending_rotation = rotation
                    self.pending_rotation_frames = 1
                if self.pending_rotation_frames < 2:
                    return
                rotation = self.pending_rotation
            blended = _blend_rotation(self.rotation, rotation, 0.58)
            if blended is None:
                return
            self.rotation = blended
        self.pending_rotation = None
        self.pending_rotation_frames = 0
        self.last_pose_time = float(timestamp)
        self.state.pose_confidence = float(confidence)


def _weighted_lab(values):
    values = np.asarray(values, dtype=np.float32).copy()
    values[..., 0] *= 0.35
    return values


def _face_object_corners(face):
    normal, axis_u, axis_v = (
        np.asarray(value, dtype=np.float64) for value in FACE_BASIS[face]
    )
    return [
        normal - axis_u - axis_v,
        normal + axis_u - axis_v,
        normal + axis_u + axis_v,
        normal - axis_u + axis_v,
    ]


def _observation_outer_corners(observation, transform=0):
    if observation.get("H") is not None:
        points = np.asarray(
            [[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        corners = cv2.perspectiveTransform(
            points, np.asarray(observation["H"], dtype=np.float64)
        ).reshape(-1, 2)
    else:
        origin = np.asarray(observation["O"], dtype=float)
        step1 = np.asarray(observation["S1"], dtype=float)
        step2 = np.asarray(observation["S2"], dtype=float)
        corners = np.asarray(
            [
                origin - 1.5 * step1 - 1.5 * step2,
                origin + 1.5 * step1 - 1.5 * step2,
                origin + 1.5 * step1 + 1.5 * step2,
                origin - 1.5 * step1 + 1.5 * step2,
            ]
        )
    raw_corner_slots = [0, 2, 8, 6]
    transformed_slots = _transform_grid(
        np.arange(9), int(transform)
    ).tolist()
    return np.asarray(
        [
            corners[raw_corner_slots.index(transformed_slots[slot])]
            for slot in raw_corner_slots
        ],
        dtype=np.float64,
    )


def _solve_pose_candidates(
    object_points, image_points, camera_matrix, flag
):
    distortion = np.zeros(4, dtype=np.float64)
    if flag == cv2.SOLVEPNP_IPPE and hasattr(cv2, "solvePnPGeneric"):
        try:
            result = cv2.solvePnPGeneric(
                object_points,
                image_points,
                camera_matrix,
                distortion,
                flags=flag,
            )
            if result and result[0]:
                return [
                    (rvec, tvec)
                    for rvec, tvec in zip(result[1], result[2])
                    if np.all(np.isfinite(rvec))
                    and np.all(np.isfinite(tvec))
                ]
        except cv2.error:
            pass
    try:
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion,
            flags=flag,
        )
    except cv2.error:
        return []
    if (
        not ok
        or not np.all(np.isfinite(rvec))
        or not np.all(np.isfinite(tvec))
    ):
        return []
    return [(rvec, tvec)]


def _rotation_angle_degrees(first, second):
    if first is None or second is None:
        return 0.0
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if (
        first.shape != (3, 3)
        or second.shape != (3, 3)
        or not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
    ):
        return 180.0
    relative = second @ first.T
    cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    if not np.isfinite(cosine):
        return 180.0
    return math.degrees(math.acos(float(cosine)))


def _blend_rotation(first, second, weight):
    first = _sanitize_rotation(first)
    second = _sanitize_rotation(second)
    if first is None or second is None:
        return first
    blended = (1.0 - weight) * first + weight * second
    if not np.all(np.isfinite(blended)):
        return first
    try:
        u, _, vh = np.linalg.svd(blended)
    except np.linalg.LinAlgError:
        return first
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    return rotation if np.all(np.isfinite(rotation)) else first


def _sanitize_rotation(rotation):
    if rotation is None:
        return None
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return None
    try:
        u, singular_values, vh = np.linalg.svd(matrix)
    except np.linalg.LinAlgError:
        return None
    if (
        not np.all(np.isfinite(singular_values))
        or singular_values[-1] < 1e-8
    ):
        return None
    normalized = u @ vh
    if np.linalg.det(normalized) < 0:
        u[:, -1] *= -1
        normalized = u @ vh
    if not np.all(np.isfinite(normalized)):
        return None
    return normalized
