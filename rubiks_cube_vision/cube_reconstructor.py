import argparse
import heapq
import itertools
import json
import os

import cv2
import numpy as np

from .cube_constraints import (
    CORNER_POSITIONS,
    EDGE_POSITIONS,
    VALID_CORNERS,
    VALID_EDGES,
    check_counts,
    check_physical_validity,
    extract_pieces,
)
from .vision_core import VideoVisionProcessor


STANDARD_FACE_ORDER = ["U", "R", "F", "D", "L", "B"]
FACE_GEOMETRY = {
    "F": (
        np.array([0, 0, 1]),
        np.array([1, 0, 0]),
        np.array([0, -1, 0]),
    ),
    "B": (
        np.array([0, 0, -1]),
        np.array([-1, 0, 0]),
        np.array([0, -1, 0]),
    ),
    "R": (
        np.array([1, 0, 0]),
        np.array([0, 0, -1]),
        np.array([0, -1, 0]),
    ),
    "L": (
        np.array([-1, 0, 0]),
        np.array([0, 0, 1]),
        np.array([0, -1, 0]),
    ),
    "U": (
        np.array([0, 1, 0]),
        np.array([1, 0, 0]),
        np.array([0, 0, 1]),
    ),
    "D": (
        np.array([0, -1, 0]),
        np.array([1, 0, 0]),
        np.array([0, 0, -1]),
    ),
}
CORNER_SLOTS = [
    [("U", 8), ("R", 0), ("F", 2)],
    [("U", 6), ("F", 0), ("L", 2)],
    [("U", 0), ("L", 0), ("B", 2)],
    [("U", 2), ("B", 0), ("R", 2)],
    [("D", 2), ("F", 8), ("R", 6)],
    [("D", 0), ("L", 8), ("F", 6)],
    [("D", 6), ("B", 8), ("L", 6)],
    [("D", 8), ("R", 8), ("B", 6)],
]
EDGE_SLOTS = [
    [("U", 5), ("R", 1)],
    [("U", 7), ("F", 1)],
    [("U", 3), ("L", 1)],
    [("U", 1), ("B", 1)],
    [("D", 5), ("R", 7)],
    [("D", 1), ("F", 7)],
    [("D", 3), ("L", 7)],
    [("D", 7), ("B", 7)],
    [("F", 5), ("R", 3)],
    [("F", 3), ("L", 5)],
    [("B", 5), ("L", 3)],
    [("B", 3), ("R", 5)],
]


def _weighted_lab(lab):
    value = np.asarray(lab, dtype=np.float32).copy()
    value[..., 0] *= 0.18
    return value


def _rotate_grid(values, turns):
    grid = np.asarray(values).reshape(3, 3)
    return np.rot90(grid, -turns).reshape(-1)


def _transform_grid(values, transform):
    grid = np.asarray(values).reshape(3, 3)
    if transform >= 4:
        grid = np.fliplr(grid)
    return np.rot90(grid, -(transform % 4)).reshape(-1)


def _transform_cells(values, transform):
    values = np.asarray(values)
    grid = values.reshape((3, 3) + values.shape[1:])
    if transform >= 4:
        grid = np.flip(grid, axis=1)
    return np.rot90(
        grid, -(transform % 4), axes=(0, 1)
    ).reshape((-1,) + values.shape[1:])


def _all_transforms(values):
    return [_transform_grid(values, transform) for transform in range(8)]


def _mapped_positions(transform):
    transformed = _transform_grid(np.arange(9), transform)
    positions = {}
    for output_index, input_index in enumerate(transformed):
        positions[int(input_index)] = divmod(output_index, 3)
    return positions


def _compose_grid_transforms(first, second):
    """Return the D4 transform equivalent to applying first, then second."""
    indices = np.arange(9)
    composed = _transform_grid(
        _transform_grid(indices, first), second
    )
    for transform in range(8):
        if np.array_equal(_transform_grid(indices, transform), composed):
            return transform
    raise ValueError("Unable to compose grid transforms")


def _side_from_positions(positions):
    rows = {row for row, _ in positions}
    columns = {column for _, column in positions}
    if rows == {0}:
        return "up"
    if rows == {2}:
        return "down"
    if columns == {0}:
        return "left"
    if columns == {2}:
        return "right"
    return None


def _edge_indices(side):
    return {
        "up": [0, 1, 2],
        "down": [6, 7, 8],
        "left": [0, 3, 6],
        "right": [2, 5, 8],
    }[side]


def _hamming(first, second):
    first = np.asarray(first)
    second = np.asarray(second)
    valid = (first >= 0) & (second >= 0)
    if np.count_nonzero(valid) < 5:
        return 9.0
    return float(np.mean(first[valid] != second[valid]))


def _weighted_median(values, weights):
    order = np.argsort(values)
    values = np.asarray(values)[order]
    weights = np.asarray(weights, dtype=np.float64)[order]
    cumulative = np.cumsum(weights)
    return float(values[np.searchsorted(cumulative, cumulative[-1] * 0.5)])


def _robust_lab_center(values, weights):
    values = np.asarray(values, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float64)
    center = np.array(
        [
            _weighted_median(values[:, channel], weights)
            for channel in range(3)
        ],
        dtype=np.float32,
    )
    if len(values) < 5:
        return center

    distances = np.linalg.norm(
        _weighted_lab(values) - _weighted_lab(center), axis=1
    )
    cutoff = max(9.0, float(np.percentile(distances, 70)))
    keep = distances <= cutoff
    if np.count_nonzero(keep) < 3:
        return center
    return np.array(
        [
            _weighted_median(values[keep, channel], weights[keep])
            for channel in range(3)
        ],
        dtype=np.float32,
    )


def _hungarian(costs):
    costs = np.asarray(costs, dtype=np.float64)
    size = costs.shape[0]
    row_potential = np.zeros(size + 1, dtype=np.float64)
    column_potential = np.zeros(size + 1, dtype=np.float64)
    matching = np.zeros(size + 1, dtype=np.int32)
    path = np.zeros(size + 1, dtype=np.int32)

    for row in range(1, size + 1):
        matching[0] = row
        column = 0
        minimum = np.full(size + 1, np.inf, dtype=np.float64)
        used = np.zeros(size + 1, dtype=bool)
        while True:
            used[column] = True
            matched_row = matching[column]
            delta = np.inf
            next_column = 0
            for candidate in range(1, size + 1):
                if used[candidate]:
                    continue
                current = (
                    costs[matched_row - 1, candidate - 1]
                    - row_potential[matched_row]
                    - column_potential[candidate]
                )
                if current < minimum[candidate]:
                    minimum[candidate] = current
                    path[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(size + 1):
                if used[candidate]:
                    row_potential[matching[candidate]] += delta
                    column_potential[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if matching[column] == 0:
                break
        while True:
            next_column = path[column]
            matching[column] = matching[next_column]
            column = next_column
            if column == 0:
                break

    assignment = np.zeros(size, dtype=np.int32)
    for column in range(1, size + 1):
        assignment[matching[column] - 1] = column - 1
    return float(-column_potential[0]), assignment


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


class CubeVideoReconstructor:
    def __init__(self, resize_width=800, sample_step=1):
        self.resize_width = resize_width
        self.sample_step = sample_step
        self.observations = []
        self.color_prototypes = None
        self.color_names = {}
        self.face_results = {}

    def extract_observations(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise RuntimeError(f"Unable to read {video_path}")

        vision = VideoVisionProcessor()
        observations = []
        for frame_index in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % self.sample_step:
                continue
            frame = cv2.resize(
                frame,
                (
                    self.resize_width,
                    int(self.resize_width * frame.shape[0] / frame.shape[1]),
                ),
            )
            _, detected, debug = vision.process(frame)
            face = next(
                (
                    item
                    for item in detected
                    if item.get("source") == "full_face"
                ),
                None,
            )
            if face is None or not face["visible_mask"][4]:
                continue

            visible = int(sum(face["visible_mask"]))
            contrast = float(
                debug["full_face"].get("appearance_contrast", 0.0)
            )
            quality = float(face.get("quality", 0.0))
            if visible < 7 or quality < 0.68 or contrast < 10.0:
                continue

            labs = [
                list(map(float, lab)) if lab is not None else None
                for lab in face["lab_colors"]
            ]
            confidence = [
                float(value) for value in face.get("confidences", [1.0] * 9)
            ]
            step1 = np.asarray(face["S1"], dtype=np.float64)
            step2 = np.asarray(face["S2"], dtype=np.float64)
            norm1 = float(np.linalg.norm(step1))
            norm2 = float(np.linalg.norm(step2))
            cell_area = abs(
                float(step1[0] * step2[1] - step1[1] * step2[0])
            )
            frontalness = cell_area / max(norm1 * norm2, 1e-6)
            axis_balance = min(norm1, norm2) / max(norm1, norm2, 1e-6)
            mean_confidence = float(np.mean(confidence))
            geometry_score = (
                np.sqrt(max(cell_area, 1.0))
                * frontalness
                * axis_balance
                * mean_confidence
            )
            observation_weight = (
                quality
                * (visible / 9.0)
                * np.clip(contrast / 35.0, 0.45, 1.4)
            )
            partials = []
            for item in detected:
                if item.get("type") != "partial_edge":
                    continue
                partials.append(
                    {
                        "source": item["source"],
                        "slots": [
                            {
                                "slot": int(edge["slot"]),
                                "lab": list(map(float, edge["lab"])),
                                "confidence": float(edge["confidence"]),
                            }
                            for edge in item["edge_slots"]
                        ],
                    }
                )
            observations.append(
                {
                    "frame": frame_index,
                    "labs": labs,
                    "confidence": confidence,
                    "visible": visible,
                    "quality": quality,
                    "contrast": contrast,
                    "weight": float(observation_weight),
                    "cell_area": cell_area,
                    "frontalness": frontalness,
                    "axis_balance": axis_balance,
                    "geometry_score": float(geometry_score),
                    "partials": partials,
                    "mode": debug["full_face"]["mode"],
                }
            )
        cap.release()
        self.observations = observations
        return observations

    def calibrate_colors(self):
        samples = []
        sample_weights = []
        for observation in self.observations:
            for index, lab in enumerate(observation["labs"]):
                if lab is None:
                    continue
                confidence = observation["confidence"][index]
                if confidence < 0.32:
                    continue
                samples.append(lab)
                sample_weights.append(observation["weight"] * confidence)
        if len(samples) < 54:
            raise RuntimeError("Not enough sticker samples for color calibration")

        labs = np.asarray(samples, dtype=np.float32)
        features = _weighted_lab(labs)
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            200,
            0.01,
        )
        cv2.setRNGSeed(11)
        _, labels, _ = cv2.kmeans(
            features,
            6,
            None,
            criteria,
            30,
            cv2.KMEANS_PP_CENTERS,
        )
        labels = labels.reshape(-1)

        prototypes = []
        for cluster in range(6):
            cluster_labs = labs[labels == cluster]
            if len(cluster_labs) == 0:
                raise RuntimeError("Empty color cluster")
            median = np.median(cluster_labs, axis=0)
            distances = np.linalg.norm(
                _weighted_lab(cluster_labs) - _weighted_lab(median), axis=1
            )
            keep = cluster_labs[
                distances <= np.percentile(distances, 75)
            ]
            prototypes.append(np.median(keep, axis=0))
        self.color_prototypes = np.asarray(prototypes, dtype=np.float32)
        self.color_names = self._name_color_prototypes()
        return self.color_prototypes

    def _name_color_prototypes(self):
        prototypes = self.color_prototypes
        chroma = np.linalg.norm(prototypes[:, 1:3] - 128.0, axis=1)
        remaining = set(range(6))

        white = int(np.argmin(chroma))
        remaining.remove(white)
        green = min(remaining, key=lambda index: prototypes[index, 1])
        remaining.remove(green)
        blue = min(remaining, key=lambda index: prototypes[index, 2])
        remaining.remove(blue)
        yellow = max(
            remaining,
            key=lambda index: (
                prototypes[index, 2] - prototypes[index, 1],
                prototypes[index, 0],
            ),
        )
        remaining.remove(yellow)
        red_candidates = sorted(
            remaining, key=lambda index: prototypes[index, 0]
        )
        # On this cube the red stickers are a dark burgundy under the room
        # lighting, while orange appears as the brighter coral cluster.
        red, orange = red_candidates[0], red_candidates[1]
        return {
            white: "white",
            yellow: "yellow",
            red: "red",
            orange: "orange",
            green: "green",
            blue: "blue",
        }

    def classify_lab(self, lab):
        distances = np.linalg.norm(
            _weighted_lab(self.color_prototypes) - _weighted_lab(lab),
            axis=1,
        )
        order = np.argsort(distances)
        best = int(order[0])
        margin = float(distances[order[1]] - distances[order[0]])
        confidence = float(
            np.clip(0.45 + margin / 35.0, 0.05, 1.0)
        )
        return best, confidence, float(distances[best])

    def discretize_observations(self, observations=None):
        observations = (
            self.observations if observations is None else observations
        )
        name_to_cluster = {
            name: cluster for cluster, name in self.color_names.items()
        }
        red_cluster = name_to_cluster["red"]
        orange_cluster = name_to_cluster["orange"]
        for observation in observations:
            labels = []
            color_confidence = []
            distances = []
            for lab in observation["labs"]:
                if lab is None:
                    labels.append(-1)
                    color_confidence.append(0.0)
                    distances.append(999.0)
                    continue
                label, confidence, distance = self.classify_lab(lab)
                labels.append(label)
                color_confidence.append(confidence)
                distances.append(distance)

            warm_indices = []
            for index, lab in enumerate(observation["labs"]):
                if lab is None:
                    continue
                lab = np.asarray(lab, dtype=np.float32)
                warm_distances = np.linalg.norm(
                    _weighted_lab(
                        self.color_prototypes[
                            [red_cluster, orange_cluster]
                        ]
                    )
                    - _weighted_lab(lab),
                    axis=1,
                )
                other_distances = np.linalg.norm(
                    _weighted_lab(self.color_prototypes)
                    - _weighted_lab(lab),
                    axis=1,
                )
                other_distances[
                    [red_cluster, orange_cluster]
                ] = np.inf
                if (
                    lab[1] >= 134.0
                    and lab[2] >= 128.0
                    and np.min(warm_distances)
                    <= np.min(other_distances) + 8.0
                ):
                    warm_indices.append(index)

            if len(warm_indices) >= 3:
                lightness = np.asarray(
                    [
                        observation["labs"][index][0]
                        for index in warm_indices
                    ],
                    dtype=np.float32,
                )
                if float(np.max(lightness) - np.min(lightness)) >= 18.0:
                    values = lightness.reshape(-1, 1)
                    criteria = (
                        cv2.TERM_CRITERIA_EPS
                        | cv2.TERM_CRITERIA_MAX_ITER,
                        50,
                        0.01,
                    )
                    _, warm_labels, warm_centers = cv2.kmeans(
                        values,
                        2,
                        None,
                        criteria,
                        10,
                        cv2.KMEANS_PP_CENTERS,
                    )
                    warm_labels = warm_labels.reshape(-1)
                    dark_label = int(np.argmin(warm_centers[:, 0]))
                    separation = float(
                        abs(warm_centers[0, 0] - warm_centers[1, 0])
                    )
                    for position, index in enumerate(warm_indices):
                        labels[index] = (
                            red_cluster
                            if warm_labels[position] == dark_label
                            else orange_cluster
                        )
                        color_confidence[index] = float(
                            np.clip(
                                0.55 + separation / 80.0,
                                color_confidence[index],
                                1.0,
                            )
                        )
            observation["labels"] = labels
            observation["color_confidence"] = color_confidence
            observation["color_distance"] = distances
            observation["center_color"] = labels[4]
            for partial in observation.get("partials", []):
                for slot in partial.get("slots", []):
                    label, confidence, distance = self.classify_lab(
                        slot["lab"]
                    )
                    slot["label"] = label
                    slot["color_confidence"] = confidence
                    slot["color_distance"] = distance
        return observations

    def _face_medoid(self, observations):
        candidates = sorted(
            observations,
            key=lambda item: item.get("geometry_score", 0.0),
            reverse=True,
        )[:120]
        best_cluster_center = None
        best_support = -1.0
        for candidate in candidates:
            support = 0.0
            for observation in observations:
                distance = min(
                    _hamming(candidate["labels"], transformed)
                    for transformed in _all_transforms(
                        observation["labels"]
                    )
                )
                if distance <= 2.0 / 9.0 + 1e-6:
                    support += (
                        observation["weight"]
                        * max(
                            observation.get("geometry_score", 1.0),
                            1.0,
                        )
                    )
            if support > best_support:
                best_support = support
                best_cluster_center = candidate

        members = []
        for observation in observations:
            distance = min(
                _hamming(best_cluster_center["labels"], transformed)
                for transformed in _all_transforms(observation["labels"])
            )
            if distance <= 2.0 / 9.0 + 1e-6:
                members.append(observation)
        maximum_geometry = max(
            item.get("geometry_score", 0.0) for item in members
        )
        high_quality = [
            item
            for item in members
            if item.get("geometry_score", 0.0) >= 0.84 * maximum_geometry
        ]
        return min(high_quality, key=lambda item: item["frame"])

    def _select_fusion_observations(self, observations):
        clean = [
            observation
            for observation in observations
            if (
                observation["visible"] == 9
                and observation["quality"] >= 0.78
                and observation["contrast"] >= 15.0
            )
        ]
        if len(clean) < 18:
            clean = [
                observation
                for observation in observations
                if (
                    observation["visible"] >= 8
                    and observation["quality"] >= 0.72
                    and observation["contrast"] >= 12.0
                )
            ]
        if len(clean) < 10:
            clean = list(observations)
        return sorted(
            clean,
            key=lambda item: (
                item.get("geometry_score", 0.0),
                item["weight"],
            ),
            reverse=True,
        )[:40]

    def fuse_faces(self):
        grouped = {color: [] for color in range(6)}
        for observation in self.observations:
            center = observation.get("center_color", -1)
            if center in grouped:
                grouped[center].append(observation)

        results = {}
        for center_color, observations in grouped.items():
            if not observations:
                continue
            fusion_observations = self._select_fusion_observations(
                observations
            )
            medoid = self._face_medoid(fusion_observations)
            aligned = []
            for observation in fusion_observations:
                transforms = _all_transforms(observation["labels"])
                distances = [
                    _hamming(medoid["labels"], transformed)
                    for transformed in transforms
                ]
                transform = int(np.argmin(distances))
                if distances[transform] > 0.34:
                    continue
                observation["face_alignment_transform"] = transform
                aligned.append(
                    {
                        "observation": observation,
                        "transform": transform,
                        "labels": transforms[transform],
                        "distance": float(distances[transform]),
                    }
                )

            discrete_votes = np.zeros((9, 6), dtype=float)
            cell_observations = np.zeros(9, dtype=int)
            lab_samples = [[] for _ in range(9)]
            lab_weights = [[] for _ in range(9)]
            for item in aligned:
                observation = item["observation"]
                area_reliability = float(
                    np.clip(
                        (
                            observation.get("area_consistency", 0.30)
                            - 0.30
                        )
                        / 0.45,
                        0.20,
                        1.0,
                    )
                )
                plane_reliability = float(
                    np.clip(
                        (
                            observation.get("plane_consistency", 0.80)
                            - 0.80
                        )
                        / 0.18,
                        0.25,
                        1.0,
                    )
                )
                view_reliability = float(
                    np.clip(
                        observation.get("frontalness", 0.70) / 0.90,
                        0.35,
                        1.0,
                    )
                )
                observation_reliability = (
                    area_reliability
                    * plane_reliability
                    * view_reliability
                )
                transformed_confidence = _transform_grid(
                    observation["color_confidence"], item["transform"]
                )
                transformed_detection_confidence = _transform_grid(
                    observation["confidence"], item["transform"]
                )
                transformed_visible = _transform_grid(
                    np.array(observation["labels"]) >= 0, item["transform"]
                )
                transformed_labs = _transform_cells(
                    np.asarray(
                        [
                            lab if lab is not None else [np.nan] * 3
                            for lab in observation["labs"]
                        ],
                        dtype=np.float32,
                    ),
                    item["transform"],
                )
                for index, label in enumerate(item["labels"]):
                    if label < 0 or not transformed_visible[index]:
                        continue
                    sample_weight = (
                        observation["weight"]
                        * observation_reliability
                        * float(transformed_confidence[index])
                        * float(transformed_detection_confidence[index])
                        * (1.0 - 0.65 * item["distance"])
                    )
                    discrete_votes[index, int(label)] += sample_weight
                    cell_observations[index] += 1
                    if np.all(np.isfinite(transformed_labs[index])):
                        lab_samples[index].append(transformed_labs[index])
                        lab_weights[index].append(sample_weight)

            fused_labs = []
            votes = np.zeros((9, 6), dtype=float)
            prototype_features = _weighted_lab(self.color_prototypes)
            for index in range(9):
                if lab_samples[index]:
                    fused_lab = _robust_lab_center(
                        lab_samples[index], lab_weights[index]
                    )
                    fused_labs.append(fused_lab.tolist())
                    distances = np.linalg.norm(
                        prototype_features - _weighted_lab(fused_lab), axis=1
                    )
                    soft_votes = np.exp(
                        -(distances - np.min(distances)) / 7.5
                    )
                    soft_votes /= max(np.sum(soft_votes), 1e-9)
                    evidence = max(
                        float(np.sum(lab_weights[index])), 1.0
                    )
                    votes[index] = evidence * soft_votes
                    discrete_total = float(
                        np.sum(discrete_votes[index])
                    )
                    if discrete_total > 1e-9:
                        discrete_probabilities = (
                            discrete_votes[index] / discrete_total
                        )
                        temporal_consensus = float(
                            np.max(discrete_probabilities)
                        )
                        consensus_strength = float(
                            np.clip(
                                (temporal_consensus - 0.55) / 0.40,
                                0.0,
                                1.0,
                            )
                        )
                        discrete_weight = 0.18 + 0.80 * consensus_strength
                        votes[index] += (
                            discrete_weight
                            * evidence
                            * discrete_probabilities
                        )
                else:
                    fused_labs.append(None)
                    votes[index] = discrete_votes[index]

            state = np.argmax(votes, axis=1).astype(int)
            state[4] = center_color
            confidence = []
            for index in range(9):
                ordered = np.sort(votes[index])
                total = float(np.sum(votes[index]))
                margin = (
                    float(ordered[-1] - ordered[-2]) / total
                    if total > 1e-6
                    else 0.0
                )
                confidence.append(margin)

            results[center_color] = {
                "center_color": center_color,
                "state": state.tolist(),
                "confidence": confidence,
                "observations": len(observations),
                "fusion_candidates": len(fusion_observations),
                "accepted_observations": len(aligned),
                "cell_observations": cell_observations.tolist(),
                "medoid_frame": medoid["frame"],
                "mean_alignment_error": float(
                    np.mean([item["distance"] for item in aligned])
                    if aligned
                    else 1.0
                ),
                "votes": votes.tolist(),
                "fused_labs": fused_labs,
                "frame_ranges": self._frame_ranges(
                    [item["observation"]["frame"] for item in aligned]
                ),
            }
        self.face_results = results
        return results

    def apply_solved_cube_evidence(
        self,
        minimum_support=6,
        minimum_matching_cells=8,
        observations=None,
    ):
        """Promote six independently pure faces to the exact solved state.

        A uniform 3x3 face has no observable in-plane orientation. Normal
        medoid alignment can therefore pick arbitrary transforms and amplify
        a small number of contaminated cells. Only use this shortcut when all
        six center colors independently have repeated, high-quality evidence
        that at least eight visible stickers match their center.
        """
        if len(self.face_results) != 6:
            return False
        evidence = self.uniform_face_evidence(
            observations=observations,
            minimum_support=minimum_support,
            minimum_matching_cells=minimum_matching_cells,
        )
        if len(evidence) != 6:
            return False

        for center_color, candidates in evidence.items():
            result = self.face_results[center_color]
            votes = np.asarray(result["votes"], dtype=float)
            evidence_scale = max(
                1.0, float(np.max(np.sum(votes, axis=1)))
            )
            solved_votes = np.full((9, 6), 1e-6, dtype=float)
            solved_votes[:, center_color] = evidence_scale * 4.0
            result["votes"] = solved_votes.tolist()
            result["state"] = [center_color] * 9
            result["confidence"] = [1.0] * 9
            result["cell_observations"] = [
                max(
                    int(value),
                    len(candidates),
                )
                for value in result.get(
                    "cell_observations", [0] * 9
                )
            ]
            result["accepted_observations"] = max(
                int(result.get("accepted_observations", 0)),
                len(candidates),
            )
            result["mean_alignment_error"] = min(
                float(result.get("mean_alignment_error", 1.0)),
                0.0,
            )
            result["solved_override"] = True
            result["uniform_support"] = len(candidates)
        return True

    def uniform_face_evidence(
        self,
        observations=None,
        minimum_support=6,
        minimum_matching_cells=8,
        minimum_quality=0.72,
        minimum_contrast=12.0,
        minimum_color_confidence=0.58,
        minimum_temporal_bins=3,
        minimum_frame_span=4,
    ):
        """Return repeated observations that independently prove pure faces."""
        observations = (
            self.observations if observations is None else observations
        )
        evidence = {}
        for center_color in range(6):
            candidates = []
            for observation in observations:
                if observation.get("center_color") != center_color:
                    continue
                labels = np.asarray(
                    observation.get("labels", []), dtype=int
                )
                visible = labels >= 0
                if (
                    labels.shape != (9,)
                    or not visible[4]
                    or int(np.count_nonzero(visible)) < 8
                    or float(observation.get("quality", 0.0))
                    < minimum_quality
                    or float(observation.get("contrast", 0.0))
                    < minimum_contrast
                ):
                    continue
                matching = int(
                    np.count_nonzero(
                        visible & (labels == center_color)
                    )
                )
                if matching < minimum_matching_cells:
                    continue
                color_confidence = np.asarray(
                    observation.get("color_confidence", [0.0] * 9),
                    dtype=float,
                )
                matching_confidence = color_confidence[
                    visible & (labels == center_color)
                ]
                if (
                    matching_confidence.size < minimum_matching_cells
                    or float(np.median(matching_confidence))
                    < minimum_color_confidence
                ):
                    continue
                candidates.append(observation)
            frames = sorted(
                {int(item.get("frame", -1)) for item in candidates}
            )
            temporal_bins = {
                frame // 3 for frame in frames if frame >= 0
            }
            if (
                len(candidates) < minimum_support
                or len(temporal_bins) < minimum_temporal_bins
                or not frames
                or frames[-1] - frames[0] < minimum_frame_span
            ):
                continue
            evidence[center_color] = candidates
        return evidence

    def near_uniform_face_count(self, observations=None):
        evidence = self.uniform_face_evidence(
            observations=observations,
            minimum_support=3,
            minimum_matching_cells=7,
            minimum_quality=0.66,
            minimum_contrast=10.0,
            minimum_color_confidence=0.45,
            minimum_temporal_bins=2,
            minimum_frame_span=2,
        )
        return len(evidence)

    def solved_physical_diagnostic(self):
        """Build the exact solved diagnostic without ambiguous orientation search."""
        color_to_face = self._preferred_color_mapping()
        transforms = (0,) * len(STANDARD_FACE_ORDER)
        cube_string = "".join(face * 9 for face in STANDARD_FACE_ORDER)
        orientation = {
            "transforms": dict(zip(STANDARD_FACE_ORDER, transforms)),
            "color_to_face": {
                self.color_names[color]: face
                for color, face in color_to_face.items()
            },
            "mirrored_faces": [],
            "cube_string": cube_string,
            "partial_evidence_score": 0.0,
            "partial_evidence_comparisons": 0,
            "camera_pose": self._camera_pose(color_to_face, transforms),
        }
        return {
            "physically_valid": True,
            "minimum_piece_errors": 0,
            "best_standard_orientation": orientation,
        }

    def _frame_ranges(self, frames):
        if not frames:
            return []
        frames = sorted(set(frames))
        ranges = []
        start = previous = frames[0]
        maximum_gap = max(3, self.sample_step * 3)
        for frame in frames[1:]:
            if frame - previous > maximum_gap:
                ranges.append([start, previous])
                start = frame
            previous = frame
        ranges.append([start, previous])
        return ranges

    def _assign_face_with_counts(self, result, required):
        votes = np.asarray(result["votes"], dtype=np.float64)
        probabilities = votes / np.maximum(
            np.sum(votes, axis=1, keepdims=True), 1e-12
        )
        center_color = result["center_color"]
        required = list(required)
        required[center_color] -= 1
        if required[center_color] < 0:
            return None

        cells = [index for index in range(9) if index != 4]
        memo = {}

        def solve(position, remaining):
            key = (position, remaining)
            if key in memo:
                return memo[key]
            if position == len(cells):
                return (0.0, []) if not any(remaining) else (np.inf, [])

            index = cells[position]
            best = (np.inf, [])
            for color, count in enumerate(remaining):
                if count <= 0:
                    continue
                next_remaining = list(remaining)
                next_remaining[color] -= 1
                tail_cost, tail = solve(
                    position + 1, tuple(next_remaining)
                )
                cost = -np.log(
                    max(float(probabilities[index, color]), 1e-12)
                ) + tail_cost
                if cost < best[0]:
                    best = (cost, [color] + tail)
            memo[key] = best
            return best

        cost, assigned = solve(0, tuple(required))
        if not np.isfinite(cost):
            return None
        state = np.full(9, center_color, dtype=int)
        for index, color in zip(cells, assigned):
            state[index] = color
        raw = np.argmax(votes, axis=1).astype(int)
        raw_cost = float(
            np.sum(
                -np.log(
                    np.maximum(
                        probabilities[np.arange(9), raw], 1e-12
                    )
                )
            )
        )
        return {
            "state": state,
            "cost": float(cost),
            "penalty": float(cost - raw_cost),
            "raw": raw,
        }

    def complete_uncertain_face(self):
        if len(self.face_results) != 6:
            return None
        raw_states = {
            color: np.argmax(
                np.asarray(result["votes"], dtype=np.float64), axis=1
            ).astype(int)
            for color, result in self.face_results.items()
        }
        candidates = []
        for uncertain_color, result in self.face_results.items():
            counts = np.zeros(6, dtype=int)
            for color, state in raw_states.items():
                if color != uncertain_color:
                    counts += np.bincount(state, minlength=6)
            required = 9 - counts
            if np.any(required < 0) or int(np.sum(required)) != 9:
                continue
            if required[uncertain_color] != 1:
                continue
            assignment = self._assign_face_with_counts(result, required)
            if assignment is None:
                continue
            reliability = (
                result["accepted_observations"]
                * max(0.1, 1.0 - result["mean_alignment_error"])
            )
            candidates.append(
                (
                    assignment["penalty"] + 0.003 * reliability,
                    uncertain_color,
                    required,
                    assignment,
                )
            )
        if not candidates:
            for color, result in self.face_results.items():
                result["state"] = raw_states[color].tolist()
            return None

        _, uncertain_color, required, assignment = min(
            candidates, key=lambda item: item[0]
        )
        for color, result in self.face_results.items():
            raw = raw_states[color]
            result["raw_state"] = raw.tolist()
            result["state"] = raw.tolist()
            result["count_completed"] = False
            result["count_corrected"] = []
        result = self.face_results[uncertain_color]
        result["state"] = assignment["state"].tolist()
        result["count_completed"] = True
        result["count_corrected"] = [
            index
            for index, (before, after) in enumerate(
                zip(assignment["raw"], assignment["state"])
            )
            if before != after
        ]
        for index in result["count_corrected"]:
            result["confidence"][index] = -abs(result["confidence"][index])
        return {
            "face": self.color_names[uncertain_color],
            "required_counts": {
                self.color_names[color]: int(count)
                for color, count in enumerate(required)
                if count
            },
            "corrected_indices": result["count_corrected"],
            "assignment_penalty": assignment["penalty"],
        }

    def _partial_evidence_score(
        self,
        color_to_face,
        transforms,
        transformed_faces,
    ):
        normal_to_face = {
            tuple(normal.tolist()): face
            for face, (normal, _, _) in FACE_GEOMETRY.items()
        }
        detector_edges = {
            "right": [2, 5, 8],
            "left": [0, 3, 6],
            "down": [6, 7, 8],
            "up": [0, 1, 2],
        }
        score = 0.0
        comparisons = 0
        for observation in self.observations:
            main_face = color_to_face.get(
                observation.get("center_color", -1)
            )
            if main_face is None:
                continue
            alignment = observation.get("face_alignment_transform")
            if alignment is None:
                continue
            transform = _compose_grid_transforms(
                alignment,
                transforms[STANDARD_FACE_ORDER.index(main_face)],
            )
            mapped = _mapped_positions(transform)
            main_normal, main_u, main_v = FACE_GEOMETRY[main_face]
            for partial in observation.get("partials", []):
                partial_reliability = float(
                    partial.get("reliability", 1.0)
                )
                region = partial["source"].replace("partial_", "")
                detector_indices = detector_edges.get(region)
                if detector_indices is None:
                    continue
                mapped_edge = [mapped[index] for index in detector_indices]
                main_side = _side_from_positions(mapped_edge)
                if main_side is None:
                    continue
                side_vector = {
                    "right": main_u,
                    "left": -main_u,
                    "down": main_v,
                    "up": -main_v,
                }[main_side]
                neighbor = normal_to_face.get(tuple(side_vector.tolist()))
                if neighbor is None:
                    continue
                _, neighbor_u, neighbor_v = FACE_GEOMETRY[neighbor]
                neighbor_side = None
                for side, vector in (
                    ("right", neighbor_u),
                    ("left", -neighbor_u),
                    ("down", neighbor_v),
                    ("up", -neighbor_v),
                ):
                    if np.array_equal(vector, main_normal):
                        neighbor_side = side
                        break
                if neighbor_side is None:
                    continue

                first_row, first_column = mapped_edge[0]
                last_row, last_column = mapped_edge[-1]
                tangent = (
                    (last_column - first_column) * main_u
                    + (last_row - first_row) * main_v
                )
                canonical_tangent = (
                    neighbor_u
                    if neighbor_side in ("up", "down")
                    else neighbor_v
                )
                edge = _edge_indices(neighbor_side)
                if float(np.dot(tangent, canonical_tangent)) < 0.0:
                    edge = list(reversed(edge))
                expected = transformed_faces[neighbor][edge]
                for slot in partial.get("slots", []):
                    slot_index = int(slot["slot"])
                    label = int(slot.get("label", -1))
                    if not 0 <= slot_index < 3 or label < 0:
                        continue
                    confidence = float(
                        slot.get("color_confidence", slot["confidence"])
                    ) * partial_reliability
                    comparisons += 1
                    if label == int(expected[slot_index]):
                        score += confidence
                    else:
                        score -= 0.65 * confidence
        return score, comparisons

    def _camera_pose(self, color_to_face, transforms):
        for require_partials in (True, False):
            for observation in reversed(self.observations):
                if require_partials and not observation.get("partials"):
                    continue
                center_color = observation.get("center_color", -1)
                main_face = color_to_face.get(center_color)
                if main_face is None or observation.get("visible", 0) < 9:
                    continue
                alignment = observation.get("face_alignment_transform")
                if alignment is None:
                    continue
                transform = _compose_grid_transforms(
                    alignment,
                    transforms[STANDARD_FACE_ORDER.index(main_face)],
                )
                mapped = _mapped_positions(transform)
                center = np.asarray(mapped[4], dtype=float)
                right = np.asarray(mapped[5], dtype=float) - center
                down = np.asarray(mapped[7], dtype=float) - center
                normal, axis_u, axis_v = FACE_GEOMETRY[main_face]
                screen_right = right[1] * axis_u + right[0] * axis_v
                screen_down = down[1] * axis_u + down[0] * axis_v
                model_to_camera = np.vstack(
                    [screen_right, -screen_down, normal]
                ).astype(float)
                return {
                    "anchor_frame": int(observation["frame"]),
                    "anchor_face": main_face,
                    "anchor_color": self.color_names[center_color],
                    "detector_transform": int(transform),
                    "model_to_camera": model_to_camera.tolist(),
                    "visible_regions": [
                        partial["source"].replace("partial_", "")
                        for partial in observation.get("partials", [])
                    ],
                }
        return None

    def analyze_physical_consistency(self):
        minimum_error = np.inf
        best = None
        has_partial_evidence = any(
            observation.get("partials") for observation in self.observations
        )
        face_indices = {
            face: index for index, face in enumerate(STANDARD_FACE_ORDER)
        }
        transform_combinations = np.indices(
            (8,) * len(STANDARD_FACE_ORDER), dtype=np.uint8
        ).reshape(len(STANDARD_FACE_ORDER), -1).T

        def piece_masks(selected_faces, slots):
            masks = []
            for slot in slots:
                mask = np.zeros(len(selected_faces), dtype=np.uint8)
                for face, sticker in slot:
                    values = selected_faces[
                        :, face_indices[face], sticker
                    ]
                    mask |= (1 << values).astype(np.uint8)
                masks.append(mask)
            return np.stack(masks, axis=1)

        def family_errors(masks, valid_masks):
            valid = np.isin(masks, valid_masks)
            invalid_errors = np.count_nonzero(~valid, axis=1)
            ordered = np.sort(masks, axis=1)
            duplicates = ordered[:, 1:] == ordered[:, :-1]
            duplicate_valid = np.isin(ordered[:, 1:], valid_masks)
            duplicate_errors = np.count_nonzero(
                duplicates & duplicate_valid, axis=1
            )
            return invalid_errors + duplicate_errors

        corner_masks = np.asarray(
            [
                sum(1 << face_indices[face] for face in piece)
                for piece in CORNER_POSITIONS
            ],
            dtype=np.uint8,
        )
        edge_masks = np.asarray(
            [
                sum(1 << face_indices[face] for face in piece)
                for piece in EDGE_POSITIONS
            ],
            dtype=np.uint8,
        )
        for color_to_face in (self._preferred_color_mapping(),):
            base_faces = {
                color_to_face[color]: np.asarray(result["state"], dtype=int)
                for color, result in self.face_results.items()
            }
            transformed = {
                face: [
                    _transform_grid(base_faces[face], transform)
                    for transform in range(8)
                ]
                for face in STANDARD_FACE_ORDER
            }
            transformed_labels = np.empty((6, 8, 9), dtype=np.uint8)
            for face_index, face in enumerate(STANDARD_FACE_ORDER):
                for transform in range(8):
                    transformed_labels[face_index, transform] = [
                        face_indices[color_to_face[int(color)]]
                        for color in transformed[face][transform]
                    ]
            selected_faces = transformed_labels[
                np.arange(6)[None, :], transform_combinations
            ]
            errors = family_errors(
                piece_masks(selected_faces, CORNER_SLOTS),
                corner_masks,
            )
            errors += family_errors(
                piece_masks(selected_faces, EDGE_SLOTS),
                edge_masks,
            )
            minimum_error = min(minimum_error, int(np.min(errors)))
            valid_candidates = []
            for candidate_index in np.flatnonzero(errors == 0):
                transforms = tuple(
                    int(value)
                    for value in transform_combinations[candidate_index]
                )
                transformed_faces = {
                    face: transformed[face][transform]
                    for face, transform in zip(
                        STANDARD_FACE_ORDER, transforms
                    )
                }
                partial_score, comparisons = self._partial_evidence_score(
                    color_to_face,
                    transforms,
                    transformed_faces,
                )
                labels = [
                    STANDARD_FACE_ORDER[int(value)]
                    for value in selected_faces[candidate_index].reshape(-1)
                ]
                valid_candidates.append(
                    (
                        partial_score,
                        comparisons,
                        transforms,
                        labels,
                    )
                )
                if not has_partial_evidence:
                    break
            if valid_candidates:
                (
                    partial_score,
                    comparisons,
                    transforms,
                    labels,
                ) = max(
                    valid_candidates,
                    key=lambda item: (
                        item[0],
                        item[1],
                        -sum(transform >= 4 for transform in item[2]),
                    ),
                )
                best = {
                    "transforms": dict(
                        zip(STANDARD_FACE_ORDER, transforms)
                    ),
                    "color_to_face": {
                        self.color_names[color]: face
                        for color, face in color_to_face.items()
                    },
                    "mirrored_faces": [
                        face
                        for face, transform in zip(
                            STANDARD_FACE_ORDER, transforms
                        )
                        if transform >= 4
                    ],
                    "cube_string": "".join(labels),
                    "partial_evidence_score": float(partial_score),
                    "partial_evidence_comparisons": int(comparisons),
                }
                best["camera_pose"] = self._camera_pose(
                    color_to_face, transforms
                )
                break
        return {
            "physically_valid": minimum_error == 0,
            "minimum_piece_errors": int(minimum_error),
            "best_standard_orientation": best,
        }

    def balance_color_counts(self):
        if len(self.face_results) != 6:
            return
        face_colors = sorted(self.face_results)
        cells = []
        for face_color in face_colors:
            result = self.face_results[face_color]
            votes = np.asarray(result["votes"], dtype=float)
            for index in range(9):
                scores = votes[index] + 1e-6
                scores /= np.sum(scores)
                cells.append(
                    {
                        "face_color": face_color,
                        "index": index,
                        "scores": scores,
                        "fixed": index == 4,
                    }
                )

        source = 0
        cell_offset = 1
        color_offset = cell_offset + len(cells)
        sink = color_offset + 6
        graph = [[] for _ in range(sink + 1)]

        def add_edge(start, end, capacity, cost):
            graph[start].append([end, capacity, cost, len(graph[end])])
            graph[end].append([start, 0, -cost, len(graph[start]) - 1])

        for cell_index, cell in enumerate(cells):
            node = cell_offset + cell_index
            add_edge(source, node, 1, 0.0)
            for color in range(6):
                if cell["fixed"] and color != cell["face_color"]:
                    continue
                cost = -float(np.log(max(cell["scores"][color], 1e-9)))
                add_edge(node, color_offset + color, 1, cost)
        for color in range(6):
            add_edge(color_offset + color, sink, 9, 0.0)

        potential = [0.0] * len(graph)
        flow = 0
        while flow < len(cells):
            distance = [float("inf")] * len(graph)
            previous = [None] * len(graph)
            distance[source] = 0.0
            queue = [(0.0, source)]
            while queue:
                current_distance, node = heapq.heappop(queue)
                if current_distance != distance[node]:
                    continue
                for edge_index, edge in enumerate(graph[node]):
                    target, capacity, cost, _ = edge
                    if capacity <= 0:
                        continue
                    reduced = cost + potential[node] - potential[target]
                    new_distance = current_distance + reduced
                    if new_distance + 1e-12 < distance[target]:
                        distance[target] = new_distance
                        previous[target] = (node, edge_index)
                        heapq.heappush(queue, (new_distance, target))
            if previous[sink] is None:
                raise RuntimeError("Unable to satisfy global color counts")
            for node in range(len(graph)):
                if distance[node] < float("inf"):
                    potential[node] += distance[node]
            node = sink
            while node != source:
                parent, edge_index = previous[node]
                edge = graph[parent][edge_index]
                edge[1] -= 1
                reverse_index = edge[3]
                graph[node][reverse_index][1] += 1
                node = parent
            flow += 1

        assignments = []
        for cell_index, cell in enumerate(cells):
            node = cell_offset + cell_index
            assigned = None
            for edge in graph[node]:
                target, capacity, _, reverse_index = edge
                if not color_offset <= target < color_offset + 6:
                    continue
                reverse = graph[target][reverse_index]
                if reverse[1] > 0:
                    assigned = target - color_offset
                    break
            if assigned is None:
                raise RuntimeError("Missing color assignment")
            assignments.append(assigned)

        cursor = 0
        for face_color in face_colors:
            result = self.face_results[face_color]
            state = assignments[cursor : cursor + 9]
            cursor += 9
            result["state"] = state
            votes = np.asarray(result["votes"], dtype=float)
            confidence = []
            for index, color in enumerate(state):
                scores = votes[index] + 1e-6
                scores /= np.sum(scores)
                alternatives = np.delete(scores, color)
                confidence.append(
                    float(np.clip(scores[color] - np.max(alternatives), -1.0, 1.0))
                )
            result["confidence"] = confidence

    def _standard_color_mappings(self):
        by_name = {
            name: cluster for cluster, name in self.color_names.items()
        }
        mappings = []
        for flip_ud, flip_fb, flip_rl in itertools.product(
            (False, True), repeat=3
        ):
            mapping = {}
            first, second = (
                ("yellow", "white") if flip_ud else ("white", "yellow")
            )
            mapping[by_name[first]] = "U"
            mapping[by_name[second]] = "D"
            first, second = (
                ("orange", "red") if flip_fb else ("red", "orange")
            )
            mapping[by_name[first]] = "F"
            mapping[by_name[second]] = "B"
            first, second = (
                ("blue", "green") if flip_rl else ("green", "blue")
            )
            mapping[by_name[first]] = "R"
            mapping[by_name[second]] = "L"
            mappings.append(mapping)
        return mappings

    def _preferred_color_mapping(self):
        by_name = {
            name: cluster for cluster, name in self.color_names.items()
        }
        return {
            by_name["white"]: "U",
            by_name["green"]: "R",
            by_name["red"]: "F",
            by_name["yellow"]: "D",
            by_name["blue"]: "L",
            by_name["orange"]: "B",
        }

    def _all_color_mappings(self):
        by_name = {
            name: cluster for cluster, name in self.color_names.items()
        }
        anchor = by_name.get("white", min(self.face_results))
        remaining_colors = [
            color for color in sorted(self.face_results) if color != anchor
        ]
        remaining_faces = [
            face for face in STANDARD_FACE_ORDER if face != "U"
        ]
        for faces in itertools.permutations(remaining_faces):
            yield {
                anchor: "U",
                **dict(zip(remaining_colors, faces)),
            }

    def _physical_error(self, labels):
        corners, edges = extract_pieces(labels)
        error = 0
        seen = set()
        for piece in corners:
            key = "".join(sorted(piece))
            if key not in VALID_CORNERS or key in seen:
                error += 1
            seen.add(key)
        seen = set()
        for piece in edges:
            key = "".join(sorted(piece))
            if key not in VALID_EDGES or key in seen:
                error += 1
            seen.add(key)
        return error

    def _assign_piece_family(
        self,
        slots,
        pieces,
        probabilities,
        face_to_color,
    ):
        """Return minimum-cost assignments keyed by permutation parity.

        Corner stickers only admit three cyclic orientations. Edges admit two
        orientations. The dynamic-programming state enforces the global
        corner-twist or edge-flip sum while also tracking permutation parity.
        """
        orientation_modulus = len(pieces[0])
        options = []
        for slot in slots:
            slot_options = []
            for piece in pieces:
                piece_options = []
                for orientation_index in range(orientation_modulus):
                    orientation = (
                        piece[orientation_index:]
                        + piece[:orientation_index]
                    )
                    cost = 0.0
                    for (face, sticker), expected_face in zip(
                        slot, orientation
                    ):
                        color = face_to_color[expected_face]
                        probability = probabilities[face][sticker, color]
                        cost -= np.log(max(float(probability), 1e-12))
                    piece_options.append((cost, orientation))
                slot_options.append(piece_options)
            options.append(slot_options)

        # (used pieces, orientation sum, permutation parity) -> (cost, path)
        states = {(0, 0, 0): (0.0, [])}
        for slot_index in range(len(slots)):
            next_states = {}
            for (mask, orientation_sum, parity), (base_cost, path) in states.items():
                for piece_index in range(len(pieces)):
                    bit = 1 << piece_index
                    if mask & bit:
                        continue
                    larger_used = sum(
                        1
                        for previous in range(piece_index + 1, len(pieces))
                        if mask & (1 << previous)
                    )
                    next_parity = parity ^ (larger_used & 1)
                    for orientation_index, (
                        option_cost,
                        orientation,
                    ) in enumerate(options[slot_index][piece_index]):
                        next_sum = (
                            orientation_sum + orientation_index
                        ) % orientation_modulus
                        key = (mask | bit, next_sum, next_parity)
                        total_cost = base_cost + option_cost
                        if (
                            key not in next_states
                            or total_cost < next_states[key][0]
                        ):
                            next_states[key] = (
                                total_cost,
                                path + [orientation],
                            )
            states = next_states

        full_mask = (1 << len(pieces)) - 1
        return {
            parity: states[(full_mask, 0, parity)]
            for parity in (0, 1)
            if (full_mask, 0, parity) in states
        }

    def _correct_orientation_candidate(
        self,
        color_to_face,
        transforms,
    ):
        face_to_color = {
            face: color for color, face in color_to_face.items()
        }
        probabilities = {}
        observed = {}
        for face, transform in zip(STANDARD_FACE_ORDER, transforms):
            color = face_to_color[face]
            votes = np.asarray(
                self.face_results[color]["votes"], dtype=np.float64
            )
            votes = _transform_cells(votes, transform)
            probabilities[face] = votes / np.maximum(
                np.sum(votes, axis=1, keepdims=True), 1e-12
            )
            state = self.face_results[color]["state"]
            observed[face] = _transform_grid(state, transform).astype(int)

        corner_assignments = self._assign_piece_family(
            CORNER_SLOTS,
            CORNER_POSITIONS,
            probabilities,
            face_to_color,
        )
        edge_assignments = self._assign_piece_family(
            EDGE_SLOTS,
            EDGE_POSITIONS,
            probabilities,
            face_to_color,
        )
        common_parities = set(corner_assignments) & set(edge_assignments)
        if not common_parities:
            return None
        parity = min(
            common_parities,
            key=lambda value: (
                corner_assignments[value][0]
                + edge_assignments[value][0]
            ),
        )
        corner_cost, corner_orientations = corner_assignments[parity]
        edge_cost, edge_orientations = edge_assignments[parity]

        corrected = {
            face: np.full(9, -1, dtype=int)
            for face in STANDARD_FACE_ORDER
        }
        for face in STANDARD_FACE_ORDER:
            corrected[face][4] = face_to_color[face]
        for slots, orientations in (
            (CORNER_SLOTS, corner_orientations),
            (EDGE_SLOTS, edge_orientations),
        ):
            for slot, orientation in zip(slots, orientations):
                for (face, sticker), expected_face in zip(
                    slot, orientation
                ):
                    corrected[face][sticker] = face_to_color[expected_face]

        cube_labels = []
        corrections = []
        for face in STANDARD_FACE_ORDER:
            for sticker, color in enumerate(corrected[face]):
                cube_labels.append(color_to_face[int(color)])
                previous = int(observed[face][sticker])
                if previous != color:
                    corrections.append(
                        {
                            "face": face,
                            "index": sticker,
                            "from": self.color_names[previous],
                            "to": self.color_names[int(color)],
                            "probability_from": float(
                                probabilities[face][sticker, previous]
                            ),
                            "probability_to": float(
                                probabilities[face][sticker, color]
                            ),
                        }
                    )
        return {
            "cost": float(corner_cost + edge_cost),
            "corrected": corrected,
            "cube_labels": cube_labels,
            "corrections": corrections,
        }

    def _orientation_candidate_lower_bound(
        self,
        color_to_face,
        transforms,
    ):
        face_to_color = {
            face: color for color, face in color_to_face.items()
        }
        probabilities = {}
        for face, transform in zip(STANDARD_FACE_ORDER, transforms):
            color = face_to_color[face]
            votes = np.asarray(
                self.face_results[color]["votes"], dtype=np.float64
            )
            votes = _transform_cells(votes, transform)
            probabilities[face] = votes / np.maximum(
                np.sum(votes, axis=1, keepdims=True), 1e-12
            )

        lower_bound = 0.0
        for slots, pieces in (
            (CORNER_SLOTS, CORNER_POSITIONS),
            (EDGE_SLOTS, EDGE_POSITIONS),
        ):
            orientation_count = len(pieces[0])
            for slot in slots:
                best = np.inf
                for piece in pieces:
                    for orientation_index in range(orientation_count):
                        orientation = (
                            piece[orientation_index:]
                            + piece[:orientation_index]
                        )
                        cost = 0.0
                        for (face, sticker), expected_face in zip(
                            slot, orientation
                        ):
                            color = face_to_color[expected_face]
                            cost -= np.log(
                                max(
                                    float(
                                        probabilities[face][sticker, color]
                                    ),
                                    1e-12,
                                )
                            )
                        best = min(best, cost)
                lower_bound += best
        return float(lower_bound)

    def orient_cube(self):
        if len(self.face_results) != 6:
            return None
        ranked_candidates = []
        minimum_error = np.inf
        color_to_face = self._preferred_color_mapping()
        for color_to_face in (color_to_face,):
            base_faces = {
                color_to_face[color]: np.asarray(result["state"], dtype=int)
                for color, result in self.face_results.items()
            }
            transformed_faces = {
                face: [
                    _transform_grid(base_faces[face], transform)
                    for transform in range(4)
                ]
                for face in STANDARD_FACE_ORDER
            }
            for transforms in itertools.product(range(4), repeat=6):
                labels = []
                for face, transform in zip(STANDARD_FACE_ORDER, transforms):
                    values = transformed_faces[face][transform]
                    labels.extend(
                        color_to_face[int(color)] for color in values
                    )
                error = self._physical_error(labels)
                minimum_error = min(minimum_error, error)
                if error <= 7:
                    ranked_candidates.append(
                        (error, color_to_face, transforms)
                    )

        ranked_candidates.sort(key=lambda item: item[0])
        candidates = [
            (color_to_face, transforms)
            for error, color_to_face, transforms in ranked_candidates
            if error <= minimum_error + 2
        ]
        candidates = sorted(
            candidates,
            key=lambda item: self._orientation_candidate_lower_bound(
                item[0], item[1]
            ),
        )[:8]

        solutions = []
        for color_to_face, transforms in candidates:
            corrected = self._correct_orientation_candidate(
                color_to_face, transforms
            )
            if corrected is None:
                continue
            if not check_physical_validity(corrected["cube_labels"]):
                continue
            solutions.append(
                {
                    **corrected,
                    "transforms": dict(
                        zip(STANDARD_FACE_ORDER, transforms)
                    ),
                    "color_to_face": {
                        self.color_names[color]: face
                        for color, face in color_to_face.items()
                    },
                }
            )
        if not solutions:
            return None
        solutions.sort(
            key=lambda item: (item["cost"], len(item["corrections"]))
        )
        best = solutions[0]

        face_to_color = {
            face: color
            for color, face in next(
                mapping
                for mapping, transforms in candidates
                if dict(zip(STANDARD_FACE_ORDER, transforms))
                == best["transforms"]
                and {
                    self.color_names[color]: face
                    for color, face in mapping.items()
                }
                == best["color_to_face"]
            ).items()
        }
        serializable_best = {
            key: value
            for key, value in best.items()
            if key != "corrected"
        }
        serializable_best["cube_string"] = "".join(best["cube_labels"])
        serializable_best["faces"] = {
            face: values.tolist()
            for face, values in best["corrected"].items()
        }
        transform_tuple = tuple(
            best["transforms"][face] for face in STANDARD_FACE_ORDER
        )
        partial_score, comparisons = self._partial_evidence_score(
            color_to_face,
            transform_tuple,
            best["corrected"],
        )
        serializable_best["mirrored_faces"] = []
        serializable_best["partial_evidence_score"] = float(partial_score)
        serializable_best["partial_evidence_comparisons"] = int(comparisons)
        serializable_best["camera_pose"] = self._camera_pose(
            color_to_face, transform_tuple
        )
        return {
            "solution": serializable_best,
            "num_valid_orientations": len(solutions),
            "minimum_raw_piece_errors": int(minimum_error),
        }

    def build_result(self, video_path="", physical_diagnostic=None):
        if physical_diagnostic is None:
            physical_diagnostic = self.analyze_physical_consistency()
        faces = {}
        for color, result in self.face_results.items():
            name = self.color_names[color]
            faces[name] = {
                **result,
                "state_names": [
                    self.color_names[int(value)] for value in result["state"]
                ],
            }
        prototypes = {
            self.color_names[index]: self.color_prototypes[index].tolist()
            for index in range(6)
        }
        return {
            "video": os.path.abspath(video_path) if video_path else "",
            "num_observations": len(self.observations),
            "color_prototypes_lab": prototypes,
            "faces": faces,
            "count_completion": None,
            "physical_diagnostic": physical_diagnostic,
        }

    def reconstruct(self, video_path):
        self.extract_observations(video_path)
        self.calibrate_colors()
        self.discretize_observations()
        self.fuse_faces()
        return self.build_result(video_path)


def render_report(result, output_path):
    colors = {
        "white": (235, 235, 235),
        "yellow": (40, 220, 235),
        "red": (40, 40, 230),
        "orange": (20, 120, 240),
        "green": (40, 180, 60),
        "blue": (210, 90, 30),
    }
    face_order = ["white", "red", "green", "yellow", "orange", "blue"]
    canvas = np.full((650, 980, 3), 35, dtype=np.uint8)
    for face_index, face_name in enumerate(face_order):
        face = result["faces"].get(face_name)
        row, column = divmod(face_index, 3)
        origin_x = 35 + column * 320
        origin_y = 45 + row * 300
        cv2.putText(
            canvas,
            face_name.upper(),
            (origin_x, origin_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        if face is None:
            continue
        state = face["state_names"]
        confidence = face["confidence"]
        for index, sticker in enumerate(state):
            cell_row, cell_column = divmod(index, 3)
            x0 = origin_x + cell_column * 82
            y0 = origin_y + cell_row * 82
            cv2.rectangle(
                canvas,
                (x0, y0),
                (x0 + 72, y0 + 72),
                colors[sticker],
                -1,
            )
            cv2.rectangle(
                canvas, (x0, y0), (x0 + 72, y0 + 72), (5, 5, 5), 4
            )
            cv2.putText(
                canvas,
                f"{confidence[index]:.2f}",
                (x0 + 8, y0 + 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 0, 0),
                1,
            )
        cv2.putText(
            canvas,
            (
                f"frames {face['accepted_observations']}/"
                f"{face['observations']}  medoid {face['medoid_frame']}"
            ),
            (origin_x, origin_y + 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 220, 220),
            1,
        )
    cv2.imwrite(output_path, canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default="Screen Video2.mp4")
    parser.add_argument(
        "--output", default=os.path.join("tests", "reconstruction")
    )
    parser.add_argument("--sample-step", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    reconstructor = CubeVideoReconstructor(sample_step=args.sample_step)
    result = reconstructor.reconstruct(args.video)
    json_path = os.path.join(args.output, "cube_state.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=_json_value)
    render_report(result, os.path.join(args.output, "cube_faces.jpg"))

    print(f"Observations: {result['num_observations']}")
    print(f"Faces reconstructed: {len(result['faces'])}/6")
    for name, face in result["faces"].items():
        rows = [
            " ".join(face["state_names"][row * 3 : row * 3 + 3])
            for row in range(3)
        ]
        print(f"\n{name.upper()} ({face['accepted_observations']} frames)")
        print("\n".join(rows))
    diagnostic = result["physical_diagnostic"]
    print(
        "\nVisual reconstruction complete. "
        f"Physical piece errors: {diagnostic['minimum_piece_errors']}"
    )


if __name__ == "__main__":
    main()
