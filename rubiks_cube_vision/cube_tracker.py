import math

import numpy as np


def _lab_distance(first, second):
    delta = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    delta[0] *= 0.35
    return float(np.linalg.norm(delta))


def _rotate_index(index, times):
    for _ in range(times % 4):
        row, column = divmod(index, 3)
        index = column * 3 + (2 - row)
    return index


class CubeTracker:
    """Accumulates observations by physical center color.

    Standard U/R/F/D/L/B labels cannot be assigned until relative face pose is
    known. This tracker therefore keeps C0..C5 physical-color faces and aligns
    repeated observations by their sticker pattern.
    """

    def __init__(self):
        self.color_clusters = {}
        self.cluster_counts = {}
        self.cluster_to_face = {}
        self.face_beliefs = {}
        self.last_face_label = None
        self.last_orientation = 0
        self.partial_aux_observations = []
        self.accepted_count = 0
        self.pending_count = 0
        self.hypotheses = [{"belief": {}, "weight": 1.0}]

    def classify_cluster(self, lab, max_distance=22.0):
        if lab is None or not self.color_clusters:
            return None
        distances = {
            cluster_id: _lab_distance(lab, prototype)
            for cluster_id, prototype in self.color_clusters.items()
        }
        cluster_id = min(distances, key=distances.get)
        return cluster_id if distances[cluster_id] <= max_distance else None

    def _get_center_cluster(self, lab, confidence):
        if lab is None or confidence < 0.42:
            return None
        cluster_id = self.classify_cluster(lab)
        if cluster_id is None:
            if len(self.color_clusters) >= 6:
                cluster_id = min(
                    self.color_clusters,
                    key=lambda key: _lab_distance(lab, self.color_clusters[key]),
                )
            else:
                cluster_id = f"C{len(self.color_clusters)}"
                self.color_clusters[cluster_id] = np.asarray(lab, dtype=float)
                self.cluster_counts[cluster_id] = 0.0
                self.face_beliefs[cluster_id] = [
                    {"mean": None, "weight": 0.0, "m2": 0.0} for _ in range(9)
                ]

        old_weight = self.cluster_counts.get(cluster_id, 0.0)
        update_weight = max(0.2, confidence)
        prototype = self.color_clusters[cluster_id]
        self.color_clusters[cluster_id] = (
            prototype * old_weight + np.asarray(lab) * update_weight
        ) / max(old_weight + update_weight, 1e-6)
        self.cluster_counts[cluster_id] = old_weight + update_weight
        return cluster_id

    def resolve_face_label(self, cluster_id):
        if cluster_id is None:
            return None
        return self.cluster_to_face.get(cluster_id, cluster_id)

    def _orientation_score(self, observation, cluster_id, orientation):
        belief = self.face_beliefs[cluster_id]
        total = 0.0
        comparisons = 0
        for index, visible in enumerate(observation["visible_mask"]):
            if not visible:
                continue
            target = belief[_rotate_index(index, orientation)]
            if target["mean"] is None or target["weight"] < 0.5:
                continue
            distance = _lab_distance(observation["lab_colors"][index], target["mean"])
            total += min(distance, 45.0)
            comparisons += 1
        if comparisons < 2:
            return None
        return total / comparisons

    def _choose_orientation(self, observation, cluster_id):
        scored = []
        for orientation in range(4):
            score = self._orientation_score(observation, cluster_id, orientation)
            if score is not None:
                scored.append((score, orientation))
        if not scored:
            if cluster_id == self.last_face_label:
                return (self.last_orientation // 90) % 4
            return 0
        scored.sort()
        return scored[0][1]

    def _update_face(self, observation, cluster_id, orientation):
        belief = self.face_beliefs[cluster_id]
        confidences = observation.get("confidences", [1.0] * 9)
        for index, visible in enumerate(observation["visible_mask"]):
            if not visible:
                continue
            target_index = _rotate_index(index, orientation)
            sample = np.asarray(observation["lab_colors"][index], dtype=float)
            weight = max(0.08, float(confidences[index]))
            target = belief[target_index]
            if target["mean"] is None:
                target["mean"] = sample
                target["weight"] = weight
                target["m2"] = 0.0
                continue
            old_weight = target["weight"]
            delta = _lab_distance(sample, target["mean"])
            # A face turn changes sticker positions. Until move inference is
            # implemented, do not average a new state into a stable old state.
            if old_weight >= 1.5 and delta > 22.0:
                continue
            new_weight = old_weight + weight
            target["mean"] = (
                target["mean"] * old_weight + sample * weight
            ) / new_weight
            target["m2"] += weight * delta * delta
            target["weight"] = new_weight

    def process_observation(self, observation, main_face_identity=None, main_orientation=0):
        if observation.get("type") == "partial_edge":
            return {"status": "pending", "reason": "partial pose is not anchored"}
        center_lab = (
            observation["lab_colors"][4]
            if observation["visible_mask"][4]
            else None
        )
        confidence = observation.get("confidences", [0.0] * 9)[4]
        cluster_id = self.classify_cluster(center_lab)
        if cluster_id is None:
            return {"status": "pending", "reason": "center color is unknown"}
        orientation = self._choose_orientation(observation, cluster_id)
        return {
            "status": "accepted",
            "face_identity": self.resolve_face_label(cluster_id),
            "cluster_id": cluster_id,
            "orientation": orientation * 90,
            "confidence": confidence,
        }

    def update(self, observations):
        self.accepted_count = 0
        self.pending_count = 0
        primary = next(
            (
                observation
                for observation in observations
                if observation.get("source") == "full_face"
            ),
            None,
        )
        if primary is None or not primary["visible_mask"][4]:
            self.pending_count += 1
            return

        center_lab = primary["lab_colors"][4]
        center_confidence = primary.get("confidences", [0.0] * 9)[4]
        cluster_id = self._get_center_cluster(center_lab, center_confidence)
        if cluster_id is None:
            self.pending_count += 1
            return

        orientation = self._choose_orientation(primary, cluster_id)
        self._update_face(primary, cluster_id, orientation)
        self.last_face_label = cluster_id
        self.last_orientation = orientation * 90
        self.accepted_count += 1

        for observation in observations:
            if observation.get("type") == "partial_edge":
                self.partial_aux_observations.append(observation)
        self.partial_aux_observations = self.partial_aux_observations[-120:]
        self.hypotheses = [
            {
                "belief": self.face_beliefs,
                "weight": 1.0,
            }
        ]

    def get_observed_facelets_count(self):
        return sum(
            cell["weight"] > 0.0
            for belief in self.face_beliefs.values()
            for cell in belief
        )

    def get_anchored_facelets_count(self):
        return sum(
            cell["weight"] >= 1.0
            for belief in self.face_beliefs.values()
            for cell in belief
        )

    def get_confirmed_facelets_count(self):
        confirmed = 0
        for belief in self.face_beliefs.values():
            for cell in belief:
                if cell["weight"] < 2.0:
                    continue
                rms = math.sqrt(cell["m2"] / max(cell["weight"], 1e-6))
                if rms < 16.0:
                    confirmed += 1
        return confirmed

    def get_color_state(self):
        state = {}
        for face_id, belief in self.face_beliefs.items():
            state[face_id] = [
                self.classify_cluster(cell["mean"]) if cell["mean"] is not None else None
                for cell in belief
            ]
        return state

    def get_debug_info(self, observations):
        labels = []
        for observation in observations:
            result = self.process_observation(observation)
            if result["status"] == "accepted":
                labels.append(
                    f"{result['face_identity']}@{result['orientation']}"
                )
            else:
                labels.append("Pend")
        return labels
