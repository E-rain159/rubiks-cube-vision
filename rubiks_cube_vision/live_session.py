import copy
import time
from collections import Counter

import numpy as np

from .cube_reconstructor import CubeVideoReconstructor
from .cube_solver import solve_cube


class LiveCubeSession:
    """Collects frame observations and periodically attempts a full rebuild."""

    def __init__(
        self,
        attempt_interval=60,
        minimum_observations=72,
        camera_mirrored=False,
    ):
        self.attempt_interval = attempt_interval
        self.six_face_attempt_interval = 24
        self.minimum_attempt_seconds = 3.0
        # Evenly sampled 360-observation snapshots preserve the validated
        # Video2/Video3 states while cutting background rebuild CPU time.
        self.max_reconstruction_observations = 360
        self.max_uniform_evidence_observations = 900
        self.minimum_observations = minimum_observations
        self.observations = []
        self.uniform_evidence_observations = []
        self.last_attempt_size = 0
        self.last_attempt_time = 0.0
        self.last_attempt_center_version = 0
        self.center_prototypes = []
        self.center_version = 0
        self.camera_mirrored = bool(camera_mirrored)
        self.best_progress_percent = 0.0
        self.last_progress = {
            "observations": 0,
            "faces": 0,
            "confirmed_faces": 0,
            "message": "等待魔方面进入画面",
            "progress_stage": "采集观测",
            "validation_stage": 0,
            "guidance_hint": "请将一个完整面正对镜头",
        }

    def add_frame(self, frame_index, observations, debug):
        accepted = False
        for face in observations:
            source = face.get("source", "")
            if source != "full_face" and not source.startswith(
                "secondary_face"
            ):
                continue
            accepted = (
                self._add_face_observation(
                    frame_index, face, observations, debug
                )
                or accepted
            )
        return accepted

    def _add_face_observation(
        self, frame_index, face, frame_observations, debug
    ):
        if not face["visible_mask"][4]:
            return False

        source = face.get("source", "full_face")
        is_secondary = source.startswith("secondary_face")
        visible = int(sum(face["visible_mask"]))
        contrast = float(
            face.get(
                "appearance_contrast",
                debug["full_face"].get("appearance_contrast", 0.0),
            )
        )
        chromatic_valid = bool(
            face.get(
                "chromatic_valid",
                debug["full_face"].get("chromatic_valid", False),
            )
        )
        appearance_valid = contrast >= 12.0 or chromatic_valid
        quality = float(face.get("quality", 0.0))
        plane_consistency = float(face.get("plane_consistency", 0.0))
        plane_outliers = int(face.get("plane_outliers", 9))
        area_consistency = float(face.get("area_consistency", 0.0))
        center_residual = float(face.get("center_residual", 1.0))
        matched_facelets = int(face.get("matched_facelets", visible))
        tracked_secondary = bool(face.get("tracked_secondary", False))
        tracking_only = bool(face.get("tracking_only", False))
        anchor_age = int(face.get("anchor_age", 99))
        optical_quality = float(face.get("optical_quality", 0.0))
        tracking_evidence = (
            tracking_only
            and anchor_age <= 4
            and optical_quality >= 0.42
            and visible >= (6 if is_secondary else 7)
            and appearance_valid
            and quality >= 0.68
        )
        complete_grid = (
            visible >= 9
            and matched_facelets >= 9
            and quality >= 0.78
            and appearance_valid
            and plane_consistency >= 0.80
            and plane_outliers <= 1
            and area_consistency >= 0.30
        )
        reliable_partial_grid = (
            visible >= 8
            and matched_facelets >= 8
            and quality >= 0.82
            and (contrast >= 15.0 or chromatic_valid)
            and plane_consistency >= 0.90
            and plane_outliers == 0
            and area_consistency >= 0.48
            and center_residual <= 0.18
        )
        reliable_secondary_grid = (
            is_secondary
            and visible >= 6
            and matched_facelets >= (5 if tracked_secondary else 6)
            and quality >= 0.70
            and appearance_valid
            and area_consistency >= 0.32
            and center_residual <= 0.25
            and (
                (
                    plane_consistency >= 0.82
                    and plane_outliers <= 1
                )
                or (
                    visible >= 7
                    and plane_consistency >= 0.88
                    and plane_outliers <= 2
                )
                or (
                    plane_consistency >= 0.78
                    and plane_outliers <= 1
                    and area_consistency >= 0.36
                    and center_residual <= 0.10
                    and contrast >= 20.0
                )
            )
        )
        if (
            not complete_grid
            and not reliable_partial_grid
            and not reliable_secondary_grid
            and not tracking_evidence
        ):
            return False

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
            * (visible / 9.0) ** 2
            * np.clip(contrast / 35.0, 0.45, 1.4)
            * float(face.get("evidence_weight", 1.0))
        )
        partials = []
        if not is_secondary:
            for item in frame_observations:
                if item.get("type") != "partial_edge":
                    continue
                partials.append(
                    {
                        "source": item["source"],
                        "reliability": float(
                            item.get("reliability", 1.0)
                        ),
                        "slots": [
                            {
                                "slot": int(edge["slot"]),
                                "lab": list(map(float, edge["lab"])),
                                "confidence": float(edge["confidence"]),
                                "area_ratio": float(
                                    edge.get("area_ratio", 1.0)
                                ),
                            }
                            for edge in item["edge_slots"]
                        ],
                    }
                )
        self.observations.append(
            {
                "frame": int(frame_index),
                "frame_id": int(face.get("frame_id", frame_index)),
                "timestamp": float(face.get("timestamp", 0.0)),
                "source": source,
                "labs": [
                    list(map(float, lab)) if lab is not None else None
                    for lab in face["lab_colors"]
                ],
                "confidence": confidence,
                "visible": visible,
                "quality": quality,
                "contrast": contrast,
                "chromatic_valid": chromatic_valid,
                "weight": float(observation_weight),
                "cell_area": cell_area,
                "frontalness": frontalness,
                "axis_balance": axis_balance,
                "geometry_score": float(geometry_score),
                "plane_consistency": plane_consistency,
                "plane_outliers": plane_outliers,
                "area_consistency": area_consistency,
                "center_residual": center_residual,
                "matched_facelets": matched_facelets,
                "tracking_only": tracking_only,
                "anchor_age": anchor_age,
                "optical_quality": optical_quality,
                "partials": partials,
                "camera_mirrored": self.camera_mirrored,
                "mode": debug["full_face"]["mode"],
            }
        )
        center_lab = face["lab_colors"][4]
        if center_lab is not None:
            center = np.asarray(center_lab, dtype=np.float64)
            if (
                not self.center_prototypes
                or min(
                    float(np.linalg.norm(center - known))
                    for known in self.center_prototypes
                )
                >= 18.0
            ):
                self.center_prototypes.append(center)
                self.center_version += 1
        return True

    def begin_attempt_snapshot(self):
        """Freeze reconstruction input without blocking future observations."""
        self.last_attempt_size = len(self.observations)
        self.last_attempt_time = time.monotonic()
        self.last_attempt_center_version = self.center_version
        observations = self.observations
        if len(observations) > self.max_reconstruction_observations:
            indices = np.linspace(
                0,
                len(observations) - 1,
                self.max_reconstruction_observations,
                dtype=int,
            )
            observations = [observations[index] for index in indices]
        uniform_observations = self._sample_uniform_evidence()
        return {
            "observations": copy.deepcopy(observations),
            "uniform_observations": copy.deepcopy(uniform_observations),
            "camera_mirrored": self.camera_mirrored,
            "best_progress_percent": self.best_progress_percent,
        }

    def _sample_uniform_evidence(self):
        candidates = [
            observation
            for observation in self.observations
            if sum(lab is not None for lab in observation.get("labs", [])) >= 8
            and float(observation.get("quality", 0.0)) >= 0.66
            and float(observation.get("contrast", 0.0)) >= 10.0
        ]
        if len(candidates) <= self.max_uniform_evidence_observations:
            return candidates

        prototypes = [
            np.asarray(prototype, dtype=np.float64)
            for prototype in self.center_prototypes
        ]
        if not prototypes:
            indices = np.linspace(
                0,
                len(candidates) - 1,
                self.max_uniform_evidence_observations,
                dtype=int,
            )
            return [candidates[index] for index in indices]

        grouped = {}
        for observation in candidates:
            center = observation.get("labs", [None] * 9)[4]
            if center is None:
                continue
            center = np.asarray(center, dtype=np.float64)
            group = int(
                np.argmin(
                    [
                        float(np.linalg.norm(center - prototype))
                        for prototype in prototypes
                    ]
                )
            )
            grouped.setdefault(group, []).append(observation)

        sampled = []
        per_group = max(
            1,
            self.max_uniform_evidence_observations // max(len(grouped), 1),
        )
        for group in sorted(grouped):
            values = grouped[group]
            if len(values) <= per_group:
                sampled.extend(values)
                continue
            indices = np.linspace(0, len(values) - 1, per_group, dtype=int)
            sampled.extend(values[index] for index in indices)
        if len(sampled) > self.max_uniform_evidence_observations:
            indices = np.linspace(
                0,
                len(sampled) - 1,
                self.max_uniform_evidence_observations,
                dtype=int,
            )
            sampled = [sampled[index] for index in indices]
        return sampled

    @classmethod
    def reconstruct_snapshot(cls, snapshot, video_path=""):
        worker = cls(
            attempt_interval=1,
            minimum_observations=1,
            camera_mirrored=snapshot["camera_mirrored"],
        )
        worker.observations = snapshot["observations"]
        worker.uniform_evidence_observations = snapshot.get(
            "uniform_observations", snapshot["observations"]
        )
        worker.best_progress_percent = float(
            snapshot.get("best_progress_percent", 0.0)
        )
        return worker.attempt_reconstruction(video_path)

    def merge_attempt_progress(self, progress):
        self.last_progress = dict(progress)
        self.best_progress_percent = max(
            self.best_progress_percent,
            float(progress.get("progress_percent", 0.0)),
        )

    def should_attempt(self):
        count = len(self.observations)
        faces = int(self.last_progress.get("faces", 0))
        if faces >= 6:
            interval = self.six_face_attempt_interval
        elif faces <= 1 and self.last_attempt_size:
            interval = max(self.attempt_interval, 180)
        elif faces <= 3:
            interval = max(self.attempt_interval, 90)
        else:
            interval = self.attempt_interval
        new_center = self.center_version > self.last_attempt_center_version
        enough_new_evidence = (
            new_center and count - self.last_attempt_size >= 12
        )
        return (
            count >= self.minimum_observations
            and (
                count - self.last_attempt_size >= interval
                or enough_new_evidence
            )
            and (
                time.monotonic() - self.last_attempt_time
                >= self.minimum_attempt_seconds
            )
        )

    def progress_snapshot(self):
        observations = len(self.observations)
        faces = int(self.last_progress.get("faces", 0))
        confirmed_faces = int(
            self.last_progress.get("confirmed_faces", 0)
        )
        validation_stage = int(
            self.last_progress.get("validation_stage", 0)
        )
        complete = bool(self.last_progress.get("complete", False))

        observation_progress = min(
            observations / max(self.minimum_observations, 1), 1.0
        )
        validation_bonus = {
            0: 0.0,
            1: 7.0,
            2: 13.0,
            3: 17.0,
            4: 20.0,
        }.get(validation_stage, 0.0)
        raw_progress = (
            15.0 * observation_progress
            + 30.0 * min(faces, 6) / 6.0
            + 35.0 * min(confirmed_faces, 6) / 6.0
            + validation_bonus
        )
        if complete:
            raw_progress = 100.0
        self.best_progress_percent = max(
            self.best_progress_percent,
            min(raw_progress, 100.0),
        )

        snapshot = dict(self.last_progress)
        snapshot.update(
            {
                "observations": observations,
                "progress_percent": self.best_progress_percent,
                "progress_value": int(
                    round(self.best_progress_percent * 10.0)
                ),
                "progress_detail": (
                    f"观测 {observations} · "
                    f"已发现 {faces}/6 · 已稳定 {confirmed_faces}/6"
                ),
            }
        )
        return snapshot

    @staticmethod
    def _face_is_confirmed(result):
        accepted = int(result["accepted_observations"])
        cell_observations = result.get("cell_observations", [0] * 9)
        minimum_cell_observations = min(cell_observations)
        confidence = float(
            np.mean(np.abs(result.get("confidence", [0.0])))
        )
        alignment_error = float(
            result.get("mean_alignment_error", 1.0)
        )
        if (
            accepted >= 8
            and minimum_cell_observations >= 4
            and confidence >= 0.65
            and alignment_error <= 0.10
        ):
            return True
        return (
            accepted >= 6
            and minimum_cell_observations >= 3
            and confidence >= 0.75
            and alignment_error <= 0.10
        )

    def attempt_reconstruction(self, video_path=""):
        self.last_attempt_size = len(self.observations)
        self.last_attempt_time = time.monotonic()
        observations = self.observations
        if len(observations) > self.max_reconstruction_observations:
            indices = np.linspace(
                0,
                len(observations) - 1,
                self.max_reconstruction_observations,
                dtype=int,
            )
            observations = [observations[index] for index in indices]
        reconstructor = CubeVideoReconstructor()
        reconstructor.observations = copy.deepcopy(observations)
        uniform_observations = copy.deepcopy(
            self.uniform_evidence_observations or observations
        )
        try:
            reconstructor.calibrate_colors()
            reconstructor.discretize_observations()
            reconstructor.discretize_observations(uniform_observations)
            reconstructor.fuse_faces()
            solved_evidence = reconstructor.apply_solved_cube_evidence(
                observations=uniform_observations
            )
        except (RuntimeError, ValueError):
            return None, self._progress(
                0,
                0,
                "颜色样本仍在积累",
                progress_stage="采集观测",
                validation_stage=0,
            )

        face_count = len(reconstructor.face_results)
        confirmed_faces = sum(
            self._face_is_confirmed(result)
            for result in reconstructor.face_results.values()
        )
        live_preview = self._live_preview_payload(reconstructor)
        if face_count < 6:
            color_labels = {
                "white": "白色",
                "yellow": "黄色",
                "red": "红色",
                "orange": "橙色",
                "green": "绿色",
                "blue": "蓝色",
            }
            missing_names = [
                color_labels.get(
                    reconstructor.color_names[color],
                    reconstructor.color_names[color],
                )
                for color in range(6)
                if color not in reconstructor.face_results
            ]
            missing_hint = (
                f"请正对镜头稳定展示缺失中心面：{'、'.join(missing_names)}"
                if missing_names
                else "等待六个稳定完整面"
            )
            return None, self._progress(
                face_count,
                confirmed_faces,
                f"已稳定识别 {confirmed_faces}/6 个面",
                validation=missing_hint,
                progress_stage="覆盖六个面",
                validation_stage=0,
                live_preview=live_preview,
            )

        if not solved_evidence and (
            reconstructor.near_uniform_face_count(
                observations=uniform_observations
            )
            == 6
        ):
            return None, self._progress(
                face_count,
                confirmed_faces,
                "检测到六个近纯色面，正在补充稳定证据",
                validation="纯色面方向不可观测，需更多清晰帧确认每面均为同色",
                progress_stage="确认纯色面",
                validation_stage=2,
                live_preview=live_preview,
            )

        if solved_evidence:
            diagnostic = reconstructor.solved_physical_diagnostic()
            solution_moves = []
            result = reconstructor.build_result(
                video_path=video_path,
                physical_diagnostic=diagnostic,
            )
            result["camera_mirrored"] = self.camera_mirrored
            result["solution_moves"] = solution_moves
            result["solved_evidence"] = True
            return result, self._progress(
                6,
                6,
                "魔方重建完成",
                validation="六个纯色面与标准配色均已确认",
                complete=True,
                progress_stage="重建完成",
                validation_stage=4,
            )

        try:
            reconstructor.balance_color_counts()
        except RuntimeError:
            return None, self._progress(
                face_count,
                confirmed_faces,
                "六面已出现，正在消除颜色歧义",
                validation="全局颜色配额暂时无法稳定分配",
                progress_stage="颜色配额",
                validation_stage=1,
                live_preview=live_preview,
            )

        state = [
            int(color)
            for result in reconstructor.face_results.values()
            for color in result["state"]
        ]
        counts = Counter(state)
        if len(counts) != 6 or any(counts[color] != 9 for color in range(6)):
            return None, self._progress(
                face_count,
                confirmed_faces,
                "六面已出现，正在消除颜色歧义",
                validation="全局颜色计数尚未达到每色 9 格",
                progress_stage="颜色配额",
                validation_stage=1,
                live_preview=live_preview,
            )

        diagnostic = reconstructor.analyze_physical_consistency()
        orientation = diagnostic.get("best_standard_orientation")
        if not diagnostic["physically_valid"] or orientation is None:
            return None, self._progress(
                face_count,
                confirmed_faces,
                (
                    "六面已出现，正在校验块关系 "
                    f"({diagnostic['minimum_piece_errors']} 个冲突)"
                ),
                validation=(
                    "物理校验未通过，请重新展示识别较差的面"
                ),
                progress_stage="物理校验",
                validation_stage=2,
                live_preview=live_preview,
            )

        try:
            solution_moves = solve_cube(orientation["cube_string"])
        except (RuntimeError, ValueError):
            return None, self._progress(
                face_count,
                confirmed_faces,
                "六面已出现，正在复核完整可解性",
                validation="视觉状态未通过求解器校验",
                progress_stage="求解器校验",
                validation_stage=3,
                live_preview=live_preview,
            )

        result = reconstructor.build_result(
            video_path=video_path,
            physical_diagnostic=diagnostic,
        )
        result["camera_mirrored"] = self.camera_mirrored
        result["solution_moves"] = solution_moves
        result["solved_evidence"] = bool(solved_evidence)
        return result, self._progress(
            6,
            6,
            "魔方重建完成",
            validation="颜色计数与物理块关系均已通过",
            complete=True,
            progress_stage="重建完成",
            validation_stage=4,
        )

    def _progress(
        self,
        faces,
        confirmed_faces,
        message,
        validation="正在积累可靠观测",
        complete=False,
        progress_stage="采集观测",
        validation_stage=0,
        live_preview=None,
        guidance_hint=None,
    ):
        if guidance_hint is None:
            guidance_hint = self._guidance_hint(
                live_preview,
                validation_stage=validation_stage,
            )
        self.last_progress = {
            "observations": len(self.observations),
            "faces": int(faces),
            "confirmed_faces": int(confirmed_faces),
            "message": message,
            "validation": validation,
            "complete": bool(complete),
            "progress_stage": progress_stage,
            "validation_stage": int(validation_stage),
            "guidance_hint": guidance_hint,
        }
        if live_preview is not None:
            self.last_progress["live_preview"] = live_preview
        return self.progress_snapshot()

    @staticmethod
    def _guidance_hint(live_preview, validation_stage=0):
        face_labels = {
            "U": "白",
            "R": "绿",
            "F": "红",
            "D": "黄",
            "L": "蓝",
            "B": "橙",
        }
        opposites = {
            "U": "D",
            "D": "U",
            "R": "L",
            "L": "R",
            "F": "B",
            "B": "F",
        }
        faces = (live_preview or {}).get("faces", {})
        if not faces:
            return "请将一个完整面正对镜头"
        missing = [face for face in face_labels if face not in faces]
        if missing:
            return f"请展示{face_labels[missing[0]]}面"

        def weakness(item):
            _, candidate = item
            confidence = candidate.get("confidence", [0.0])
            mean_confidence = (
                float(np.mean(np.abs(confidence)))
                if confidence
                else 0.0
            )
            minimum_support = min(
                candidate.get("cell_observations", [0])
            )
            confirmed = bool(candidate.get("confirmed", False))
            return (
                1 if confirmed else 0,
                mean_confidence,
                minimum_support,
            )

        ranked = sorted(faces.items(), key=weakness)
        weakest_face = ranked[0][0]
        if validation_stage < 2 or not faces[weakest_face].get(
            "confirmed", False
        ):
            return f"请稳定展示{face_labels[weakest_face]}面"

        for other_face, _ in ranked[1:]:
            if other_face != opposites[weakest_face]:
                return (
                    f"请展示{face_labels[weakest_face]}"
                    f"{face_labels[other_face]}交界面"
                )
        return f"请稳定展示{face_labels[weakest_face]}面"

    def _live_preview_payload(self, reconstructor):
        color_to_face = reconstructor._preferred_color_mapping()
        faces = {}
        for color, result in reconstructor.face_results.items():
            face = color_to_face.get(color)
            if face is None:
                continue
            faces[face] = {
                "center_name": reconstructor.color_names[color],
                "state_names": [
                    reconstructor.color_names[int(value)]
                    for value in result["state"]
                ],
                "confidence": list(map(float, result["confidence"])),
                "cell_observations": list(
                    map(int, result["cell_observations"])
                ),
                "accepted_observations": int(
                    result["accepted_observations"]
                ),
                "mean_alignment_error": float(
                    result["mean_alignment_error"]
                ),
                "confirmed": bool(self._face_is_confirmed(result)),
                "votes": result["votes"],
            }
        prototypes = {
            reconstructor.color_names[index]: (
                reconstructor.color_prototypes[index].tolist()
            )
            for index in range(6)
        }
        return {
            "faces": faces,
            "color_prototypes_lab": prototypes,
        }
