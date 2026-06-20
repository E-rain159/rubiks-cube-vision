import math
import time

import cv2
import numpy as np

from .performance import get_performance_profile


# Keep behavior portable and deterministic across ordinary CPU-only machines.
cv2.ocl.setUseOpenCL(False)


def _color_distance(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    delta[0] *= 0.35
    return float(np.linalg.norm(delta))


def _sample_center_saturation(frame, center, radius=5, hsv_frame=None):
    x, y = np.rint(center).astype(int)
    y0, y1 = max(0, y - radius), min(frame.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(frame.shape[1], x + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    hsv = (
        hsv_frame[y0:y1, x0:x1]
        if hsv_frame is not None
        else cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    )
    return float(np.median(hsv[:, :, 1]))


def get_facelet_features(
    rect, area, frame=None, source="edge", hsv_frame=None
):
    (cx, cy), (w, h), _ = rect
    box_points = cv2.boxPoints(rect)
    v1 = box_points[1] - box_points[0]
    v2 = box_points[2] - box_points[1]
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 99.0
    box_area = w * h
    extent = area / box_area if box_area > 0 else 0.0
    saturation = (
        _sample_center_saturation(
            frame, np.array([cx, cy]), hsv_frame=hsv_frame
        )
        if frame is not None
        else 0.0
    )
    color_score = float(np.clip((saturation - 30.0) / 100.0, 0.0, 1.0))
    aspect_score = float(np.clip(1.0 / aspect_ratio, 0.0, 1.0))
    extent_score = float(np.clip(extent, 0.0, 1.0))
    frame_area = (
        float(frame.shape[0] * frame.shape[1])
        if frame is not None
        else 1920.0 * 1080.0
    )
    area_score = (
        1.0
        if 120 < area < max(5500.0, 0.014 * frame_area)
        else 0.55
    )
    source_bonus = 0.12 if source == "color" else 0.0
    quality = float(
        np.clip(
            0.35 * aspect_score
            + 0.30 * extent_score
            + 0.20 * area_score
            + 0.15 * color_score
            + source_bonus,
            0.0,
            1.0,
        )
    )
    return {
        "center": np.array([cx, cy], dtype=float),
        "area": float(area),
        "rect": rect,
        "v1": v1 / n1 if n1 > 0 else np.array([1.0, 0.0]),
        "v2": v2 / n2 if n2 > 0 else np.array([0.0, 1.0]),
        "quality": quality,
        "color_score": color_score,
        "source": source,
        "extent": float(extent),
        "aspect_ratio": float(aspect_ratio),
    }


def _deduplicate_candidates(candidates):
    if not candidates:
        return []
    maximum_threshold = max(
        4.0,
        0.28 * math.sqrt(max(item["area"] for item in candidates)),
    )
    bucket_size = max(8.0, maximum_threshold)
    buckets = {}
    kept = []
    for candidate in sorted(candidates, key=lambda item: item["quality"], reverse=True):
        duplicate = False
        center = candidate["center"]
        cell = (
            int(math.floor(center[0] / bucket_size)),
            int(math.floor(center[1] / bucket_size)),
        )
        for offset_y in (-1, 0, 1):
            if duplicate:
                break
            for offset_x in (-1, 0, 1):
                for existing in buckets.get(
                    (cell[0] + offset_x, cell[1] + offset_y), ()
                ):
                    scale = 0.28 * min(
                        math.sqrt(candidate["area"]),
                        math.sqrt(existing["area"]),
                    )
                    threshold = max(4.0, scale)
                    delta = center - existing["center"]
                    if float(np.dot(delta, delta)) < threshold * threshold:
                        duplicate = True
                        break
                if duplicate:
                    break
        if not duplicate:
            kept.append(candidate)
            buckets.setdefault(cell, []).append(candidate)
    return kept


def extract_facelets(contours, frame, hsv=None):
    frame_area = float(frame.shape[0] * frame.shape[1])
    maximum_facelet_area = max(9000.0, 0.015 * frame_area)
    edge_candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 45 < area < maximum_facelet_area:
            continue
        rect = cv2.minAreaRect(contour)
        (_, _), (w, h), _ = rect
        if min(w, h) <= 5:
            continue
        aspect_ratio = max(w, h) / min(w, h)
        extent = area / max(w * h, 1.0)
        if aspect_ratio <= 3.0 and extent >= 0.48:
            edge_candidates.append(
                get_facelet_features(
                    rect,
                    area,
                    frame=frame,
                    source="edge",
                    hsv_frame=hsv,
                )
            )

    if hsv is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    # A low saturation threshold merges skin with nearby stickers in bright
    # scenes, turning an entire hand and cube into one contour. White stickers
    # are recovered by the edge channel, so the color channel can stay strict.
    color_mask = ((saturation > 90) & (value > 34)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
    color_contours, _ = cv2.findContours(
        color_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    color_candidates = []
    for contour in color_contours:
        area = cv2.contourArea(contour)
        if not 55 < area < maximum_facelet_area:
            continue
        rect = cv2.minAreaRect(contour)
        (_, _), (w, h), _ = rect
        if min(w, h) <= 6:
            continue
        aspect_ratio = max(w, h) / min(w, h)
        extent = area / max(w * h, 1.0)
        if aspect_ratio <= 2.8 and extent >= 0.48:
            color_candidates.append(
                get_facelet_features(
                    rect,
                    area,
                    frame=frame,
                    source="color",
                    hsv_frame=hsv,
                )
            )

    candidates = _deduplicate_candidates(edge_candidates + color_candidates)
    strong = [
        item
        for item in candidates
        if item["quality"] >= 0.69
        and item["aspect_ratio"] <= 2.1
        and 70 < item["area"] < maximum_facelet_area
    ]
    strong_ids = {id(item) for item in strong}
    weak = [item for item in candidates if id(item) not in strong_ids]
    return strong, weak, color_mask


def _grid_points(grid):
    if grid.get("H") is not None:
        uv = np.array(
            [[i, j] for j in (-1, 0, 1) for i in (-1, 0, 1)],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(uv, grid["H"]).reshape(-1, 2)
    return np.array(
        [
            grid["O"] + i * grid["S1"] + j * grid["S2"]
            for j in (-1, 0, 1)
            for i in (-1, 0, 1)
        ],
        dtype=float,
    )


def _project_uv(grid, u, v):
    if grid.get("H") is not None:
        point = np.array([[[u, v]]], dtype=np.float32)
        return cv2.perspectiveTransform(point, grid["H"])[0, 0].astype(float)
    return (
        np.asarray(grid["O"], dtype=float)
        + u * np.asarray(grid["S1"], dtype=float)
        + v * np.asarray(grid["S2"], dtype=float)
    )


def _projective_polygon(grid, u0, u1, v0, v1):
    return np.array(
        [
            _project_uv(grid, u0, v0),
            _project_uv(grid, u1, v0),
            _project_uv(grid, u1, v1),
            _project_uv(grid, u0, v1),
        ],
        dtype=np.float32,
    )


def _candidate_plane_alignment(grid, candidate, u, v):
    center = _project_uv(grid, u, v)
    local_u = _project_uv(grid, u + 0.22, v) - center
    local_v = _project_uv(grid, u, v + 0.22) - center
    norm_u = np.linalg.norm(local_u)
    norm_v = np.linalg.norm(local_v)
    if min(norm_u, norm_v) < 1e-6:
        return 0.0
    local_u /= norm_u
    local_v /= norm_v
    axis1 = np.asarray(candidate["v1"], dtype=float)
    axis2 = np.asarray(candidate["v2"], dtype=float)
    direct = 0.5 * (
        abs(float(np.dot(axis1, local_u)))
        + abs(float(np.dot(axis2, local_v)))
    )
    swapped = 0.5 * (
        abs(float(np.dot(axis2, local_u)))
        + abs(float(np.dot(axis1, local_v)))
    )
    return float(max(direct, swapped))


def _refine_projective_grid(grid, candidates, matched):
    if len(matched) < 5:
        return grid
    source = []
    target = []
    for slot, candidate_index in matched.items():
        row, column = divmod(slot, 3)
        source.append([column - 1.0, row - 1.0])
        target.append(candidates[candidate_index]["center"])
    source = np.asarray(source, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    H, inliers = cv2.findHomography(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=3.5
    )
    if H is None or inliers is None or np.count_nonzero(inliers) < 5:
        return grid
    projected = cv2.perspectiveTransform(source.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - target, axis=1)
    if float(np.median(errors)) > 3.5:
        return grid

    refined = dict(grid)
    refined["H"] = H / H[2, 2]
    refined["O"] = _project_uv(refined, 0.0, 0.0)
    refined["S1"] = _project_uv(refined, 1.0, 0.0) - refined["O"]
    refined["S2"] = _project_uv(refined, 0.0, 1.0) - refined["O"]
    points = _grid_points(refined)
    nearest_steps = [
        np.linalg.norm(points[row * 3 + column + 1] - points[row * 3 + column])
        for row in range(3)
        for column in range(2)
    ] + [
        np.linalg.norm(points[(row + 1) * 3 + column] - points[row * 3 + column])
        for row in range(2)
        for column in range(3)
    ]
    if min(nearest_steps) < 6 or max(nearest_steps) / min(nearest_steps) > 4.0:
        return grid
    return refined


def _grid_similarity(grid, prior_grid):
    if prior_grid is None:
        return 0.0
    center_distance = np.linalg.norm(grid["O"] - prior_grid["O"])
    scale = max(
        12.0,
        0.5
        * (
            np.linalg.norm(prior_grid["S1"])
            + np.linalg.norm(prior_grid["S2"])
        ),
    )
    center_score = math.exp(-0.5 * (center_distance / (1.5 * scale)) ** 2)
    area = abs(np.cross(grid["S1"], grid["S2"]))
    prior_area = abs(np.cross(prior_grid["S1"], prior_grid["S2"]))
    scale_score = math.exp(
        -abs(math.log(max(area, 1.0) / max(prior_area, 1.0)))
    )
    return 0.65 * center_score + 0.35 * scale_score


def _candidate_array_cache(candidates):
    return {
        "centers": np.asarray(
            [item["center"] for item in candidates], dtype=float
        ),
        "areas": np.asarray(
            [item["area"] for item in candidates], dtype=float
        ),
        "quality": np.asarray(
            [item["quality"] for item in candidates], dtype=float
        ),
        "color_score": np.asarray(
            [item["color_score"] for item in candidates], dtype=float
        ),
        "is_color": np.asarray(
            [item["source"] == "color" for item in candidates], dtype=bool
        ),
    }


def _score_grid(
    O,
    S1,
    S2,
    candidates,
    prior_grid=None,
    candidate_cache=None,
):
    if not candidates:
        return None
    step1 = math.sqrt(float(np.dot(S1, S1)))
    step2 = math.sqrt(float(np.dot(S2, S2)))
    cell_area = abs(float(np.cross(S1, S2)))
    if min(step1, step2) < 9 or cell_area < 80:
        return None

    expected = np.asarray(
        [O + i * S1 + j * S2 for j in (-1, 0, 1) for i in (-1, 0, 1)]
    )
    cache = candidate_cache or _candidate_array_cache(candidates)
    centers = cache["centers"]
    delta = expected[:, None, :] - centers[None, :, :]
    squared_distances = np.einsum("...i,...i->...", delta, delta)
    tolerance = min(25.0, max(6.0, 0.43 * min(step1, step2)))
    tolerance_squared = tolerance * tolerance
    nearest_squared = np.min(squared_distances, axis=1)
    plausible_slots = nearest_squared <= tolerance_squared
    if int(np.count_nonzero(plausible_slots)) < 5:
        return None
    plausible_rows = {
        int(slot) // 3 for slot in np.flatnonzero(plausible_slots)
    }
    plausible_columns = {
        int(slot) % 3 for slot in np.flatnonzero(plausible_slots)
    }
    if len(plausible_rows) < 2 or len(plausible_columns) < 2:
        return None

    matched = {}
    used = set()
    for slot in np.argsort(nearest_squared):
        order = np.argsort(squared_distances[slot])
        for candidate_index in order:
            if (
                candidate_index in used
                or squared_distances[slot, candidate_index]
                > tolerance_squared
            ):
                continue
            area_ratio = cache["areas"][candidate_index] / cell_area
            if not 0.12 < area_ratio < 1.65:
                continue
            matched[int(slot)] = int(candidate_index)
            used.add(int(candidate_index))
            break

    count = len(matched)
    if count < 5:
        return None
    rows = {slot // 3 for slot in matched}
    columns = {slot % 3 for slot in matched}
    if len(rows) < 2 or len(columns) < 2:
        return None

    matched_indices = np.fromiter(
        matched.values(), dtype=np.int32, count=len(matched)
    )
    color_matches = int(np.count_nonzero(cache["is_color"][matched_indices]))
    saturated_matches = int(
        np.count_nonzero(cache["color_score"][matched_indices] > 0.15)
    )
    if count < 7 and saturated_matches < 3:
        return None

    match_quality = 0.0
    area_ratios = []
    for slot, candidate_index in matched.items():
        normalized_distance = (
            math.sqrt(float(squared_distances[slot, candidate_index]))
            / tolerance
        )
        match_quality += (
            1.0
            + 0.45 * cache["quality"][candidate_index]
            + 0.25 * cache["color_score"][candidate_index]
            - 0.25 * normalized_distance
        )
        area_ratios.append(cache["areas"][candidate_index] / cell_area)

    area_consistency = math.exp(
        -2.0 * float(np.std(np.log(np.maximum(area_ratios, 1e-3))))
    )
    coverage_bonus = 0.45 * len(rows) + 0.45 * len(columns)
    grid = {"O": O, "S1": S1, "S2": S2}
    prior_bonus = 2.0 * _grid_similarity(grid, prior_grid)
    score = match_quality + coverage_bonus + area_consistency + prior_bonus
    return {
        "score": float(score),
        "matched": matched,
        "color_matches": int(color_matches),
        "saturated_matches": int(saturated_matches),
    }


def find_grid_basis(seeds, all_candidates, min_score=7.0, prior_grid=None):
    if len(all_candidates) < 4:
        return None

    all_cache = _candidate_array_cache(all_candidates)
    centers = all_cache["centers"]
    areas = all_cache["areas"]
    sizes = np.sqrt(areas)
    center_deltas = centers[None, :, :] - centers[:, None, :]
    distance_squared = np.einsum(
        "...i,...i->...", center_deltas, center_deltas
    )
    distances = np.sqrt(distance_squared)
    average_sizes = 0.5 * (sizes[:, None] + sizes[None, :])
    area_ratios = np.minimum(areas[:, None], areas[None, :]) / np.maximum(
        areas[:, None], areas[None, :]
    )
    compatible = (
        (distances > 0.62 * average_sizes)
        & (distances < 2.55 * average_sizes)
        & (distances < 190.0)
        & (area_ratios > 0.22)
    )
    np.fill_diagonal(compatible, False)

    def lattice_support(candidate_index):
        compatible_indices = np.flatnonzero(compatible[candidate_index])
        if compatible_indices.size:
            compatible_indices = compatible_indices[
                np.argsort(distances[candidate_index, compatible_indices])[:12]
            ]
        compatible_vectors = center_deltas[
            candidate_index, compatible_indices
        ]
        orthogonal_pairs = 0
        for first_index, first in enumerate(compatible_vectors):
            norm_first = np.linalg.norm(first)
            for second in compatible_vectors[first_index + 1 :]:
                norm_second = np.linalg.norm(second)
                sine = abs(float(np.cross(first, second))) / max(
                    norm_first * norm_second, 1e-6
                )
                ratio = max(norm_first, norm_second) / max(
                    min(norm_first, norm_second), 1e-6
                )
                if sine >= 0.43 and ratio <= 2.2:
                    orthogonal_pairs += 1
        return min(len(compatible_vectors), 8) + min(
            orthogonal_pairs, 8
        )

    support = {
        id(item): lattice_support(index)
        for index, item in enumerate(all_candidates)
    }
    ranked = sorted(
        all_candidates,
        key=lambda item: (
            item["quality"]
            + 0.18 * item["color_score"]
            + 0.09 * support[id(item)]
        ),
        reverse=True,
    )[:70]
    seed_ids = {id(item) for item in seeds}
    ranked_seeds = [item for item in ranked if id(item) in seed_ids]
    if len(ranked_seeds) < 6:
        ranked_seeds = ranked[:28]
    else:
        ranked_seeds = ranked_seeds[:28]
    ranked_cache = _candidate_array_cache(ranked)
    ranked_index = {id(item): index for index, item in enumerate(ranked)}
    ranked_centers = ranked_cache["centers"]
    ranked_areas = ranked_cache["areas"]
    ranked_sizes = np.sqrt(ranked_areas)
    ranked_delta = (
        ranked_centers[None, :, :] - ranked_centers[:, None, :]
    )
    ranked_distance_squared = np.einsum(
        "...i,...i->...", ranked_delta, ranked_delta
    )
    ranked_distances = np.sqrt(ranked_distance_squared)
    ranked_average_sizes = 0.5 * (
        ranked_sizes[:, None] + ranked_sizes[None, :]
    )
    ranked_area_ratios = np.minimum(
        ranked_areas[:, None], ranked_areas[None, :]
    ) / np.maximum(ranked_areas[:, None], ranked_areas[None, :])

    best_grid = None
    best_score = -float("inf")
    for A in ranked_seeds:
        a_index = ranked_index[id(A)]
        valid_neighbors = np.flatnonzero(
            (ranked_distances[a_index] > 0.70 * ranked_average_sizes[a_index])
            & (ranked_distances[a_index] < 2.35 * ranked_average_sizes[a_index])
            & (ranked_distances[a_index] < 190.0)
            & (ranked_area_ratios[a_index] > 0.24)
        )
        valid_neighbors = valid_neighbors[
            np.argsort(ranked_distances[a_index, valid_neighbors])[:9]
        ]
        neighbors = [ranked[index] for index in valid_neighbors]

        for first_index, B in enumerate(neighbors):
            for C in neighbors[first_index + 1 :]:
                S1 = B["center"] - A["center"]
                S2 = C["center"] - A["center"]
                norm1 = np.linalg.norm(S1)
                norm2 = np.linalg.norm(S2)
                if min(norm1, norm2) <= 0:
                    continue
                sine = abs(float(np.cross(S1, S2))) / (norm1 * norm2)
                if sine < 0.43 or max(norm1, norm2) / min(norm1, norm2) > 2.2:
                    continue
                cell_area = abs(float(np.cross(S1, S2)))
                median_area = np.median([A["area"], B["area"], C["area"]])
                if not 0.45 < cell_area / max(median_area, 1.0) < 4.5:
                    continue

                for seed_i in (-1, 0, 1):
                    for seed_j in (-1, 0, 1):
                        O = A["center"] - seed_i * S1 - seed_j * S2
                        scored = _score_grid(
                            O,
                            S1,
                            S2,
                            ranked,
                            prior_grid=prior_grid,
                            candidate_cache=ranked_cache,
                        )
                        if scored is None or scored["score"] <= best_score:
                            continue
                        best_score = scored["score"]
                        best_grid = {
                            "O": O,
                            "S1": S1,
                            "S2": S2,
                            "used_indices": set(scored["matched"].values()),
                            "matched_slots": scored["matched"],
                            "score": scored["score"],
                            "color_matches": scored["color_matches"],
                            "saturated_matches": scored["saturated_matches"],
                            "candidates": ranked,
                        }

    if best_grid is not None and best_score >= min_score:
        return _refine_projective_grid(
            best_grid,
            best_grid["candidates"],
            best_grid["matched_slots"],
        )
    return None


def _inner_polygon(center, S1, S2, fraction=0.50):
    half1 = 0.5 * fraction * S1
    half2 = 0.5 * fraction * S2
    return np.array(
        [
            center - half1 - half2,
            center + half1 - half2,
            center + half1 + half2,
            center - half1 + half2,
        ],
        dtype=np.float32,
    )


def _sample_polygon(frame, lab_frame, polygon, hsv_frame=None):
    height, width = frame.shape[:2]
    polygon_int = np.rint(polygon).astype(np.int32)
    x, y, w, h = cv2.boundingRect(polygon_int)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return None, 0.0, {}

    local_polygon = polygon_int - np.array([x0, y0], dtype=np.int32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, local_polygon, 255)
    valid = mask > 0
    if np.count_nonzero(valid) < 12:
        return None, 0.0, {}

    lab_pixels = lab_frame[y0:y1, x0:x1][valid]
    bgr_pixels = frame[y0:y1, x0:x1][valid]
    lab = tuple(float(value) for value in np.median(lab_pixels, axis=0))
    hsv_pixels = (
        hsv_frame[y0:y1, x0:x1][valid]
        if hsv_frame is not None
        else cv2.cvtColor(
            bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV
        ).reshape(-1, 3)
    )
    saturation = float(np.median(hsv_pixels[:, 1]))
    channel_std = float(np.mean(np.std(bgr_pixels.astype(float), axis=0)))
    uniformity = math.exp(-channel_std / 30.0)
    confidence = float(np.clip(0.25 + 0.75 * uniformity, 0.0, 1.0))
    return lab, confidence, {
        "saturation": saturation,
        "channel_std": channel_std,
        "uniformity": uniformity,
    }


def _polygon_channel_values(channel, polygon):
    height, width = channel.shape[:2]
    polygon_int = np.rint(polygon).astype(np.int32)
    x, y, w, h = cv2.boundingRect(polygon_int)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return np.empty(0, dtype=channel.dtype)
    local_polygon = polygon_int - np.array([x0, y0], dtype=np.int32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, local_polygon, 255)
    return channel[y0:y1, x0:x1][mask > 0]


def _grid_appearance(
    frame, grid, gray=None, hsv=None, sample_chromatic=False
):
    if gray is None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    interior_medians = []
    interior_polygons = []
    for v in (-1, 0, 1):
        for u in (-1, 0, 1):
            polygon = _projective_polygon(
                grid, u - 0.23, u + 0.23, v - 0.23, v + 0.23
            )
            interior_polygons.append(polygon)
            values = _polygon_channel_values(
                gray,
                polygon,
            )
            if values.size:
                interior_medians.append(float(np.median(values)))

    boundary_values = []
    for u in (-0.5, 0.5):
        values = _polygon_channel_values(
            gray, _projective_polygon(grid, u - 0.07, u + 0.07, -1.4, 1.4)
        )
        if values.size:
            boundary_values.append(values)
    for v in (-0.5, 0.5):
        values = _polygon_channel_values(
            gray, _projective_polygon(grid, -1.4, 1.4, v - 0.07, v + 0.07)
        )
        if values.size:
            boundary_values.append(values)

    if len(interior_medians) < 6 or not boundary_values:
        return {"valid": False, "contrast": 0.0}
    interior = float(np.median(interior_medians))
    boundary = float(np.median(np.concatenate(boundary_values)))
    contrast = interior - boundary
    minimum_contrast = max(14.0, 0.06 * interior)
    legacy_valid = contrast >= minimum_contrast
    saturation_medians = []
    value_medians = []
    if (sample_chromatic or not legacy_valid) and hsv is not None:
        for polygon in interior_polygons:
            saturation = _polygon_channel_values(hsv[:, :, 1], polygon)
            value = _polygon_channel_values(hsv[:, :, 2], polygon)
            if saturation.size and value.size:
                saturation_medians.append(float(np.median(saturation)))
                value_medians.append(float(np.median(value)))
    vivid_cells = sum(
        saturation >= 55.0 and value >= 45.0
        for saturation, value in zip(
            saturation_medians, value_medians
        )
    )
    bright_neutral_cells = sum(
        saturation <= 55.0 and value >= 145.0
        for saturation, value in zip(
            saturation_medians, value_medians
        )
    )
    chromatic_valid = (
        len(saturation_medians) >= 7
        and (vivid_cells >= 7 or bright_neutral_cells >= 7)
    )
    return {
        "valid": legacy_valid or chromatic_valid,
        "legacy_valid": bool(legacy_valid),
        "contrast": float(contrast),
        "interior": interior,
        "boundary": boundary,
        "chromatic_valid": bool(chromatic_valid),
        "vivid_cells": int(vivid_cells),
        "bright_neutral_cells": int(bright_neutral_cells),
    }


def _rectified_grid_patch(frame, grid, size=72, gray=None):
    source = _projective_polygon(grid, -1.45, 1.45, -1.45, 1.45)
    destination = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(
        source.astype(np.float32), destination
    )
    if gray is None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    patch = cv2.warpPerspective(
        gray,
        transform,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    patch = cv2.equalizeHist(patch)
    return cv2.GaussianBlur(patch, (3, 3), 0)


def _patch_correlation(first, second):
    if first is None or second is None or first.shape != second.shape:
        return 0.0
    first_values = first.astype(np.float32).reshape(-1)
    second_values = second.astype(np.float32).reshape(-1)
    first_values -= np.mean(first_values)
    second_values -= np.mean(second_values)
    denominator = float(
        np.linalg.norm(first_values) * np.linalg.norm(second_values)
    )
    if denominator < 1e-6:
        return 0.0
    return float(
        np.clip(np.dot(first_values, second_values) / denominator, -1.0, 1.0)
    )


def extract_observation(
    frame,
    lab_frame,
    grid,
    all_candidates,
    source,
    allow_inferred=False,
    hsv_frame=None,
):
    O = np.asarray(grid["O"], dtype=float)
    S1 = np.asarray(grid["S1"], dtype=float)
    S2 = np.asarray(grid["S2"], dtype=float)
    step = min(np.linalg.norm(S1), np.linalg.norm(S2))
    tolerance = min(25.0, max(6.0, 0.43 * step))

    visible_mask = []
    lab_colors = []
    confidences = []
    facelet_polygons = []
    used_primary = set()
    plane_alignments = []
    normalized_center_errors = []
    area_ratios = []

    for j_grid in (-1, 0, 1):
        for i_grid in (-1, 0, 1):
            expected_center = _project_uv(grid, i_grid, j_grid)
            best_index = -1
            best_distance = tolerance
            for target_index, target in enumerate(all_candidates):
                if target_index in used_primary:
                    continue
                distance = np.linalg.norm(target["center"] - expected_center)
                if distance < best_distance:
                    best_distance = distance
                    best_index = target_index

            matched = best_index >= 0
            if matched:
                used_primary.add(best_index)
            display_polygon = _projective_polygon(
                grid,
                i_grid - 0.46,
                i_grid + 0.46,
                j_grid - 0.46,
                j_grid + 0.46,
            )
            if matched:
                candidate = all_candidates[best_index]
                plane_alignments.append(
                    _candidate_plane_alignment(
                        grid, candidate, i_grid, j_grid
                    )
                )
                normalized_center_errors.append(
                    float(best_distance / max(tolerance, 1e-6))
                )
                projected_area = abs(
                    float(
                        np.cross(
                            _project_uv(grid, i_grid + 0.5, j_grid)
                            - _project_uv(grid, i_grid - 0.5, j_grid),
                            _project_uv(grid, i_grid, j_grid + 0.5)
                            - _project_uv(grid, i_grid, j_grid - 0.5),
                        )
                    )
                )
                area_ratios.append(
                    float(candidate["area"] / max(projected_area, 1.0))
                )
                candidate_polygon = cv2.boxPoints(candidate["rect"]).astype(
                    np.float32
                )
                candidate_center = np.mean(candidate_polygon, axis=0)
                sample_polygon = (
                    candidate_center
                    + 0.48 * (candidate_polygon - candidate_center)
                )
            else:
                sample_polygon = _projective_polygon(
                    grid,
                    i_grid - 0.24,
                    i_grid + 0.24,
                    j_grid - 0.24,
                    j_grid + 0.24,
                )
            lab, confidence, stats = _sample_polygon(
                frame,
                lab_frame,
                sample_polygon,
                hsv_frame=hsv_frame,
            )

            inferred_visible = (
                lab is not None
                and (
                    (
                        stats.get("channel_std", 999.0) < 24.0
                        and (
                            stats.get("saturation", 0.0) > 28.0
                            or lab[0] > 135.0
                        )
                    )
                    or (
                        grid.get("neutral_face", False)
                        and stats.get("saturation", 999.0) <= 65.0
                        and lab[0] > 115.0
                    )
                )
            )
            visible = lab is not None and (
                (
                    matched
                    and (
                        stats.get("channel_std", 999.0) < 48.0
                        or inferred_visible
                    )
                )
                or (allow_inferred and inferred_visible)
            )
            if not matched:
                confidence *= 0.72

            visible_mask.append(bool(visible))
            lab_colors.append(lab if visible else None)
            confidences.append(float(confidence if visible else 0.0))
            facelet_polygons.append(np.rint(display_polygon).astype(np.int32))

    visible_count = sum(visible_mask)
    quality = float(
        np.clip(
            0.55 * (visible_count / 9.0)
            + 0.45 * min(grid.get("score", 8.0) / 15.0, 1.0),
            0.0,
            1.0,
        )
    )
    plane_consistency = (
        float(np.median(plane_alignments)) if plane_alignments else 0.0
    )
    plane_outliers = int(
        np.count_nonzero(np.asarray(plane_alignments) < 0.72)
    )
    center_residual = (
        float(np.median(normalized_center_errors))
        if normalized_center_errors
        else 1.0
    )
    area_consistency = (
        float(
            math.exp(
                -2.0
                * np.std(
                    np.log(np.maximum(np.asarray(area_ratios), 1e-3))
                )
            )
        )
        if len(area_ratios) >= 2
        else 0.0
    )
    return {
        "visible_mask": visible_mask,
        "lab_colors": lab_colors,
        "confidences": confidences,
        "polygons": facelet_polygons,
        "S1": S1,
        "S2": S2,
        "O": O,
        "H": grid.get("H"),
        "source": source,
        "used_indices": used_primary,
        "matched_facelets": len(used_primary),
        "quality": quality,
        "grid_score": float(grid.get("score", 0.0)),
        "plane_consistency": plane_consistency,
        "plane_outliers": plane_outliers,
        "center_residual": center_residual,
        "area_consistency": area_consistency,
    }


def project_to_main_uv(point, O, S1, S2):
    basis = np.column_stack([S1, S2])
    try:
        uv = np.linalg.solve(basis, point - O)
        return float(uv[0]), float(uv[1])
    except np.linalg.LinAlgError:
        return 0.0, 0.0


def angle_between(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 90.0
    cosine = abs(np.dot(a, b)) / (norm_a * norm_b + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _grid_adjacency_error(first, second):
    first_polygon = _projective_polygon(
        first, -1.5, 1.5, -1.5, 1.5
    )
    second_polygon = _projective_polygon(
        second, -1.5, 1.5, -1.5, 1.5
    )
    first_edges = [
        (first_polygon[index], first_polygon[(index + 1) % 4])
        for index in range(4)
    ]
    second_edges = [
        (second_polygon[index], second_polygon[(index + 1) % 4])
        for index in range(4)
    ]
    endpoint_error = min(
        min(
            np.linalg.norm(first_start - second_start)
            + np.linalg.norm(first_end - second_end),
            np.linalg.norm(first_start - second_end)
            + np.linalg.norm(first_end - second_start),
        )
        for first_start, first_end in first_edges
        for second_start, second_end in second_edges
    ) / 2.0
    average_step = 0.25 * (
        np.linalg.norm(first["S1"])
        + np.linalg.norm(first["S2"])
        + np.linalg.norm(second["S1"])
        + np.linalg.norm(second["S2"])
    )
    return float(endpoint_error / max(average_step, 1e-6))


def _draw_observations(frame, observations):
    result = frame.copy()
    for observation in observations:
        if observation.get("type") == "partial_edge":
            for edge in observation["edge_slots"]:
                cv2.drawContours(result, [edge["polygon"]], -1, (255, 255, 0), 2)
                cx, cy = np.rint(edge["center"]).astype(int)
                cv2.putText(
                    result,
                    str(edge["slot"]),
                    (cx - 5, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2,
                )
            continue

        is_face = observation.get("source") == "full_face" or observation.get(
            "source", ""
        ).startswith("secondary_face")
        color = (0, 255, 0) if is_face else (0, 200, 255)
        for index, (visible, polygon) in enumerate(
            zip(observation["visible_mask"], observation["polygons"])
        ):
            if not visible:
                continue
            cv2.drawContours(result, [polygon], -1, color, 2)
            center = np.mean(polygon, axis=0).astype(int)
            cv2.putText(
                result,
                str(index),
                (int(center[0]) - 5, int(center[1]) + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )
    return result


def _extract_frame_features(frame, roi=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    if roi is None:
        x0, y0, x1, y1 = 0, 0, frame.shape[1], frame.shape[0]
    else:
        x0, y0, x1, y1 = map(int, roi)
    working_frame = frame[y0:y1, x0:x1]
    working_gray = gray[y0:y1, x0:x1]
    working_hsv = hsv[y0:y1, x0:x1]
    blurred = cv2.GaussianBlur(working_gray, (5, 5), 0)
    threshold = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        3,
    )
    edges = cv2.Canny(blurred, 18, 55)
    combined = cv2.bitwise_or(edges, threshold)
    closed = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    contours, _ = cv2.findContours(
        closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    strong_candidates, weak_candidates, color_mask = extract_facelets(
        contours, working_frame, hsv=working_hsv
    )
    if x0 or y0:
        offset = np.array([x0, y0], dtype=float)
        for candidate in strong_candidates + weak_candidates:
            candidate["center"] = candidate["center"] + offset
            (cx, cy), size, angle = candidate["rect"]
            candidate["rect"] = ((cx + x0, cy + y0), size, angle)
    all_candidates = strong_candidates + weak_candidates
    return {
        "gray": gray,
        "hsv": hsv,
        "lab": lab,
        "strong_candidates": strong_candidates,
        "weak_candidates": weak_candidates,
        "all_candidates": all_candidates,
        "color_mask": color_mask,
        "roi": (x0, y0, x1, y1),
    }


def _ordered_quad(points):
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    return np.asarray(
        [
            points[np.argmin(sums)],
            points[np.argmin(differences)],
            points[np.argmax(sums)],
            points[np.argmax(differences)],
        ],
        dtype=np.float32,
    )


def _grid_from_outer_quad(points):
    source = np.asarray(
        [[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(source, _ordered_quad(points))
    if not np.all(np.isfinite(H)) or abs(float(H[2, 2])) < 1e-8:
        return None
    H = H / H[2, 2]
    grid = {"H": H}
    grid["O"] = _project_uv(grid, 0.0, 0.0)
    grid["S1"] = _project_uv(grid, 1.0, 0.0) - grid["O"]
    grid["S2"] = _project_uv(grid, 0.0, 1.0) - grid["O"]
    return grid


def _find_neutral_face_grids(frame, hsv):
    height, width = frame.shape[:2]
    frame_area = float(height * width)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = (
        (saturation <= 55)
        & (value >= 100)
    ).astype(np.uint8) * 255
    kernel_size = max(7, int(round(min(width, height) / 32.0)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grids = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not max(700.0, 0.007 * frame_area) <= area <= 0.12 * frame_area:
            continue
        rect = cv2.minAreaRect(contour)
        (_, _), (rect_width, rect_height), _ = rect
        if min(rect_width, rect_height) < 30.0:
            continue
        aspect = max(rect_width, rect_height) / min(rect_width, rect_height)
        extent = area / max(rect_width * rect_height, 1.0)
        if aspect > 1.80 or extent < 0.64:
            continue
        grid = _grid_from_outer_quad(cv2.boxPoints(rect))
        if grid is None:
            continue
        appearance = _grid_appearance(
            frame,
            grid,
            gray=gray,
            hsv=hsv,
            sample_chromatic=True,
        )
        if (
            appearance.get("bright_neutral_cells", 0) < 8
            or appearance.get("interior", 0.0) < 120.0
        ):
            continue
        grid.update(
            {
                "score": 13.0,
                "neutral_face": True,
                "neutral_extent": float(extent),
                "bright_neutral_cells": int(
                    appearance["bright_neutral_cells"]
                ),
            }
        )
        grids.append(grid)
    return sorted(
        grids,
        key=lambda item: (
            item["bright_neutral_cells"],
            item["neutral_extent"],
            abs(
                float(
                    item["S1"][0] * item["S2"][1]
                    - item["S1"][1] * item["S2"][0]
                )
            ),
        ),
        reverse=True,
    )


def process_frame(
    frame,
    prior_grid=None,
    fallback_grid=None,
    frame_features=None,
    fallback_mode="tracked",
    secondary_priors=None,
    draw_overlay=True,
    allow_chromatic=False,
):
    features = frame_features or _extract_frame_features(frame)
    strong_candidates = features["strong_candidates"]
    weak_candidates = features["weak_candidates"]
    all_candidates = features["all_candidates"]
    debug = {
        "candidate_count": {
            "strong": len(strong_candidates),
            "weak": len(weak_candidates),
            "color": sum(item["source"] == "color" for item in all_candidates),
            "neutral_faces": 0,
        },
        "full_face": {
            "found": False,
            "quality": 0.0,
            "visible": 0,
            "grid_score": 0.0,
            "mode": "none",
        },
        "secondary_faces": [],
        "partial_edges": [],
        "rejected_partials": [],
        "tracker": {},
    }

    primary_grid = None
    mode = "detected"
    if prior_grid is not None:
        prior_score = _score_grid(
            prior_grid["O"],
            prior_grid["S1"],
            prior_grid["S2"],
            all_candidates,
            prior_grid=prior_grid,
        )
        if (
            prior_score is not None
            and prior_score["score"] >= 12.0
            and len(prior_score["matched"]) >= 8
        ):
            primary_grid = {
                "O": np.asarray(prior_grid["O"], dtype=float),
                "S1": np.asarray(prior_grid["S1"], dtype=float),
                "S2": np.asarray(prior_grid["S2"], dtype=float),
                "used_indices": set(prior_score["matched"].values()),
                "matched_slots": prior_score["matched"],
                "score": prior_score["score"],
                "color_matches": prior_score["color_matches"],
                "saturated_matches": prior_score["saturated_matches"],
            }
            for key in (
                "particle_confidence",
                "particle_support",
                "particle_optical_rmse",
                "particle_optical_points",
                "particle_template_correlation",
            ):
                if key in prior_grid:
                    primary_grid[key] = prior_grid[key]
            primary_grid = _refine_projective_grid(
                primary_grid, all_candidates, prior_score["matched"]
            )
            mode = "predicted"
    if primary_grid is None:
        primary_grid = find_grid_basis(
            strong_candidates,
            all_candidates,
            min_score=10.0,
            prior_grid=prior_grid,
        )
    if primary_grid is None and allow_chromatic:
        neutral_grids = _find_neutral_face_grids(
            frame, features["hsv"]
        )
        debug["candidate_count"]["neutral_faces"] = len(neutral_grids)
        if neutral_grids:
            primary_grid = dict(neutral_grids[0])
            mode = "neutral"
    if primary_grid is None and fallback_grid is not None:
        primary_grid = dict(fallback_grid)
        primary_grid.setdefault("score", 7.0)
        mode = fallback_mode

    observations = []
    if primary_grid is None:
        return frame.copy(), observations, debug

    gray = features["gray"]
    hsv_frame = features["hsv"]
    lab_frame = features["lab"]
    appearance = _grid_appearance(
        frame, primary_grid, gray=gray, hsv=hsv_frame
    )
    appearance_allowed = appearance.get("legacy_valid", False) or (
        allow_chromatic and appearance.get("chromatic_valid", False)
    ) or (
        primary_grid.get("neutral_face", False)
        and appearance.get("bright_neutral_cells", 0) >= 8
    )
    debug["full_face"]["appearance_contrast"] = appearance.get("contrast", 0.0)
    trusted_particle = (
        primary_grid.get("particle_confidence", 0.0) >= 0.72
        and (
            primary_grid.get("particle_support", 0) >= 7
            or (
                primary_grid.get("particle_support", 0) >= 4
                and primary_grid.get("particle_template_correlation", 0.0)
                >= 0.48
            )
        )
        and primary_grid.get("particle_optical_points", 0) >= 8
        and primary_grid.get("particle_optical_rmse", 99.0) <= 4.5
        and appearance.get("contrast", -99.0) >= -4.0
    )
    if not appearance_allowed and not trusted_particle:
        debug["full_face"].update(
            {
                "rejection_reason": "low_grid_contrast",
                "appearance_interior": appearance.get("interior", 0.0),
                "appearance_boundary": appearance.get("boundary", 0.0),
                "chromatic_valid": appearance.get(
                    "chromatic_valid", False
                ),
                "vivid_cells": appearance.get("vivid_cells", 0),
                "bright_neutral_cells": appearance.get(
                    "bright_neutral_cells", 0
                ),
                "candidate_grid_points": _grid_points(
                    primary_grid
                ).tolist(),
            }
        )
        return frame.copy(), observations, debug

    primary_observation = extract_observation(
        frame,
        lab_frame,
        primary_grid,
        all_candidates,
        "full_face",
        allow_inferred=primary_grid.get("neutral_face", False),
        hsv_frame=hsv_frame,
    )
    primary_observation["appearance_contrast"] = float(
        appearance.get("contrast", 0.0)
    )
    primary_observation["chromatic_valid"] = bool(
        appearance.get("chromatic_valid", False)
    )
    primary_observation["vivid_cells"] = int(
        appearance.get("vivid_cells", 0)
    )
    primary_observation["bright_neutral_cells"] = int(
        appearance.get("bright_neutral_cells", 0)
    )
    if primary_grid.get("neutral_face", False):
        primary_observation.update(
            {
                "neutral_face": True,
                "matched_facelets": 9,
                "plane_consistency": 1.0,
                "plane_outliers": 0,
                "center_residual": 0.0,
                "area_consistency": 1.0,
                "quality": max(
                    float(primary_observation["quality"]), 0.90
                ),
            }
        )
    if sum(primary_observation["visible_mask"]) < 4:
        return frame.copy(), [], debug
    plane_valid = (
        primary_observation["plane_consistency"] >= 0.80
        and primary_observation["plane_outliers"] <= 1
    )
    # Keep obviously mixed-face/background grids out, while allowing modest
    # perspective and hand occlusion in the live overlay. LiveCubeSession
    # retains its stricter 0.30 threshold before an observation can affect the
    # reconstructed cube state.
    scale_valid = primary_observation["area_consistency"] >= 0.25
    if not plane_valid or not scale_valid:
        debug["full_face"].update(
            {
                "rejection_reason": (
                    "non_planar_grid"
                    if not plane_valid
                    else "inconsistent_facelet_scale"
                ),
                "plane_consistency": primary_observation[
                    "plane_consistency"
                ],
                "plane_outliers": primary_observation["plane_outliers"],
                "center_residual": primary_observation["center_residual"],
                "area_consistency": primary_observation[
                    "area_consistency"
                ],
            }
        )
        return frame.copy(), [], debug

    observations.append(primary_observation)
    debug["full_face"] = {
        "found": True,
        "quality": primary_observation["quality"],
        "visible": sum(primary_observation["visible_mask"]),
        "grid_score": primary_observation["grid_score"],
        "appearance_contrast": appearance["contrast"],
        "chromatic_valid": appearance.get("chromatic_valid", False),
        "vivid_cells": appearance.get("vivid_cells", 0),
        "bright_neutral_cells": appearance.get(
            "bright_neutral_cells", 0
        ),
        "mode": mode,
        "plane_consistency": primary_observation["plane_consistency"],
        "plane_outliers": primary_observation["plane_outliers"],
        "center_residual": primary_observation["center_residual"],
        "area_consistency": primary_observation["area_consistency"],
        "matched_facelets": primary_observation["matched_facelets"],
    }

    used_global = set(primary_observation["used_indices"])
    O = primary_grid["O"]
    S1 = primary_grid["S1"]
    S2 = primary_grid["S2"]
    primary_areas = [
        all_candidates[index]["area"]
        for index in used_global
        if 0 <= index < len(all_candidates)
    ]
    median_area = np.median(primary_areas) if primary_areas else abs(np.cross(S1, S2)) * 0.6

    primary_step = 0.5 * (
        float(np.linalg.norm(S1)) + float(np.linalg.norm(S2))
    )
    secondary_search_excluded = set()
    for secondary_number in range(1, 3):
        remaining_global_indices = [
            index
            for index in range(len(all_candidates))
            if (
                index not in used_global
                and index not in secondary_search_excluded
            )
        ]
        remaining_candidates = [
            all_candidates[index] for index in remaining_global_indices
        ]
        remaining_strong = [
            candidate
            for candidate in remaining_candidates
            if candidate["quality"] >= 0.69
            and candidate.get("aspect_ratio", 1.0) <= 2.1
        ]
        secondary_grid = None
        used_secondary_prior = False
        secondary_prior = (
            secondary_priors[secondary_number - 1]
            if secondary_priors
            and secondary_number - 1 < len(secondary_priors)
            else None
        )
        if secondary_prior is not None:
            prior_score = _score_grid(
                secondary_prior["O"],
                secondary_prior["S1"],
                secondary_prior["S2"],
                remaining_candidates,
                prior_grid=secondary_prior,
            )
            if (
                prior_score is not None
                and prior_score["score"] >= 8.0
                and len(prior_score["matched"]) >= 5
            ):
                secondary_grid = {
                    "O": np.asarray(secondary_prior["O"], dtype=float),
                    "S1": np.asarray(secondary_prior["S1"], dtype=float),
                    "S2": np.asarray(secondary_prior["S2"], dtype=float),
                    "H": secondary_prior.get("H"),
                    "score": prior_score["score"],
                }
                secondary_grid = _refine_projective_grid(
                    secondary_grid,
                    remaining_candidates,
                    prior_score["matched"],
                )
                used_secondary_prior = True
        if secondary_grid is None:
            secondary_grid = find_grid_basis(
                remaining_strong,
                remaining_candidates,
                min_score=8.5,
                prior_grid=secondary_prior,
            )
        if secondary_grid is None:
            break

        secondary_appearance = _grid_appearance(
            frame, secondary_grid, gray=gray, hsv=hsv_frame
        )
        secondary_appearance_allowed = secondary_appearance.get(
            "legacy_valid", False
        ) or (
            allow_chromatic
            and secondary_appearance.get("chromatic_valid", False)
        )
        secondary_observation = extract_observation(
            frame,
            lab_frame,
            secondary_grid,
            remaining_candidates,
            f"secondary_face_{secondary_number}",
            allow_inferred=used_secondary_prior,
            hsv_frame=hsv_frame,
        )
        visible = int(sum(secondary_observation["visible_mask"]))
        center_distance = float(
            np.linalg.norm(secondary_observation["O"] - O)
        )
        secondary_step = 0.5 * (
            float(np.linalg.norm(secondary_observation["S1"]))
            + float(np.linalg.norm(secondary_observation["S2"]))
        )
        step_ratio = secondary_step / max(primary_step, 1e-6)
        adjacent_faces = [
            item
            for item in observations
            if item.get("source") == "full_face"
            or item.get("source", "").startswith("secondary_face")
        ]
        adjacency_error = min(
            _grid_adjacency_error(secondary_observation, face)
            for face in adjacent_faces
        )
        plane_valid = (
            secondary_observation["plane_consistency"] >= 0.82
            and secondary_observation["plane_outliers"] <= 1
        ) or (
            visible >= 7
            and secondary_observation["plane_consistency"] >= 0.88
            and secondary_observation["plane_outliers"] <= 2
        )
        oblique_face_valid = (
            visible >= 6
            and secondary_observation["plane_consistency"] >= 0.78
            and secondary_observation["plane_outliers"] <= 1
            and secondary_observation["area_consistency"] >= 0.36
            and secondary_observation["center_residual"] <= 0.10
            and secondary_appearance.get("contrast", 0.0) >= 20.0
            and step_ratio >= 0.55
        )
        secondary_valid = (
            secondary_observation["visible_mask"][4]
            and visible >= 6
            and secondary_observation["matched_facelets"]
            >= (5 if used_secondary_prior else 6)
            and secondary_observation["quality"] >= 0.70
            and (plane_valid or oblique_face_valid)
            and secondary_observation["area_consistency"] >= 0.32
            and secondary_observation["center_residual"] <= 0.25
            and (
                secondary_appearance.get("contrast", 0.0) >= 12.0
                or secondary_appearance_allowed
            )
            and center_distance <= 3.4 * primary_step
            and 0.12 <= step_ratio <= 2.8
            and adjacency_error <= 1.20
        )
        debug["secondary_faces"].append(
            {
                "source": secondary_observation["source"],
                "accepted": bool(secondary_valid),
                "visible": visible,
                "matched_facelets": secondary_observation[
                    "matched_facelets"
                ],
                "quality": secondary_observation["quality"],
                "grid_score": secondary_observation["grid_score"],
                "appearance_contrast": secondary_appearance.get(
                    "contrast", 0.0
                ),
                "plane_consistency": secondary_observation[
                    "plane_consistency"
                ],
                "area_consistency": secondary_observation[
                    "area_consistency"
                ],
                "center_residual": secondary_observation[
                    "center_residual"
                ],
                "step_ratio": step_ratio,
                "adjacency_error": adjacency_error,
            }
        )
        if not secondary_valid:
            secondary_search_excluded.update(
                remaining_global_indices[index]
                for index in secondary_observation["used_indices"]
                if 0 <= index < len(remaining_global_indices)
            )
            continue

        local_used_indices = secondary_observation["used_indices"]
        secondary_observation["used_indices"] = {
            remaining_global_indices[index]
            for index in local_used_indices
            if 0 <= index < len(remaining_global_indices)
        }
        secondary_observation["appearance_contrast"] = float(
            secondary_appearance.get("contrast", 0.0)
        )
        secondary_observation["chromatic_valid"] = bool(
            secondary_appearance.get("chromatic_valid", False)
        )
        secondary_observation["tracked_secondary"] = bool(
            used_secondary_prior
        )
        secondary_observation["parent_source"] = "full_face"
        used_global.update(secondary_observation["used_indices"])
        observations.append(secondary_observation)

    strips = {
        "right": (1.22, 2.25, -1.35, 1.35),
        "left": (-2.25, -1.22, -1.35, 1.35),
        "down": (-1.35, 1.35, 1.22, 2.25),
        "up": (-1.35, 1.35, -2.25, -1.22),
    }
    for region_name, (u_min, u_max, v_min, v_max) in strips.items():
        slots = {}
        for index, candidate in enumerate(all_candidates):
            if index in used_global or candidate["quality"] < 0.48:
                continue
            if not 0.25 * median_area < candidate["area"] < 1.8 * median_area:
                continue
            u, v = project_to_main_uv(candidate["center"], O, S1, S2)
            if not (u_min <= u <= u_max and v_min <= v <= v_max):
                continue
            slot_float = v + 1 if region_name in ("right", "left") else u + 1
            slot = round(slot_float)
            if slot not in (0, 1, 2) or abs(slot_float - slot) >= 0.38:
                continue
            previous = slots.get(slot)
            if previous is None or candidate["quality"] > previous["candidate"]["quality"]:
                slots[slot] = {"index": index, "candidate": candidate}

        if len(slots) < 2:
            debug["rejected_partials"].append(
                {
                    "source": f"partial_{region_name}",
                    "reason": "not_enough_edge_slots",
                }
            )
            continue

        edge_slots = []
        partial_area_ratios = []
        partial_indices = []
        for slot, item in sorted(slots.items()):
            candidate = item["candidate"]
            area_ratio = float(candidate["area"] / max(median_area, 1.0))
            polygon = cv2.boxPoints(candidate["rect"]).astype(np.int32)
            inner = _inner_polygon(
                candidate["center"],
                candidate["v1"] * math.sqrt(candidate["area"]),
                candidate["v2"] * math.sqrt(candidate["area"]),
                fraction=0.45,
            )
            lab, confidence, _ = _sample_polygon(
                frame, lab_frame, inner, hsv_frame=hsv_frame
            )
            if lab is None:
                continue
            edge_slots.append(
                {
                    "slot": slot,
                    "center": candidate["center"],
                    "lab": lab,
                    "confidence": confidence,
                    "polygon": polygon,
                    "candidate_quality": candidate["quality"],
                    "area_ratio": area_ratio,
                }
            )
            partial_area_ratios.append(area_ratio)
            partial_indices.append(item["index"])

        if len(edge_slots) >= 2:
            scale_consistency = min(partial_area_ratios) / max(
                max(partial_area_ratios), 1e-6
            )
            partial_reliability = float(
                np.clip(min(partial_area_ratios) / 0.45, 0.0, 1.0)
                * np.clip(scale_consistency / 0.70, 0.0, 1.0)
            )
            if partial_reliability < 0.45:
                debug["rejected_partials"].append(
                    {
                        "source": f"partial_{region_name}",
                        "reason": "inconsistent_neighbor_scale",
                        "reliability": partial_reliability,
                    }
                )
                continue
            observations.append(
                {
                    "type": "partial_edge",
                    "source": f"partial_{region_name}",
                    "edge_slots": edge_slots,
                    "num_visible": len(edge_slots),
                    "reliability": partial_reliability,
                }
            )
            used_global.update(partial_indices)
            debug["partial_edges"].append(
                {
                    "source": f"partial_{region_name}",
                    "accepted": True,
                    "num_slots": len(edge_slots),
                    "reliability": partial_reliability,
                }
            )

    rendered = _draw_observations(frame, observations) if draw_overlay else frame
    return rendered, observations, debug


_PARTICLE_CORNERS_UV = np.array(
    [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
    dtype=np.float32,
)
_PARTICLE_GRID_UV = np.array(
    [[u, v] for v in (-1.0, 0.0, 1.0) for u in (-1.0, 0.0, 1.0)],
    dtype=np.float32,
)
_FLOW_UV = np.array(
    [
        [u, v]
        for v in np.linspace(-1.25, 1.25, 5)
        for u in np.linspace(-1.25, 1.25, 5)
    ],
    dtype=np.float32,
)


def _grid_from_particle_corners(corners):
    corners = np.asarray(corners, dtype=np.float32)
    H = cv2.getPerspectiveTransform(_PARTICLE_CORNERS_UV, corners)
    if abs(H[2, 2]) < 1e-8:
        return None
    H /= H[2, 2]
    grid = {"H": H, "score": 7.0}
    grid["O"] = _project_uv(grid, 0.0, 0.0)
    grid["S1"] = _project_uv(grid, 1.0, 0.0) - grid["O"]
    grid["S2"] = _project_uv(grid, 0.0, 1.0) - grid["O"]
    return grid


def _particle_corners_from_grid(grid):
    return np.array(
        [_project_uv(grid, u, v) for u, v in _PARTICLE_CORNERS_UV],
        dtype=np.float32,
    )


def _transform_points(points, transform):
    points = np.asarray(points, dtype=np.float32)
    if transform is None:
        return points.copy()
    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2), transform
    ).reshape(points.shape)


def _quad_area(corners):
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * abs(
        float(
            np.dot(x, np.roll(y, -1))
            - np.dot(y, np.roll(x, -1))
        )
    )


class GridParticleFilter:
    def __init__(self, particle_count=24, seed=7):
        self.particle_count = particle_count
        self.rng = np.random.default_rng(seed)
        self.particles = None
        self.weights = None
        self.velocity = np.zeros((4, 2), dtype=np.float32)
        self.last_estimate = None
        self.last_debug = {}
        self.template = None

    @property
    def initialized(self):
        return self.particles is not None

    def reset(self):
        self.particles = None
        self.weights = None
        self.velocity.fill(0.0)
        self.last_estimate = None
        self.last_debug = {}
        self.template = None

    def _noisy_particles(self, corners, count, noise_scale=1.0):
        corners = np.asarray(corners, dtype=np.float32)
        edge_lengths = np.linalg.norm(
            corners - np.roll(corners, 1, axis=0), axis=1
        )
        scale = max(10.0, float(np.median(edge_lengths)))
        global_noise = self.rng.normal(
            0.0, 0.018 * scale * noise_scale, size=(count, 1, 2)
        )
        local_noise = self.rng.normal(
            0.0, 0.010 * scale * noise_scale, size=(count, 4, 2)
        )
        return corners[None, :, :] + global_noise + local_noise

    def initialize(self, grid):
        corners = _particle_corners_from_grid(grid)
        self.particles = self._noisy_particles(
            corners, self.particle_count, noise_scale=0.75
        ).astype(np.float32)
        self.particles[0] = corners
        self.weights = np.full(
            self.particle_count, 1.0 / self.particle_count, dtype=float
        )
        self.velocity.fill(0.0)
        self.last_estimate = corners.copy()

    def predict(self, optical_transform=None, flow_quality=0.0):
        if not self.initialized:
            return
        before = self.particles.copy()
        if optical_transform is not None:
            self.particles = _transform_points(
                self.particles, optical_transform
            ).astype(np.float32)
        else:
            self.particles += 0.72 * self.velocity[None, :, :]

        scale = np.median(
            np.linalg.norm(
                self.particles[:, 1] - self.particles[:, 0], axis=1
            )
        )
        uncertainty = 1.25 - 0.65 * float(np.clip(flow_quality, 0.0, 1.0))
        global_noise = self.rng.normal(
            0.0,
            max(0.45, 0.014 * scale * uncertainty),
            size=(self.particle_count, 1, 2),
        )
        local_noise = self.rng.normal(
            0.0,
            max(0.20, 0.006 * scale * uncertainty),
            size=self.particles.shape,
        )
        self.particles += global_noise + local_noise
        motion = np.mean(self.particles - before, axis=0)
        self.velocity = 0.72 * self.velocity + 0.28 * motion

    def _particle_geometry_valid(self, corners, frame_shape):
        height, width = frame_shape[:2]
        contour = np.rint(corners).astype(np.int32)
        if not cv2.isContourConvex(contour):
            return False
        area = _quad_area(corners)
        if area < 450 or area > 0.35 * width * height:
            return False
        lengths = np.linalg.norm(
            corners - np.roll(corners, 1, axis=0), axis=1
        )
        if lengths.min() < 16 or lengths.max() / lengths.min() > 4.2:
            return False
        margin = 0.2 * max(width, height)
        return bool(
            np.all(corners[:, 0] > -margin)
            and np.all(corners[:, 0] < width + margin)
            and np.all(corners[:, 1] > -margin)
            and np.all(corners[:, 1] < height + margin)
        )

    def update(
        self,
        frame,
        candidates,
        optical_uv=None,
        optical_points=None,
        gray=None,
    ):
        if not self.initialized:
            return None, {"confidence": 0.0}

        candidate_centers = np.array(
            [candidate["center"] for candidate in candidates], dtype=float
        )
        candidate_quality = np.array(
            [
                0.55
                + 0.30 * candidate["quality"]
                + 0.15 * candidate["color_score"]
                for candidate in candidates
            ],
            dtype=float,
        )
        candidate_areas = np.array(
            [candidate["area"] for candidate in candidates], dtype=float
        )
        log_weights = np.log(np.maximum(self.weights, 1e-12))
        records = []

        for index, corners in enumerate(self.particles):
            if not self._particle_geometry_valid(corners, frame.shape):
                log_weights[index] = -60.0
                records.append(None)
                continue
            grid = _grid_from_particle_corners(corners)
            if grid is None:
                log_weights[index] = -60.0
                records.append(None)
                continue
            projected = cv2.perspectiveTransform(
                _PARTICLE_GRID_UV.reshape(-1, 1, 2), grid["H"]
            ).reshape(-1, 2)
            horizontal = np.linalg.norm(
                projected[:, None] - projected[None, :], axis=2
            )
            nonzero = horizontal[horizontal > 2.0]
            scale = float(np.percentile(nonzero, 20)) if nonzero.size else 10.0
            tolerance = max(5.0, 0.38 * scale)
            cell_areas = []
            for row in range(3):
                for column in range(3):
                    polygon = _projective_polygon(
                        grid,
                        column - 1.46,
                        column - 0.54,
                        row - 1.46,
                        row - 0.54,
                    )
                    cell_areas.append(_quad_area(polygon))
            projected_cell_area = max(40.0, float(np.median(cell_areas)))

            if candidate_centers.size:
                distances = np.linalg.norm(
                    projected[:, None, :] - candidate_centers[None, :, :],
                    axis=2,
                )
                matches = {}
                used_candidates = set()
                for slot in np.argsort(np.min(distances, axis=1)):
                    for candidate_index in np.argsort(distances[slot]):
                        if candidate_index in used_candidates:
                            continue
                        area_ratio = (
                            candidate_areas[candidate_index]
                            / projected_cell_area
                        )
                        if (
                            distances[slot, candidate_index] <= tolerance
                            and 0.14 <= area_ratio <= 1.55
                        ):
                            matches[int(slot)] = int(candidate_index)
                            used_candidates.add(int(candidate_index))
                            break
                support = len(matches)
                matched_distances = np.array(
                    [
                        distances[slot, candidate_index]
                        for slot, candidate_index in matches.items()
                    ],
                    dtype=float,
                )
                soft_support = float(
                    sum(
                        math.exp(
                            -0.5
                            * (
                                distances[slot, candidate_index]
                                / tolerance
                            )
                            ** 2
                        )
                        * candidate_quality[candidate_index]
                        for slot, candidate_index in matches.items()
                    )
                )
                residuals = np.full(9, 1.65 * tolerance, dtype=float)
                for slot, candidate_index in matches.items():
                    residuals[slot] = distances[slot, candidate_index]
                candidate_rmse = float(
                    np.sqrt(np.mean(residuals**2))
                )
            else:
                support = 0
                soft_support = 0.0
                candidate_rmse = 2.0 * tolerance

            optical_rmse = 2.5 * tolerance
            optical_count = 0
            if (
                optical_uv is not None
                and optical_points is not None
                and len(optical_uv) >= 4
            ):
                particle_flow = cv2.perspectiveTransform(
                    np.asarray(optical_uv, dtype=np.float32).reshape(-1, 1, 2),
                    grid["H"],
                ).reshape(-1, 2)
                flow_errors = np.linalg.norm(
                    particle_flow - optical_points, axis=1
                )
                optical_rmse = float(
                    np.sqrt(np.mean(np.minimum(flow_errors, 3.0 * tolerance) ** 2))
                )
                optical_count = len(flow_errors)

            log_weights[index] += (
                0.42 * soft_support
                - 0.40 * (candidate_rmse / tolerance) ** 2
                - 0.75 * (optical_rmse / max(2.5, 0.18 * scale)) ** 2
            )
            records.append(
                {
                    "grid": grid,
                    "support": support,
                    "soft_support": soft_support,
                    "candidate_rmse": candidate_rmse,
                    "optical_rmse": optical_rmse,
                    "optical_count": optical_count,
                }
            )

        valid_indices = [
            index for index, record in enumerate(records) if record is not None
        ]
        if not valid_indices:
            self.reset()
            return None, {"confidence": 0.0}

        appearance_indices = sorted(
            valid_indices, key=lambda index: log_weights[index], reverse=True
        )[:8]
        for index in appearance_indices:
            appearance = _grid_appearance(
                frame, records[index]["grid"], gray=gray
            )
            records[index]["appearance"] = appearance
            patch = _rectified_grid_patch(
                frame, records[index]["grid"], gray=gray
            )
            template_correlation = _patch_correlation(patch, self.template)
            records[index]["patch"] = patch
            records[index]["template_correlation"] = template_correlation
            contrast = appearance.get("contrast", -30.0)
            if appearance["valid"]:
                log_weights[index] += 1.2 + min(2.0, contrast / 45.0)
            else:
                log_weights[index] -= 3.5 + min(2.0, abs(contrast) / 30.0)
            if self.template is not None:
                log_weights[index] += 1.2 * max(0.0, template_correlation)

        finite = np.isfinite(log_weights)
        if not np.any(finite):
            self.reset()
            return None, {"confidence": 0.0}
        maximum = float(np.max(log_weights[finite]))
        weights = np.exp(np.clip(log_weights - maximum, -60.0, 0.0))
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-12:
            self.reset()
            return None, {"confidence": 0.0}
        self.weights = weights / weight_sum
        effective_particles = 1.0 / float(np.sum(self.weights**2))

        best_index = int(np.argmax(self.weights))
        best_record = records[best_index]
        if "appearance" not in best_record:
            best_record["appearance"] = _grid_appearance(
                frame, best_record["grid"], gray=gray
            )
        if "patch" not in best_record:
            best_record["patch"] = _rectified_grid_patch(
                frame, best_record["grid"], gray=gray
            )
            best_record["template_correlation"] = _patch_correlation(
                best_record["patch"], self.template
            )
        estimate_corners = self.particles[best_index].copy()
        estimate = dict(best_record["grid"])

        contrast = best_record["appearance"].get("contrast", -30.0)
        support_term = np.clip((best_record["support"] - 2.0) / 5.0, 0.0, 1.0)
        contrast_term = np.clip((contrast - 5.0) / 35.0, 0.0, 1.0)
        optical_term = (
            np.clip(1.0 - best_record["optical_rmse"] / 12.0, 0.0, 1.0)
            if best_record["optical_count"] >= 4
            else 0.25
        )
        template_correlation = best_record.get("template_correlation", 0.0)
        confidence = float(
            0.42 * support_term
            + 0.33 * contrast_term
            + 0.25 * optical_term
        )
        if self.template is not None:
            template_term = np.clip(
                (template_correlation - 0.25) / 0.45, 0.0, 1.0
            )
            confidence = min(1.0, confidence + 0.10 * template_term)
        estimate["particle_confidence"] = confidence
        estimate["particle_support"] = best_record["support"]
        estimate["particle_optical_rmse"] = best_record["optical_rmse"]
        estimate["particle_optical_points"] = best_record["optical_count"]
        estimate["particle_template_correlation"] = template_correlation

        if self.last_estimate is not None:
            self.velocity = (
                0.78 * self.velocity
                + 0.22 * (estimate_corners - self.last_estimate)
            )
        self.last_estimate = estimate_corners.astype(np.float32)
        self.last_debug = {
            "confidence": confidence,
            "effective_particles": effective_particles,
            "support": best_record["support"],
            "candidate_rmse": best_record["candidate_rmse"],
            "optical_rmse": best_record["optical_rmse"],
            "optical_points": best_record["optical_count"],
            "appearance_contrast": contrast,
            "template_correlation": template_correlation,
        }

        if effective_particles < 0.55 * self.particle_count:
            self._systematic_resample()
        return estimate, dict(self.last_debug)

    def _systematic_resample(self):
        positions = (
            self.rng.random() + np.arange(self.particle_count)
        ) / self.particle_count
        cumulative = np.cumsum(self.weights)
        indices = np.searchsorted(cumulative, positions)
        self.particles = self.particles[indices].copy()
        self.weights.fill(1.0 / self.particle_count)
        noise = self._noisy_particles(
            np.zeros((4, 2), dtype=np.float32),
            self.particle_count,
            noise_scale=0.22,
        )
        noise -= np.mean(noise, axis=1, keepdims=True)
        self.particles += noise

    def assimilate(self, grid, frame=None, strength=0.7):
        corners = _particle_corners_from_grid(grid)
        if not self.initialized:
            self.initialize(grid)
            if frame is not None:
                self.template = _rectified_grid_patch(frame, grid)
            return
        count = int(round(self.particle_count * strength))
        replacement = self._noisy_particles(corners, count, noise_scale=0.55)
        keep_indices = np.argsort(self.weights)[-(self.particle_count - count) :]
        kept = self.particles[keep_indices]
        self.particles = np.concatenate([replacement, kept], axis=0).astype(
            np.float32
        )
        self.particles[0] = corners
        self.weights = np.full(
            self.particle_count, 1.0 / self.particle_count, dtype=float
        )
        self.last_estimate = corners.copy()
        if frame is not None:
            self.template = _rectified_grid_patch(frame, grid)

    def update_template(self, frame, grid, rate=0.08):
        patch = _rectified_grid_patch(frame, grid)
        if self.template is None:
            self.template = patch
            return
        correlation = _patch_correlation(patch, self.template)
        if correlation < 0.45:
            return
        self.template = cv2.addWeighted(
            self.template, 1.0 - rate, patch, rate, 0.0
        )


class VideoVisionProcessor:
    def __init__(
        self,
        particle_count=None,
        particle_output_threshold=0.32,
        max_unobserved_frames=18,
        performance_profile="robust",
    ):
        self.performance_profile = get_performance_profile(performance_profile)
        self.previous_gray = None
        self.previous_grid = None
        self.secondary_tracks = [None, None]
        self.unobserved_frames = 0
        self.geometric_rejection_frames = 0
        self.particle_output_threshold = particle_output_threshold
        self.max_unobserved_frames = max_unobserved_frames
        self.particle_filter = GridParticleFilter(
            particle_count=(
                int(particle_count)
                if particle_count is not None
                else self.performance_profile.particle_count
            )
        )
        self.tracking_state = "LOST"
        self.frames_since_detection = 0
        self.last_full_detection_time = 0.0
        self.last_global_detection_time = 0.0
        self.force_full_detection = True
        self.chromatic_evidence_score = 0
        self.stickerless_mode = False

    def reset(self):
        self.previous_gray = None
        self.previous_grid = None
        self.secondary_tracks = [None, None]
        self.unobserved_frames = 0
        self.geometric_rejection_frames = 0
        self.particle_filter.reset()
        self.tracking_state = "LOST"
        self.frames_since_detection = 0
        self.last_full_detection_time = 0.0
        self.last_global_detection_time = 0.0
        self.force_full_detection = True
        self.chromatic_evidence_score = 0
        self.stickerless_mode = False

    def _update_stickerless_mode(self, debug):
        full_face = debug.get("full_face", {})
        chromatic_candidate = (
            full_face.get("rejection_reason") == "low_grid_contrast"
            and full_face.get("chromatic_valid", False)
        )
        if chromatic_candidate:
            self.chromatic_evidence_score += 1
        else:
            self.chromatic_evidence_score = max(
                0, self.chromatic_evidence_score - 1
            )
        activated = (
            not self.stickerless_mode
            and self.chromatic_evidence_score >= 3
        )
        if activated:
            self.stickerless_mode = True
        return activated

    def _track_motion(self, gray):
        return self._track_grid_motion(gray, self.previous_grid)

    def _track_grid_motion(self, gray, grid):
        if self.previous_gray is None or grid is None:
            return {
                "transform": None,
                "uv": None,
                "points": None,
                "quality": 0.0,
                "count": 0,
            }
        old_points = cv2.perspectiveTransform(
            _FLOW_UV.reshape(-1, 1, 2),
            grid["H"],
        )
        new_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            old_points,
            None,
            winSize=(25, 25),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if new_points is None or forward_status is None:
            return {
                "transform": None,
                "uv": None,
                "points": None,
                "quality": 0.0,
                "count": 0,
            }
        backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self.previous_gray,
            new_points,
            None,
            winSize=(25, 25),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if backward_points is None or backward_status is None:
            return {
                "transform": None,
                "uv": None,
                "points": None,
                "quality": 0.0,
                "count": 0,
            }
        forward_backward = np.linalg.norm(
            old_points.reshape(-1, 2) - backward_points.reshape(-1, 2),
            axis=1,
        )
        valid = (
            forward_status.reshape(-1).astype(bool)
            & backward_status.reshape(-1).astype(bool)
            & (forward_backward < 1.8)
        )
        if np.count_nonzero(valid) < 5:
            return {
                "transform": None,
                "uv": None,
                "points": None,
                "quality": 0.0,
                "count": int(np.count_nonzero(valid)),
            }

        old_valid = old_points.reshape(-1, 2)[valid]
        new_valid = new_points.reshape(-1, 2)[valid]
        transform = None
        inlier_count = 0
        if len(old_valid) >= 8:
            transform, inliers = cv2.findHomography(
                old_valid,
                new_valid,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
            )
            if inliers is not None:
                inlier_count = int(np.count_nonzero(inliers))
        if transform is None or inlier_count < 5:
            affine, inliers = cv2.estimateAffinePartial2D(
                old_valid,
                new_valid,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
            )
            if affine is not None:
                transform = np.vstack([affine, [0.0, 0.0, 1.0]])
                inlier_count = (
                    int(np.count_nonzero(inliers)) if inliers is not None else 0
                )
        quality = float(
            np.clip(
                (inlier_count / max(len(old_valid), 1))
                * math.exp(-float(np.median(forward_backward[valid])) / 1.5),
                0.0,
                1.0,
            )
        )
        return {
            "transform": transform,
            "uv": _FLOW_UV[valid],
            "points": new_valid,
            "quality": quality,
            "count": len(new_valid),
        }

    def _tracking_roi(self, frame):
        grids = [self.previous_grid]
        grids.extend(
            track["grid"]
            for track in self.secondary_tracks
            if track is not None and track["missed"] < 4
        )
        grids = [grid for grid in grids if grid is not None]
        if not grids:
            return None
        points = np.concatenate(
            [
                _projective_polygon(grid, -1.8, 1.8, -1.8, 1.8)
                for grid in grids
            ],
            axis=0,
        )
        height, width = frame.shape[:2]
        x0 = max(0, int(math.floor(np.min(points[:, 0]))))
        y0 = max(0, int(math.floor(np.min(points[:, 1]))))
        x1 = min(width, int(math.ceil(np.max(points[:, 0]))))
        y1 = min(height, int(math.ceil(np.max(points[:, 1]))))
        if x1 - x0 < 80 or y1 - y0 < 80:
            return None
        edge_margin = 8
        near_edge = (
            x0 <= edge_margin
            or y0 <= edge_margin
            or x1 >= width - edge_margin
            or y1 >= height - edge_margin
        )
        roi_area = (x1 - x0) * (y1 - y0)
        if near_edge or roi_area >= 0.82 * width * height:
            return None
        return x0, y0, x1, y1

    @staticmethod
    def _scale_grid(grid, scale_x, scale_y):
        if grid is None:
            return None
        scaled = dict(grid)
        transform = np.array(
            [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        if grid.get("H") is not None:
            scaled["H"] = transform @ np.asarray(grid["H"], dtype=float)
            scaled["O"] = _project_uv(scaled, 0.0, 0.0)
            scaled["S1"] = _project_uv(scaled, 1.0, 0.0) - scaled["O"]
            scaled["S2"] = _project_uv(scaled, 0.0, 1.0) - scaled["O"]
        else:
            scaled["O"] = np.asarray(grid["O"], dtype=float) * (
                scale_x,
                scale_y,
            )
            scaled["S1"] = np.asarray(grid["S1"], dtype=float) * (
                scale_x,
                scale_y,
            )
            scaled["S2"] = np.asarray(grid["S2"], dtype=float) * (
                scale_x,
                scale_y,
            )
        return scaled

    def prepare_frame_shape(self, frame_shape):
        """Rescale tracker state when FAST mode alternates 640/720 frames."""
        if self.previous_gray is None:
            return
        old_height, old_width = self.previous_gray.shape[:2]
        new_height, new_width = frame_shape[:2]
        if old_width == new_width and old_height == new_height:
            return
        scale_x = new_width / max(old_width, 1)
        scale_y = new_height / max(old_height, 1)
        self.previous_gray = cv2.resize(
            self.previous_gray, (new_width, new_height)
        )
        self.previous_grid = self._scale_grid(
            self.previous_grid, scale_x, scale_y
        )
        for track in self.secondary_tracks:
            if track is not None:
                track["grid"] = self._scale_grid(
                    track["grid"], scale_x, scale_y
                )
        particle_filter = self.particle_filter
        scale = np.array([scale_x, scale_y], dtype=np.float32)
        if particle_filter.particles is not None:
            particle_filter.particles *= scale
        if particle_filter.last_estimate is not None:
            particle_filter.last_estimate *= scale
        particle_filter.velocity *= scale

    def _process_full_frame(self, frame, draw_overlay=True):
        started = time.perf_counter()
        now = time.monotonic()
        global_interval = (
            self.performance_profile.global_search_interval_ms / 1000.0
        )
        use_roi = (
            not self.performance_profile.always_detect
            and not self.force_full_detection
            and self.tracking_state == "LOCKED"
            and global_interval > 0.0
            and now - self.last_global_detection_time < global_interval
        )
        roi = self._tracking_roi(frame) if use_roi else None
        features = _extract_frame_features(frame, roi=roi)
        if roi is None:
            self.last_global_detection_time = now
        feature_finished = time.perf_counter()
        gray = features["gray"]
        flow = self._track_motion(gray)
        flow_finished = time.perf_counter()

        secondary_priors = [None, None]
        secondary_flows = []
        for index, track in enumerate(self.secondary_tracks):
            track_grid = (
                track["grid"]
                if track is not None and track["missed"] < 4
                else None
            )
            secondary_flow = self._track_grid_motion(gray, track_grid)
            secondary_flows.append(secondary_flow)
            if (
                track_grid is not None
                and secondary_flow["transform"] is not None
                and secondary_flow["quality"] >= 0.35
            ):
                transformed_corners = _transform_points(
                    _particle_corners_from_grid(track_grid),
                    secondary_flow["transform"],
                )
                secondary_priors[index] = _grid_from_particle_corners(
                    transformed_corners
                )

        particle_grid = None
        particle_debug = {"confidence": 0.0}
        if self.particle_filter.initialized:
            self.particle_filter.predict(
                optical_transform=flow["transform"],
                flow_quality=flow["quality"],
            )
            particle_grid, particle_debug = self.particle_filter.update(
                frame,
                features["all_candidates"],
                optical_uv=flow["uv"],
                optical_points=flow["points"],
                gray=gray,
            )

        particle_fallback = (
            particle_grid
            if particle_debug.get("confidence", 0.0)
            >= self.particle_output_threshold
            and particle_debug.get("support", 0) >= 4
            else None
        )
        result, observations, debug = process_frame(
            frame,
            prior_grid=particle_grid,
            fallback_grid=particle_fallback,
            frame_features=features,
            fallback_mode="particle",
            secondary_priors=secondary_priors,
            draw_overlay=draw_overlay,
            allow_chromatic=self.stickerless_mode,
        )
        if self._update_stickerless_mode(debug):
            result, observations, debug = process_frame(
                frame,
                prior_grid=particle_grid,
                fallback_grid=particle_fallback,
                frame_features=features,
                fallback_mode="particle",
                secondary_priors=secondary_priors,
                draw_overlay=draw_overlay,
                allow_chromatic=True,
            )
        fusion_finished = time.perf_counter()
        rejection_reason = debug["full_face"].get("rejection_reason")
        if rejection_reason in (
            "non_planar_grid",
            "inconsistent_facelet_scale",
        ):
            self.geometric_rejection_frames += 1
        else:
            self.geometric_rejection_frames = 0

        particle_track_coherent = (
            particle_debug.get("confidence", 0.0) >= 0.55
            and particle_debug.get("support", 0) >= 4
            and (
                particle_debug.get("template_correlation", 0.0) >= 0.35
                or (
                    particle_debug.get("optical_points", 0) >= 8
                    and particle_debug.get("optical_rmse", 99.0) <= 5.0
                )
            )
        )
        rejection_reset_limit = 7 if particle_track_coherent else 3
        if self.geometric_rejection_frames >= rejection_reset_limit:
            self.previous_grid = None
            self.secondary_tracks = [None, None]
            self.particle_filter.reset()
            self.geometric_rejection_frames = 0
            result, observations, debug = process_frame(
                frame,
                prior_grid=None,
                fallback_grid=None,
                frame_features=features,
                secondary_priors=None,
                draw_overlay=draw_overlay,
                allow_chromatic=self.stickerless_mode,
            )
            debug["tracker_reset"] = "geometric_rejection"
            debug["tracker_reset_limit"] = rejection_reset_limit
            particle_debug = {"confidence": 0.0, "reset": True}
        debug["particle_filter"] = particle_debug
        debug["stickerless_mode"] = self.stickerless_mode
        debug["optical_flow"] = {
            "quality": flow["quality"],
            "points": flow["count"],
        }

        detected_secondary = {
            int(item["source"].rsplit("_", 1)[1]) - 1: item
            for item in observations
            if item.get("source", "").startswith("secondary_face_")
        }
        next_secondary_tracks = [None, None]
        for index in range(2):
            detected = detected_secondary.get(index)
            if detected is not None:
                grid = {
                    "O": detected["O"].copy(),
                    "S1": detected["S1"].copy(),
                    "S2": detected["S2"].copy(),
                    "H": (
                        detected["H"].copy()
                        if detected.get("H") is not None
                        else None
                    ),
                }
                if grid["H"] is None:
                    grid = _grid_from_particle_corners(
                        _particle_corners_from_grid(grid)
                    )
                next_secondary_tracks[index] = {
                    "grid": grid,
                    "missed": 0,
                }
            elif (
                secondary_priors[index] is not None
                and self.secondary_tracks[index] is not None
                and self.secondary_tracks[index]["missed"] < 3
            ):
                next_secondary_tracks[index] = {
                    "grid": secondary_priors[index],
                    "missed": self.secondary_tracks[index]["missed"] + 1,
                }
        self.secondary_tracks = next_secondary_tracks
        debug["secondary_tracking"] = [
            {
                "active": track is not None,
                "missed": track["missed"] if track is not None else None,
                "flow_quality": secondary_flows[index]["quality"],
                "flow_points": secondary_flows[index]["count"],
            }
            for index, track in enumerate(self.secondary_tracks)
        ]

        primary = next(
            (item for item in observations if item.get("source") == "full_face"),
            None,
        )
        if primary is not None:
            measurement_grid = {
                "O": primary["O"].copy(),
                "S1": primary["S1"].copy(),
                "S2": primary["S2"].copy(),
                "H": primary["H"].copy() if primary.get("H") is not None else None,
                "neutral_face": bool(primary.get("neutral_face", False)),
            }
            if measurement_grid["H"] is None:
                neutral_face = measurement_grid["neutral_face"]
                measurement_grid = _grid_from_particle_corners(
                    _particle_corners_from_grid(measurement_grid)
                )
                measurement_grid["neutral_face"] = neutral_face
            self.previous_grid = measurement_grid
            if debug["full_face"]["mode"] == "detected":
                self.particle_filter.assimilate(
                    measurement_grid, frame=frame, strength=0.72
                )
            elif not self.particle_filter.initialized:
                self.particle_filter.initialize(measurement_grid)
                self.particle_filter.update_template(
                    frame, measurement_grid, rate=1.0
                )
            elif (
                particle_debug.get("confidence", 0.0) >= 0.72
                and particle_debug.get("template_correlation", 0.0) >= 0.48
            ):
                self.particle_filter.update_template(
                    frame, measurement_grid, rate=0.06
                )
            self.unobserved_frames = 0
        else:
            self.unobserved_frames += 1
            if (
                particle_grid is not None
                and particle_debug.get("confidence", 0.0) >= 0.35
            ):
                self.previous_grid = particle_grid
            if self.unobserved_frames > self.max_unobserved_frames:
                self.previous_grid = None
                self.particle_filter.reset()

        self.previous_gray = gray
        primary_visible = (
            int(sum(primary["visible_mask"])) if primary is not None else 0
        )
        if primary is not None and primary_visible >= 7:
            self.tracking_state = "LOCKED"
            self.force_full_detection = False
        elif self.previous_grid is not None:
            self.tracking_state = "DEGRADED"
            self.force_full_detection = True
        else:
            self.tracking_state = "LOST"
            self.force_full_detection = True
        self.frames_since_detection = 0
        self.last_full_detection_time = time.monotonic()
        debug["tracking_state"] = self.tracking_state
        debug["frame_mode"] = "full"
        debug["detection_roi"] = features.get("roi")
        debug["global_detection"] = roi is None
        debug["stage_timings"] = {
            "feature": (feature_finished - started) * 1000.0,
            "flow": (flow_finished - feature_finished) * 1000.0,
            "grid": (fusion_finished - flow_finished) * 1000.0,
            "fusion": (time.perf_counter() - fusion_finished) * 1000.0,
        }
        return result, observations, debug

    def _process_tracking_frame(self, frame, draw_overlay=True):
        started = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        feature_finished = time.perf_counter()
        flow = self._track_motion(gray)
        flow_finished = time.perf_counter()
        debug = {
            "candidate_count": {"strong": 0, "weak": 0, "color": 0},
            "full_face": {
                "found": False,
                "quality": 0.0,
                "visible": 0,
                "grid_score": 0.0,
                "mode": "tracking",
            },
            "secondary_faces": [],
            "partial_edges": [],
            "rejected_partials": [],
            "particle_filter": {"confidence": 0.0, "tracking_only": True},
            "optical_flow": {
                "quality": flow["quality"],
                "points": flow["count"],
            },
            "frame_mode": "tracking",
        }
        if (
            self.previous_grid is None
            or flow["transform"] is None
            or flow["quality"] < 0.42
            or flow["count"] < 7
        ):
            self.previous_gray = gray
            self.tracking_state = (
                "DEGRADED" if self.previous_grid is not None else "LOST"
            )
            self.force_full_detection = True
            debug["tracking_state"] = self.tracking_state
            debug["force_keyframe_reason"] = "optical_flow"
            debug["stage_timings"] = {
                "feature": (feature_finished - started) * 1000.0,
                "flow": (flow_finished - feature_finished) * 1000.0,
                "grid": 0.0,
                "fusion": 0.0,
            }
            return frame.copy(), [], debug

        transformed_corners = _transform_points(
            _particle_corners_from_grid(self.previous_grid),
            flow["transform"],
        )
        tracked_grid = _grid_from_particle_corners(transformed_corners)
        if tracked_grid is None:
            self.previous_gray = gray
            self.tracking_state = "DEGRADED"
            self.force_full_detection = True
            debug["tracking_state"] = self.tracking_state
            debug["force_keyframe_reason"] = "invalid_grid"
            return frame.copy(), [], debug
        tracked_grid["score"] = max(
            7.0, float(self.previous_grid.get("score", 7.0))
        )
        appearance = _grid_appearance(
            frame, tracked_grid, gray=gray, hsv=hsv
        )
        appearance_allowed = appearance.get("legacy_valid", False) or (
            self.stickerless_mode
            and appearance.get("chromatic_valid", False)
        ) or (
            tracked_grid.get("neutral_face", False)
            and appearance.get("bright_neutral_cells", 0) >= 8
        )
        primary = extract_observation(
            frame,
            lab,
            tracked_grid,
            [],
            "full_face",
            allow_inferred=True,
            hsv_frame=hsv,
        )
        primary["tracking_only"] = True
        primary["evidence_weight"] = self.performance_profile.tracking_weight
        primary["anchor_age"] = self.frames_since_detection + 1
        primary["optical_quality"] = flow["quality"]
        primary["appearance_contrast"] = float(
            appearance.get("contrast", 0.0)
        )
        primary["chromatic_valid"] = bool(
            appearance.get("chromatic_valid", False)
        )
        primary["neutral_face"] = bool(
            tracked_grid.get("neutral_face", False)
        )
        visible = int(sum(primary["visible_mask"]))
        primary_valid = (
            appearance_allowed
            and primary["visible_mask"][4]
            and visible >= 7
            and primary["anchor_age"]
            <= self.performance_profile.max_tracking_age
        )
        observations = [primary] if primary_valid else []
        debug["full_face"].update(
            {
                "found": primary_valid,
                "quality": primary["quality"],
                "visible": visible,
                "grid_score": primary["grid_score"],
                "appearance_contrast": appearance.get("contrast", 0.0),
                "matched_facelets": 0,
            }
        )

        next_secondary_tracks = [None, None]
        if primary_valid:
            for index, track in enumerate(self.secondary_tracks):
                if track is None or track["missed"] >= 4:
                    continue
                secondary_flow = self._track_grid_motion(gray, track["grid"])
                if (
                    secondary_flow["transform"] is None
                    or secondary_flow["quality"] < 0.40
                    or secondary_flow["count"] < 6
                ):
                    continue
                corners = _transform_points(
                    _particle_corners_from_grid(track["grid"]),
                    secondary_flow["transform"],
                )
                secondary_grid = _grid_from_particle_corners(corners)
                if secondary_grid is None:
                    continue
                secondary_grid["score"] = 7.0
                secondary_appearance = _grid_appearance(
                    frame, secondary_grid, gray=gray, hsv=hsv
                )
                secondary_appearance_allowed = secondary_appearance.get(
                    "legacy_valid", False
                ) or (
                    self.stickerless_mode
                    and secondary_appearance.get(
                        "chromatic_valid", False
                    )
                )
                secondary = extract_observation(
                    frame,
                    lab,
                    secondary_grid,
                    [],
                    f"secondary_face_{index + 1}",
                    allow_inferred=True,
                    hsv_frame=hsv,
                )
                secondary_visible = int(sum(secondary["visible_mask"]))
                adjacency_error = _grid_adjacency_error(
                    tracked_grid, secondary_grid
                )
                primary_step = 0.5 * (
                    float(np.linalg.norm(tracked_grid["S1"]))
                    + float(np.linalg.norm(tracked_grid["S2"]))
                )
                secondary_step = 0.5 * (
                    float(np.linalg.norm(secondary_grid["S1"]))
                    + float(np.linalg.norm(secondary_grid["S2"]))
                )
                step_ratio = secondary_step / max(primary_step, 1e-6)
                secondary_valid = (
                    secondary_appearance_allowed
                    and secondary["visible_mask"][4]
                    and secondary_visible >= 6
                    and secondary_flow["quality"] >= 0.48
                    and secondary_flow["count"] >= 8
                    and 0.35 <= step_ratio <= 2.20
                    and adjacency_error <= 0.90
                )
                debug["secondary_faces"].append(
                    {
                        "source": secondary["source"],
                        "accepted": secondary_valid,
                        "visible": secondary_visible,
                        "matched_facelets": 0,
                        "quality": secondary["quality"],
                        "grid_score": secondary["grid_score"],
                        "appearance_contrast": secondary_appearance.get(
                            "contrast", 0.0
                        ),
                        "adjacency_error": adjacency_error,
                        "step_ratio": step_ratio,
                        "tracking_only": True,
                    }
                )
                if not secondary_valid:
                    continue
                secondary["tracking_only"] = True
                secondary["evidence_weight"] = (
                    self.performance_profile.tracking_weight
                )
                secondary["anchor_age"] = self.frames_since_detection + 1
                secondary["optical_quality"] = secondary_flow["quality"]
                secondary["appearance_contrast"] = float(
                    secondary_appearance.get("contrast", 0.0)
                )
                secondary["chromatic_valid"] = bool(
                    secondary_appearance.get("chromatic_valid", False)
                )
                observations.append(secondary)
                next_secondary_tracks[index] = {
                    "grid": secondary_grid,
                    "missed": track["missed"] + 1,
                }

        fusion_finished = time.perf_counter()
        if primary_valid:
            self.previous_grid = tracked_grid
            self.secondary_tracks = next_secondary_tracks
            if self.particle_filter.initialized:
                self.particle_filter.predict(
                    optical_transform=flow["transform"],
                    flow_quality=flow["quality"],
                )
            self.tracking_state = "LOCKED"
            self.force_full_detection = False
        else:
            self.tracking_state = "DEGRADED"
            self.force_full_detection = True
            debug["force_keyframe_reason"] = "tracked_observation"
        self.frames_since_detection += 1
        self.previous_gray = gray
        debug["tracking_state"] = self.tracking_state
        debug["stickerless_mode"] = self.stickerless_mode
        debug["stage_timings"] = {
            "feature": (feature_finished - started) * 1000.0,
            "flow": (flow_finished - feature_finished) * 1000.0,
            "grid": (fusion_finished - flow_finished) * 1000.0,
            "fusion": (time.perf_counter() - fusion_finished) * 1000.0,
        }
        rendered = (
            _draw_observations(frame, observations)
            if draw_overlay
            else frame
        )
        return rendered, observations, debug

    def should_run_full_detection(self, now=None):
        now = now or time.monotonic()
        if self.performance_profile.always_detect:
            return True
        if self.force_full_detection or self.tracking_state != "LOCKED":
            return True
        if self.frames_since_detection >= self.performance_profile.detection_period - 1:
            return True
        elapsed_ms = (now - self.last_full_detection_time) * 1000.0
        return elapsed_ms >= self.performance_profile.full_detection_timeout_ms

    def process(self, frame, force_detection=False, draw_overlay=True):
        if force_detection or self.should_run_full_detection():
            return self._process_full_frame(
                frame, draw_overlay=draw_overlay
            )
        return self._process_tracking_frame(
            frame, draw_overlay=draw_overlay
        )
