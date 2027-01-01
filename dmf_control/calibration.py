from __future__ import annotations

import cv2
import numpy as np


class Calibration:
    def __init__(self) -> None:
        self._homography: np.ndarray | None = None

    def fit(self, pixel_points: list[tuple[float, float]], physical_points: list[tuple[float, float]]) -> None:
        src = np.array(pixel_points, dtype=np.float32)
        dst = np.array(physical_points, dtype=np.float32)
        h, _ = cv2.findHomography(src, dst)
        self._homography = h

    def pixel_to_physical(self, centroid_px: tuple[float, float]) -> tuple[float, float]:
        if self._homography is None:
            raise RuntimeError("Calibration not fitted: needs at least 4 reference points.")
        pt = np.array([[centroid_px]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._homography)
        x, y = out[0, 0]
        return float(x), float(y)

    def physical_to_pixel(self, point: tuple[float, float]) -> tuple[float, float]:
        if self._homography is None:
            raise RuntimeError("Calibration not fitted: needs at least 4 reference points.")
        inverse = np.linalg.inv(self._homography)
        pt = np.array([[point]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, inverse)
        x, y = out[0, 0]
        return float(x), float(y)

    def physical_area(self, contour: np.ndarray) -> float:
        if self._homography is None:
            raise RuntimeError("Calibration not fitted: needs at least 4 reference points.")
        pts = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
        return float(cv2.contourArea(cv2.perspectiveTransform(pts, self._homography)))

    def pixel_to_electrode(
        self,
        centroid_px: tuple[float, float],
        electrodes: dict[int, tuple[float, float]],
        threshold_mm: float,
    ) -> int | None:
        x, y = self.pixel_to_physical(centroid_px)
        best_id, best_dist = None, float("inf")
        for eid, (ex, ey) in electrodes.items():
            dist = ((x - ex) ** 2 + (y - ey) ** 2) ** 0.5
            if dist < best_dist:
                best_id, best_dist = eid, dist
        if best_id is not None and best_dist <= threshold_mm:
            return best_id
        return None


def estimate_mm_per_px(
    calibration: Calibration,
    electrodes: dict[int, tuple[float, float]],
    adjacency: dict[int, list[int]],
    electrode_pitch_mm: float,
) -> float:
    centers = {eid: calibration.physical_to_pixel(point) for eid, point in electrodes.items()}
    spacings = [
        float(np.hypot(centers[b][0] - centers[a][0], centers[b][1] - centers[a][1]))
        for a, neighbors in adjacency.items()
        for b in neighbors
        if a < b
    ]
    if not spacings:
        raise ValueError("No adjacent electrode pair to estimate the mm/px scale.")
    return electrode_pitch_mm / float(np.median(spacings))


NEAR_REACH = 0.75
LARGE_NEAR_REACH = 1.1


def build_proximity(
    electrodes: dict[int, tuple[float, float]],
    pitch_mm: float,
    large_electrode_ids: list[int],
) -> dict[int, set[int]]:
    large = set(large_electrode_ids)

    def reach(eid: int) -> float:
        return (LARGE_NEAR_REACH if eid in large else NEAR_REACH) * pitch_mm

    proximity: dict[int, set[int]] = {eid: set() for eid in electrodes}
    ids = list(electrodes.keys())
    for i, id_a in enumerate(ids):
        ax, ay = electrodes[id_a]
        for id_b in ids[i + 1 :]:
            bx, by = electrodes[id_b]
            if max(abs(bx - ax), abs(by - ay)) < reach(id_a) + reach(id_b):
                proximity[id_a].add(id_b)
                proximity[id_b].add(id_a)
    return proximity


def droplet_volume_ul(area_px: float, mm_per_px: float, plate_gap_mm: float) -> float:
    return area_px * mm_per_px**2 * plate_gap_mm
