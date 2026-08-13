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
            raise RuntimeError("Calibration has not been fit(): needs at least 4 reference points.")
        pt = np.array([[centroid_px]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._homography)
        x, y = out[0, 0]
        return float(x), float(y)

    def physical_to_pixel(self, point: tuple[float, float]) -> tuple[float, float]:
        if self._homography is None:
            raise RuntimeError("Calibration has not been fit(): needs at least 4 reference points.")
        inverse = np.linalg.inv(self._homography)
        pt = np.array([[point]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, inverse)
        x, y = out[0, 0]
        return float(x), float(y)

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


def build_adjacency(
    electrodes: dict[int, tuple[float, float]],
    pitch_mm: float,
    tolerance_mm: float = 0.3,
) -> dict[int, list[int]]:
    adjacency: dict[int, list[int]] = {eid: [] for eid in electrodes}
    ids = list(electrodes.keys())
    for i, id_a in enumerate(ids):
        ax, ay = electrodes[id_a]
        for id_b in ids[i + 1 :]:
            bx, by = electrodes[id_b]
            dx, dy = bx - ax, by - ay
            dist = (dx**2 + dy**2) ** 0.5
            if abs(dist - pitch_mm) > tolerance_mm:
                continue
            if min(abs(dx), abs(dy)) > tolerance_mm:
                continue
            adjacency[id_a].append(id_b)
            adjacency[id_b].append(id_a)
    return adjacency
