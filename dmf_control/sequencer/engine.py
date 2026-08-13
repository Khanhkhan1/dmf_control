from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

from dmf_control.comm.serial_link import SerialLink
from dmf_control.vision.calibration import Calibration
from dmf_control.vision.detection import Detection


def bfs_path(
    adjacency: dict[int, list[int]],
    start: int,
    target: int,
    electrodes: dict[int, tuple[float, float]] | None = None,
) -> list[int]:
    if start == target:
        return [start]

    def neighbor_key(electrode: int) -> tuple[float, int]:
        if electrodes is None or target not in electrodes or electrode not in electrodes:
            return (0.0, electrode)
        x, y = electrodes[electrode]
        tx, ty = electrodes[target]
        distance_to_target = ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5
        return (distance_to_target, electrode)

    visited = {start}
    queue = deque([[start]])
    while queue:
        path = queue.popleft()
        for neighbor in sorted(adjacency.get(path[-1], []), key=neighbor_key):
            if neighbor in visited:
                continue
            new_path = path + [neighbor]
            if neighbor == target:
                return new_path
            visited.add(neighbor)
            queue.append(new_path)
    raise ValueError(f"No path found from {start} to {target}")


class Engine:
    def __init__(
        self,
        serial: SerialLink,
        calibration: Calibration,
        electrodes: dict[int, tuple[float, float]],
        adjacency: dict[int, list[int]],
        pad_threshold_mm: float,
        overlap_ms: int,
        get_detections: Callable[[], list[Detection]],
        confirm_debounce_frames: int = 3,
        poll_interval_s: float = 0.1,
        abort: threading.Event | None = None,
        on_trace: Callable[[str], None] | None = None,
    ) -> None:
        self._serial = serial
        self._calibration = calibration
        self._electrodes = electrodes
        self._adjacency = adjacency
        self._pad_threshold_mm = pad_threshold_mm
        self._overlap_ms = overlap_ms
        self._get_detections = get_detections
        self._confirm_debounce_frames = confirm_debounce_frames
        self._poll_interval_s = poll_interval_s
        self._abort = abort
        self._on_trace = on_trace
        self._last_pixel: dict[int, tuple[float, float]] = {}

    def _trace(self, message: str) -> None:
        if self._on_trace is not None:
            self._on_trace(message)

    def _send_active_electrodes(self, codes: list[int]) -> None:
        active = []
        for code in codes:
            if code not in active:
                active.append(code)
        self._serial.send_electrodes(active)
        self._trace("E:" + ",".join(str(code) for code in active))

    def _check_abort(self) -> None:
        if self._abort is not None and self._abort.is_set():
            raise RuntimeError("Aborted")

    def seed_position(self, droplet_id: int, centroid_px: tuple[float, float]) -> None:
        self._last_pixel[droplet_id] = centroid_px
        electrode = self._calibration.pixel_to_electrode(
            centroid_px,
            self._electrodes,
            self._pad_threshold_mm,
        )
        if electrode is None:
            self._trace(f"Seed droplet {droplet_id}: pixel {centroid_px}, not yet assigned to a pad")
        else:
            self._trace(f"Seed droplet {droplet_id}: pad E{electrode}")

    def _track(self, droplet_id: int) -> Detection | None:
        detections = self._get_detections()
        if not detections:
            return None
        last = self._last_pixel.get(droplet_id)
        if last is None:
            return None
        best = min(
            detections,
            key=lambda d: (d.centroid_px[0] - last[0]) ** 2 + (d.centroid_px[1] - last[1]) ** 2,
        )
        last_phys = self._calibration.pixel_to_physical(last)
        best_phys = self._calibration.pixel_to_physical(best.centroid_px)
        jump = ((best_phys[0] - last_phys[0]) ** 2 + (best_phys[1] - last_phys[1]) ** 2) ** 0.5
        if jump > 2 * self._pad_threshold_mm:
            return None
        self._last_pixel[droplet_id] = best.centroid_px
        return best

    def neighbors(self, electrode: int) -> list[int]:
        return self._adjacency.get(electrode, [])

    def current_electrode(self, droplet_id: int) -> int | None:
        detection = self._track(droplet_id)
        if detection is None:
            return None
        return self._calibration.pixel_to_electrode(
            detection.centroid_px, self._electrodes, self._pad_threshold_mm
        )

    def wait_for_arrival(self, droplet_id: int, target_electrode: int, timeout_ms: int | None) -> None:
        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        consecutive = 0
        while True:
            self._check_abort()
            if self.current_electrode(droplet_id) == target_electrode:
                consecutive += 1
                if consecutive >= self._confirm_debounce_frames:
                    return
            else:
                consecutive = 0
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"Droplet {droplet_id} did not reach electrode {target_electrode} in time")
            time.sleep(self._poll_interval_s)

    def move(
        self,
        droplet_id: int,
        target_electrode: int,
        timeout_ms: int | None = None,
        hold_electrodes: list[int] | None = None,
    ) -> None:
        start = self.current_electrode(droplet_id)
        if start is None:
            raise RuntimeError(f"Could not determine current position of droplet {droplet_id}")
        path = bfs_path(self._adjacency, start, target_electrode, self._electrodes)
        self._trace(
            f"Move droplet {droplet_id}: E{start} -> E{target_electrode}; path "
            + " -> ".join(f"E{pad}" for pad in path)
        )
        hold = hold_electrodes or []
        for prev, nxt in zip(path, path[1:]):
            self._check_abort()
            self._trace(
                f"Step droplet {droplet_id}: activate "
                + ",".join(f"E{pad}" for pad in hold + [nxt])
                + f" (deactivate E{prev}) to pull toward E{nxt}"
            )
            self._send_active_electrodes(hold + [nxt])
            time.sleep(self._overlap_ms / 1000)
            self.wait_for_arrival(droplet_id, nxt, timeout_ms)
            self._trace(f"Confirmed droplet {droplet_id} reached E{nxt}")

    def _move_together(
        self,
        droplet_a: int,
        droplet_b: int,
        target: int,
        timeout_ms: int | None,
    ) -> None:
        start_a = self.current_electrode(droplet_a)
        start_b = self.current_electrode(droplet_b)
        if start_a is None:
            raise RuntimeError(f"Could not determine current position of droplet {droplet_a}")
        if start_b is None:
            raise RuntimeError(f"Could not determine current position of droplet {droplet_b}")
        path_a = bfs_path(self._adjacency, start_a, target, self._electrodes)
        path_b = bfs_path(self._adjacency, start_b, target, self._electrodes)
        self._trace(
            f"Move together: droplet {droplet_a} path "
            + " -> ".join(f"E{p}" for p in path_a)
            + f"; droplet {droplet_b} path "
            + " -> ".join(f"E{p}" for p in path_b)
        )
        idx_a, idx_b = 0, 0
        cur_a, cur_b = start_a, start_b
        while idx_a < len(path_a) - 1 or idx_b < len(path_b) - 1:
            self._check_abort()
            if len(self._get_detections()) <= 1:
                self._trace(f"Droplets {droplet_a}/{droplet_b} merged early before finishing the path, stopping")
                return
            nxt_a = path_a[idx_a + 1] if idx_a < len(path_a) - 1 else cur_a
            nxt_b = path_b[idx_b + 1] if idx_b < len(path_b) - 1 else cur_b
            self._trace(
                f"Step together: activate E{nxt_a},E{nxt_b} (deactivate E{cur_a},E{cur_b}) to pull toward E{target}"
            )
            self._send_active_electrodes([nxt_a, nxt_b])
            time.sleep(self._overlap_ms / 1000)
            need_a = idx_a < len(path_a) - 1
            need_b = idx_b < len(path_b) - 1
            deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
            consecutive_a = consecutive_b = 0
            while True:
                self._check_abort()
                if len(self._get_detections()) <= 1:
                    self._trace(f"Droplets {droplet_a}/{droplet_b} merged while waiting for step confirmation, stopping")
                    return
                if need_a:
                    consecutive_a = consecutive_a + 1 if self.current_electrode(droplet_a) == nxt_a else 0
                if need_b:
                    consecutive_b = consecutive_b + 1 if self.current_electrode(droplet_b) == nxt_b else 0
                a_ok = not need_a or consecutive_a >= self._confirm_debounce_frames
                b_ok = not need_b or consecutive_b >= self._confirm_debounce_frames
                if a_ok and b_ok:
                    break
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Droplets {droplet_a}/{droplet_b} did not reach E{nxt_a}/E{nxt_b} in time"
                    )
                time.sleep(self._poll_interval_s)
            if need_a:
                idx_a += 1
                cur_a = nxt_a
            if need_b:
                idx_b += 1
                cur_b = nxt_b
        self._trace(f"Confirmed droplets {droplet_a} and {droplet_b} reached E{target}")

    def merge(
        self,
        droplet_a: int,
        droplet_b: int,
        merge_electrode: int,
        timeout_ms: int | None = None,
        retries: int = 1,
    ) -> None:
        target = merge_electrode
        self._trace(f"Merge: moving droplets {droplet_a} and {droplet_b} together to fixed electrode E{target}")

        for attempt in range(retries + 1):
            try:
                self._move_together(droplet_a, droplet_b, target, timeout_ms)
                break
            except (TimeoutError, RuntimeError):
                if attempt == retries:
                    raise
                self._check_abort()
                codes = [
                    code
                    for code in (self.current_electrode(droplet_a), self.current_electrode(droplet_b))
                    if code is not None
                ]
                if codes:
                    self._trace(f"Retrying merge: re-asserting {','.join(f'E{c}' for c in codes)}")
                    self._send_active_electrodes(codes)

        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        consecutive = 0
        while True:
            self._check_abort()
            if len(self._get_detections()) <= 1:
                consecutive += 1
                if consecutive >= self._confirm_debounce_frames:
                    self._trace(f"Confirmed merge {droplet_a}/{droplet_b}: down to <= 1 blob")
                    remaining = self._get_detections()
                    if remaining:
                        self._last_pixel[droplet_a] = remaining[0].centroid_px
                    return
            else:
                consecutive = 0
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"Could not confirm merge of droplets {droplet_a}/{droplet_b} in time")
            time.sleep(self._poll_interval_s)
