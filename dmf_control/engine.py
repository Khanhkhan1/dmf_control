from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

from dmf_control.calibration import Calibration
from dmf_control.detector import Detection
from dmf_control.serial_link import SerialLink
from dmf_control.tracking import SETTLE_RADIUS_FRACTION, SETTLE_WINDOW, TrackedFrame, VisionLoop, is_settled

MERGE_GAP_FACTOR = 3.0
MERGE_AREA_MIN_RATIO = 0.8
ARRIVE_RADIUS_FACTOR = 0.5


def bfs_path(
    adjacency: dict[int, list[int]],
    start: int,
    target: int,
    electrodes: dict[int, tuple[float, float]] | None = None,
    blocked: set[int] | None = None,
) -> list[int]:
    if start == target:
        return [start]
    blocked = blocked or set()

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
            if neighbor in visited or neighbor in blocked:
                continue
            new_path = path + [neighbor]
            if neighbor == target:
                return new_path
            visited.add(neighbor)
            queue.append(new_path)
    raise ValueError(f"No path from E{start} to E{target}")


class Engine:
    def __init__(
        self,
        serial: SerialLink,
        calibration: Calibration,
        electrodes: dict[int, tuple[float, float]],
        adjacency: dict[int, list[int]],
        proximity: dict[int, set[int]],
        pad_threshold_mm: float,
        overlap_ms: int,
        vision: VisionLoop,
        abort: threading.Event | None = None,
        on_trace: Callable[[str], None] | None = None,
        area_check: bool = True,
        step_dwell_ms: int = 0,
        on_reroute: Callable[[str], None] | None = None,
    ) -> None:
        self._serial = serial
        self._on_reroute = on_reroute
        self._stuck_pads: set[int] = set()
        self._step_dwell_ms = step_dwell_ms
        self._area_check = area_check
        self._calibration = calibration
        self._electrodes = electrodes
        self._adjacency = adjacency
        self._proximity = proximity
        self._pad_threshold_mm = pad_threshold_mm
        self._overlap_ms = overlap_ms
        self._vision = vision
        self._settle_radius = SETTLE_RADIUS_FRACTION * pad_threshold_mm
        self._arrive_radius = ARRIVE_RADIUS_FACTOR * pad_threshold_mm
        self._abort = abort
        self._on_trace = on_trace
        self._last_pixel: dict[int, tuple[float, float]] = {}
        self._track_of: dict[int, int | None] = {}
        self._recent: dict[int, deque] = {}
        self._lost: dict[int, int] = {}
        self._start_area: dict[int, float] = {}
        self._planned_targets: dict[int, int] = {}
        self._planned_paths: dict[int, list[int]] = {}
        self._frame_index = vision.latest().index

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

    def _next_frame(self) -> TrackedFrame:
        self._check_abort()
        frame = self._vision.wait_next(self._frame_index)
        self._frame_index = frame.index
        return frame

    def seed_position(self, droplet_id: int, detection: Detection) -> None:
        centroid_px = detection.centroid_px
        self._last_pixel[droplet_id] = centroid_px
        self._track_of[droplet_id] = None
        self._start_area[droplet_id] = self._calibration.physical_area(detection.contour)
        electrode = self._calibration.pixel_to_electrode(
            centroid_px,
            self._electrodes,
            self._pad_threshold_mm,
        )
        if electrode is None:
            self._trace(f"Seed droplet {droplet_id}: pixel {centroid_px}, not on any pad")
        else:
            self._trace(f"Seed droplet {droplet_id}: pad E{electrode}")

    def _jump(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        pa = self._calibration.pixel_to_physical(a)
        pb = self._calibration.pixel_to_physical(b)
        return ((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2) ** 0.5

    def _locate(self, droplet_id: int, frame: TrackedFrame) -> Detection | None:
        track_id = self._track_of.get(droplet_id)
        if track_id is not None:
            for detection in frame.detections:
                if detection.track_id == track_id:
                    self._last_pixel[droplet_id] = detection.centroid_px
                    return detection
        last = self._last_pixel.get(droplet_id)
        if last is None:
            return None
        claimed = {tid for did, tid in self._track_of.items() if did != droplet_id and tid is not None}
        candidates = [d for d in frame.droplets if d.track_id not in claimed]
        if not candidates:
            return None
        best = min(candidates, key=lambda d: self._jump(last, d.centroid_px))
        if self._jump(last, best.centroid_px) > 2 * self._pad_threshold_mm:
            return None
        if track_id != best.track_id:
            self._trace(f"Droplet {droplet_id}: assigned ByteTrack track #{best.track_id}")
        self._track_of[droplet_id] = best.track_id
        self._last_pixel[droplet_id] = best.centroid_px
        return best

    def _electrode_in(self, droplet_id: int, frame: TrackedFrame) -> int | None:
        detection = self._locate(droplet_id, frame)
        if detection is None:
            return None
        return self._calibration.pixel_to_electrode(
            detection.centroid_px, self._electrodes, self._pad_threshold_mm
        )

    def _observe(self, droplet_id: int, frame: TrackedFrame) -> int | None:
        detection = self._locate(droplet_id, frame)
        recent = self._recent.setdefault(droplet_id, deque(maxlen=SETTLE_WINDOW))
        if detection is None:
            recent.clear()
            return None
        recent.append(self._calibration.pixel_to_physical(detection.centroid_px))
        return self._calibration.pixel_to_electrode(
            detection.centroid_px, self._electrodes, self._pad_threshold_mm
        )

    def _settled(self, droplet_id: int) -> bool:
        recent = self._recent.get(droplet_id)
        return recent is not None and len(recent) == SETTLE_WINDOW and is_settled(recent, self._settle_radius)

    def _centred(self, droplet_id: int, electrode: int, frame: TrackedFrame) -> bool:
        detection = self._locate(droplet_id, frame)
        if detection is None:
            return False
        x, y = self._calibration.pixel_to_physical(detection.centroid_px)
        ex, ey = self._electrodes[electrode]
        return ((x - ex) ** 2 + (y - ey) ** 2) ** 0.5 <= self._arrive_radius

    def _arrived(self, droplet_id: int, target_electrode: int, frame: TrackedFrame) -> bool:
        return (
            self._observe(droplet_id, frame) == target_electrode
            and self._settled(droplet_id)
            and self._centred(droplet_id, target_electrode, frame)
        )

    def planned_moves(self) -> tuple[dict[int, int], dict[int, list[int]]]:
        return self._planned_targets, self._planned_paths

    def droplet_tracks(self) -> dict[int, int]:
        return {d: t for d, t in dict(self._track_of).items() if t is not None}

    def pad_distance(self, electrode_a: int, electrode_b: int) -> float:
        (ax, ay), (bx, by) = self._electrodes[electrode_a], self._electrodes[electrode_b]
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

    def current_electrode(self, droplet_id: int) -> int | None:
        return self._electrode_in(droplet_id, self._next_frame())

    def _forget(self, droplet_id: int) -> None:
        for store in (self._track_of, self._last_pixel, self._recent, self._lost):
            store.pop(droplet_id, None)

    def _zone(self, electrode: int) -> set[int]:
        return {electrode} | self._proximity.get(electrode, set())

    def _blocked_for(self, droplet_id: int, pads: dict[int, int], targets: dict[int, int]) -> set[int]:
        blocked: set[int] = self._stuck_pads - {targets[droplet_id]}
        for other, pad in pads.items():
            if other != droplet_id and targets.get(other) != targets[droplet_id]:
                blocked |= self._zone(pad)
        return blocked

    def _clash(self, a: int, pad_a: int, b: int, pad_b: int, targets: dict[int, int]) -> bool:
        return targets.get(a) != targets.get(b) and pad_b in self._zone(pad_a)

    def _absorb_merged(self, targets: dict[int, int], frame: TrackedFrame) -> None:
        if len(frame.droplets) >= len(self._track_of):
            self._lost.clear()
            return
        gap = MERGE_GAP_FACTOR * self._pad_threshold_mm
        for droplet_id in sorted(d for d in targets if d in self._track_of):
            if self._locate(droplet_id, frame) is not None:
                self._lost.pop(droplet_id, None)
                continue
            last = self._last_pixel.get(droplet_id)
            partners = [
                other
                for other in self._track_of
                if other != droplet_id and targets.get(other) == targets[droplet_id] and other in self._last_pixel
            ]
            if last is None or not any(self._jump(last, self._last_pixel[o]) <= gap for o in partners):
                self._lost.pop(droplet_id, None)
                continue
            self._lost[droplet_id] = self._lost.get(droplet_id, 0) + 1
            if self._lost[droplet_id] >= SETTLE_WINDOW:
                self._trace(f"Droplet {droplet_id} merged into a neighbouring droplet with the same target")
                self._forget(droplet_id)

    def move_droplets(
        self,
        targets: dict[int, int],
        timeout_ms: int | None = None,
        retries: int = 1,
    ) -> list[int]:
        self._trace("Move: " + ", ".join(f"droplet {d} -> E{t}" for d, t in targets.items()))
        self._planned_targets = dict(targets)
        try:
            for attempt in range(retries + 1):
                try:
                    self._move_once(targets, timeout_ms)
                    break
                except (TimeoutError, RuntimeError):
                    if attempt == retries:
                        raise
                    frame = self._next_frame()
                    codes = [
                        pad
                        for droplet_id in list(self._track_of)
                        if (pad := self._electrode_in(droplet_id, frame)) is not None
                    ]
                    if codes:
                        self._trace(f"Retry: switching on again {','.join(f'E{c}' for c in codes)}")
                        self._send_active_electrodes(codes)
        finally:
            self._planned_targets, self._planned_paths = {}, {}
        return [d for d in targets if d in self._track_of]

    def _move_once(self, targets: dict[int, int], timeout_ms: int | None) -> None:
        frame = self._next_frame()
        pads: dict[int, int] = {}
        for droplet_id in self._track_of:
            pad = self._electrode_in(droplet_id, frame)
            if pad is None:
                raise RuntimeError(f"Cannot locate droplet {droplet_id}")
            pads[droplet_id] = pad
        off_centre = {
            d for d in targets
            if d in pads and pads[d] == targets[d] and not self._centred(d, targets[d], frame)
        }

        while True:
            movers = [d for d in targets if d in self._track_of]
            pending = [d for d in movers if pads[d] != targets[d] or d in off_centre]
            if not pending:
                return
            steps: dict[int, int] = {}
            paths: dict[int, list[int]] = {}
            for droplet_id in pending:
                if droplet_id in off_centre:
                    path = [targets[droplet_id]]
                else:
                    try:
                        path = bfs_path(
                            self._adjacency,
                            pads[droplet_id],
                            targets[droplet_id],
                            self._electrodes,
                            self._blocked_for(droplet_id, pads, targets),
                        )
                    except ValueError:
                        continue
                paths[droplet_id] = path
                step = path[1] if len(path) > 1 else path[0]
                if any(self._clash(droplet_id, step, other, s, targets) for other, s in steps.items()):
                    continue
                steps[droplet_id] = step
            self._planned_paths = paths
            if not steps:
                raise RuntimeError(
                    "Blocked: no droplet can move on without breaking the spacing rule ("
                    + ", ".join(f"droplet {d} at E{pads[d]}" for d in pending)
                    + ")"
                    + (
                        "; also avoiding pads droplets did not move onto: "
                        + ",".join(f"E{p}" for p in sorted(self._stuck_pads))
                        if self._stuck_pads else ""
                    )
                )

            active = [steps.get(d, pads[d]) for d in pads]
            self._trace(
                "Step: "
                + ", ".join(f"droplet {d} E{pads[d]}->E{s}" for d, s in steps.items())
                + f"; on {','.join(f'E{p}' for p in active)}"
            )
            self._send_active_electrodes(active)
            time.sleep(self._overlap_ms / 1000)
            for droplet_id in steps:
                self._recent.pop(droplet_id, None)
            deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
            while True:
                frame = self._next_frame()
                before = len(self._track_of)
                self._absorb_merged(targets, frame)
                if len(self._track_of) < before:
                    active = [steps.get(d, pads[d]) for d in pads if d in self._track_of]
                    self._trace("Merged en route: only switching on " + ",".join(f"E{p}" for p in active))
                    self._send_active_electrodes(active)
                    for droplet_id in steps:
                        self._recent.pop(droplet_id, None)
                    deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
                if all(d not in self._track_of or self._arrived(d, s, frame) for d, s in steps.items()):
                    break
                if deadline is not None and time.monotonic() > deadline:
                    if self._on_reroute is not None and self._avoid_stuck(steps, pads, targets, frame):
                        return self._move_once(targets, timeout_ms)
                    raise TimeoutError(
                        "Droplet did not reach the next pad in time: "
                        + ", ".join(f"droplet {d} -> E{s}" for d, s in steps.items() if d in self._track_of)
                    )
            for droplet_id, step in steps.items():
                if droplet_id in self._track_of:
                    pads[droplet_id] = step
                off_centre.discard(droplet_id)
            pads = {d: p for d, p in pads.items() if d in self._track_of}
            dwell_until = time.monotonic() + self._step_dwell_ms / 1000
            while time.monotonic() < dwell_until:
                self._check_abort()
                time.sleep(0.05)

    def _avoid_stuck(
        self, steps: dict[int, int], pads: dict[int, int], targets: dict[int, int], frame: TrackedFrame
    ) -> bool:
        added = False
        for droplet_id, step in steps.items():
            old = pads[droplet_id]
            if droplet_id not in self._track_of or step == old or self._electrode_in(droplet_id, frame) != old:
                continue
            if step == targets[droplet_id]:
                self._on_reroute(
                    f"Droplet {droplet_id} did not move from E{old} onto E{step}, which is its target: "
                    "no other way in"
                )
                continue
            self._stuck_pads.add(step)
            added = True
            self._on_reroute(
                f"Droplet {droplet_id} did not move from E{old} onto E{step}: avoiding E{step} "
                f"for the rest of the cycle, finding another path from E{old}"
            )
        return added

    def choose_merge_pad(self, group: list[int], prefer_near: int, exclude: set[int] | None = None) -> int:
        frame = self._next_frame()
        pads: dict[int, int] = {}
        for droplet_id in self._track_of:
            pad = self._electrode_in(droplet_id, frame)
            if pad is None:
                raise RuntimeError(f"Cannot locate droplet {droplet_id}")
            pads[droplet_id] = pad
        blocked: set[int] = set(self._stuck_pads)
        for other, pad in pads.items():
            if other not in group:
                blocked |= self._zone(pad)
        best: tuple[tuple[int, int, float], int] | None = None
        for target in self._electrodes:
            if target in blocked or (exclude and target in exclude):
                continue
            steps = []
            for droplet_id in group:
                try:
                    path = bfs_path(self._adjacency, pads[droplet_id], target, self._electrodes, blocked)
                except ValueError:
                    break
                steps.append(len(path) - 1)
            else:
                key = (max(steps), sum(steps), self.pad_distance(target, prefer_near))
                if best is None or key < best[0]:
                    best = (key, target)
        if best is None:
            raise RuntimeError(f"No merge pad found for droplets {'/'.join(map(str, group))}")
        (farthest, total, _), target = best
        self._trace(
            f"Merge pad for droplets {'/'.join(map(str, group))}: E{target} "
            f"(farthest droplet {farthest} steps, {total} steps in total)"
        )
        return target

    def confirm_merge(self, group: list[int], merge_electrode: int, timeout_ms: int | None = None) -> int:
        targets = {d: merge_electrode for d in group}
        expected_area = sum(self._start_area.get(d, 0.0) for d in group)
        for droplet_id in group:
            self._recent.pop(droplet_id, None)
        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        ratio = None
        while True:
            frame = self._next_frame()
            self._absorb_merged(targets, frame)
            members = [d for d in group if d in self._track_of]
            if len(members) == 1:
                on_pad = self._arrived(members[0], merge_electrode, frame)
                detection = self._locate(members[0], frame)
                if on_pad and detection is not None and len(frame.droplets) == len(self._track_of):
                    ratio = self._calibration.physical_area(detection.contour) / expected_area
                    if not self._area_check or ratio >= MERGE_AREA_MIN_RATIO:
                        area_note = (
                            f"area {ratio:.0%} of the starting total" if self._area_check
                            else "area not checked (no glass)"
                        )
                        self._trace(
                            f"Merge confirmed {'/'.join(map(str, group))}: droplet {members[0]} left at "
                            f"E{merge_electrode}, {area_note}"
                        )
                        return members[0]
            if deadline is not None and time.monotonic() > deadline:
                detail = "" if ratio is None or not self._area_check else f" (area only {ratio:.0%} of the starting total)"
                raise TimeoutError(f"Merge of droplets {'/'.join(map(str, group))} not confirmed in time{detail}")
