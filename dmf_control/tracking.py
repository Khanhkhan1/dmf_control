from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from dmf_control.detector import Detection

HIGH_CONF_DET_THRESHOLD = 0.75
TRACK_ACTIVATION_THRESHOLD = 0.85
MINIMUM_CONSECUTIVE_FRAMES = 2
MINIMUM_IOU_THRESHOLD = 0.1
LOST_TRACK_BUFFER = 30
FRAME_RATE = 30
MAX_FAILED_READS = 30

SETTLE_WINDOW = 4
SETTLE_RADIUS_FRACTION = 0.1


def is_settled(points: Sequence[tuple[float, float]], radius: float) -> bool:
    arr = np.asarray(points, dtype=np.float64)
    return bool(np.max(np.linalg.norm(arr - arr.mean(axis=0), axis=1)) <= radius)


class DetectionSource(Protocol):
    last_frame: np.ndarray | None

    def get_detections(self) -> list[Detection]: ...


class DropletTracker:
    def __init__(self) -> None:
        self._tracker = ByteTrackTracker(
            lost_track_buffer=LOST_TRACK_BUFFER,
            frame_rate=FRAME_RATE,
            track_activation_threshold=TRACK_ACTIVATION_THRESHOLD,
            minimum_consecutive_frames=MINIMUM_CONSECUTIVE_FRAMES,
            minimum_iou_threshold=MINIMUM_IOU_THRESHOLD,
            high_conf_det_threshold=HIGH_CONF_DET_THRESHOLD,
        )

    def update(self, detections: list[Detection]) -> list[Detection]:
        boxes = [cv2.boundingRect(det.contour) for det in detections]
        xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h in boxes], dtype=np.float32).reshape(-1, 4)
        confidence = np.array([det.confidence for det in detections], dtype=np.float32)
        tracked = self._tracker.update(
            sv.Detections(xyxy=xyxy, confidence=confidence, data={"index": np.arange(len(detections))})
        )
        for index, track_id in zip(tracked.data.get("index", []), tracked.tracker_id):
            if track_id >= 0:
                detections[int(index)].track_id = int(track_id)
        return detections


@dataclass(frozen=True)
class TrackedFrame:
    index: int
    frame: np.ndarray | None
    detections: list[Detection]
    timestamp: float

    @property
    def droplets(self) -> list[Detection]:
        return [det for det in self.detections if det.track_id is not None]


class VisionLoop:
    def __init__(
        self,
        source: DetectionSource,
        detection_filter: Callable[[list[Detection]], list[Detection]] | None = None,
    ) -> None:
        self._source = source
        self._filter = detection_filter
        self._tracker = DropletTracker()
        self._cond = threading.Condition()
        self._latest = TrackedFrame(0, None, [], time.time())
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: Exception | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        index = 0
        failed_reads = 0
        try:
            while not self._stop.is_set():
                detections = self._source.get_detections()
                frame = self._source.last_frame
                if frame is None:
                    failed_reads += 1
                    if failed_reads >= MAX_FAILED_READS:
                        raise RuntimeError("Could not read frames from the camera/video")
                    time.sleep(0.01)
                    continue
                failed_reads = 0
                if self._filter is not None:
                    detections = self._filter(detections)
                detections = self._tracker.update(detections)
                index += 1
                with self._cond:
                    self._latest = TrackedFrame(index, frame, detections, time.time())
                    self._cond.notify_all()
        except Exception as exc:
            self.error = exc
        finally:
            self._stop.set()
            with self._cond:
                self._cond.notify_all()

    def latest(self) -> TrackedFrame:
        with self._cond:
            return self._latest

    def wait_next(self, after_index: int, timeout: float = 2.0) -> TrackedFrame:
        with self._cond:
            ready = self._cond.wait_for(lambda: self._latest.index > after_index or self._stop.is_set(), timeout)
            if self._latest.index > after_index:
                return self._latest
            if not ready:
                raise TimeoutError("No new frame from the camera")
            raise RuntimeError(f"Vision loop stopped: {self.error}" if self.error else "Vision loop stopped")


def wait_for_settled_droplets(
    vision: VisionLoop,
    count: int,
    radius: float,
    to_units: Callable[[tuple[float, float]], tuple[float, float]],
    max_frames: int = 90,
) -> list[Detection] | None:
    history: dict[int, deque] = {}
    index = vision.latest().index
    for _ in range(max_frames):
        frame = vision.wait_next(index)
        index = frame.index
        droplets = frame.droplets
        if len(droplets) != count:
            history.clear()
            continue
        ids = {det.track_id for det in droplets}
        for track_id in list(history):
            if track_id not in ids:
                del history[track_id]
        for det in droplets:
            history.setdefault(det.track_id, deque(maxlen=SETTLE_WINDOW)).append(to_units(det.centroid_px))
        if all(len(h) == SETTLE_WINDOW and is_settled(h, radius) for h in history.values()):
            return droplets
    return None
