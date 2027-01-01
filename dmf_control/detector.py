import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MASK_THRESHOLD = 0.5
MIN_AREA_PX = 20.0
MAX_ZOOM = 2.5
CAMERA_SIZE = (2048, 1536)
FRAME_RATIO = 448 / 256


@dataclass
class Detection:
    centroid_px: tuple[float, float]
    area_px: float
    contour: np.ndarray
    confidence: float
    timestamp: float = field(default_factory=time.time)
    track_id: int | None = None


def open_camera(index):
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        return cap
    return cv2.VideoCapture(index)


def crop_to_frame_ratio(frame):
    h, w = frame.shape[:2]
    if w / h > FRAME_RATIO:
        new_w = int(h * FRAME_RATIO)
        x0 = (w - new_w) // 2
        return frame[:, x0 : x0 + new_w]
    new_h = int(w / FRAME_RATIO)
    y0 = (h - new_h) // 2
    return frame[y0 : y0 + new_h, :]


def zoom_window(width, height, zoom):
    w, h = round(width / zoom), round(height / zoom)
    return (width - w) // 2, (height - h) // 2, w, h


def extract_contours(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    _, mask = cv2.threshold(cv2.GaussianBlur(mask, (5, 5), 0), 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True) for c in contours]


class DropletDetector:
    def __init__(self, model_path):
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self._session = ort.InferenceSession(str(model_path), providers=providers)
        self._height, self._width = self._session.get_inputs()[0].shape[2:]

    def probability(self, frame_bgr):
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = np.asarray(image.resize((self._width, self._height), Image.BILINEAR), dtype=np.float32) / 255.0
        image = ((image - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        logits = self._session.run(["logits"], {"image": image})[0][0, 0]
        return 1.0 / (1.0 + np.exp(-logits))

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        prob = self.probability(frame_bgr)
        mask = cv2.resize((prob > MASK_THRESHOLD).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        detections = []
        for contour in extract_contours(mask):
            area, m = cv2.contourArea(contour), cv2.moments(contour)
            if area < MIN_AREA_PX or m["m00"] == 0:
                continue
            centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
            confidence = self._confidence(contour, centroid, prob, w, h)
            detections.append(Detection(centroid, area, contour, confidence))
        return detections

    @staticmethod
    def _confidence(contour, centroid, prob, w, h):
        scale = np.array([prob.shape[1] / w, prob.shape[0] / h], dtype=np.float32)
        region = np.zeros(prob.shape, dtype=np.uint8)
        points = np.round(contour.reshape(-1, 2).astype(np.float32) * scale).astype(np.int32)
        cv2.fillPoly(region, [points], 1)
        inside = prob[region > 0]
        if inside.size:
            return float(inside.mean())
        x = min(int(centroid[0] * scale[0]), prob.shape[1] - 1)
        y = min(int(centroid[1] * scale[1]), prob.shape[0] - 1)
        return float(prob[y, x])


class CameraSource:
    def __init__(self, model_path, camera, rotate_180=False, zoom=1.0):
        self._detector = DropletDetector(model_path)
        self._cap = open_camera(camera)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
        self.rotate_180 = rotate_180
        self.zoom = zoom
        self.full_size = None
        self.last_frame = None

    def get_detections(self):
        ok, frame = self._cap.read()
        if not ok:
            self.last_frame = None
            return []
        frame = crop_to_frame_ratio(frame)
        self.full_size = (frame.shape[1], frame.shape[0])
        x, y, w, h = zoom_window(*self.full_size, self.zoom)
        frame = frame[y : y + h, x : x + w]
        if self.rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        detections = self._detector.detect(frame)
        self.last_frame = frame
        return detections

    def close(self):
        self._cap.release()
