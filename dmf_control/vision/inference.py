from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from dmf_control.vision.capture_reference_frame import (
    REQUEST_H,
    REQUEST_W,
    crop_to_reference_ratio,
)
from dmf_control.vision.detection import Detection


def _extract_smooth_contours(mask_uint8: np.ndarray) -> list[np.ndarray]:
    kernel = np.ones((3, 3), np.uint8)
    smooth = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel, iterations=1)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel, iterations=1)
    smooth = cv2.GaussianBlur(smooth, (5, 5), 0)
    _, smooth = cv2.threshold(smooth, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    result = []
    for c in contours:
        eps = 0.003 * cv2.arcLength(c, True)
        result.append(cv2.approxPolyDP(c, eps, True))
    return result


class ModelVisionSource:
    def __init__(
        self,
        onnx_model_path: Path,
        camera_index: int = 0,
        threshold: float | None = None,
        min_area_px: float = 20.0,
    ) -> None:
        self._session = ort.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        metadata = self._session.get_modelmeta().custom_metadata_map
        height, width = json.loads(metadata["image_size"])
        self._image_size = (height, width)
        self._img_mean = json.loads(metadata.get("img_mean", "null"))
        self._img_std = json.loads(metadata.get("img_std", "null"))
        self._threshold = threshold if threshold is not None else json.loads(metadata.get("threshold", "0.5"))
        self._min_area_px = min_area_px
        self._cap = cv2.VideoCapture(camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {camera_index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_W)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_H)
        self.last_frame: np.ndarray | None = None
        self.last_detections: list[Detection] = []

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        height, width = self._image_size
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        image = resized.astype(np.float32) / 255.0
        if self._img_mean is not None and self._img_std is not None:
            mean = np.array(self._img_mean, dtype=np.float32)
            std = np.array(self._img_std, dtype=np.float32)
            image = (image - mean) / std
        chw = np.transpose(image, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def _predict_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        input_array = self._preprocess(frame_bgr)
        output = self._session.run([self._output_name], {self._input_name: input_array})
        logits = output[0][0, 0]
        prob = 1.0 / (1.0 + np.exp(-logits))
        mask = (prob > self._threshold).astype(np.uint8) * 255
        original_h, original_w = frame_bgr.shape[:2]
        return cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

    def get_detections(self) -> list[Detection]:
        ok, frame_bgr = self._cap.read()
        if not ok:
            return []
        frame_bgr = crop_to_reference_ratio(frame_bgr)

        mask = self._predict_mask(frame_bgr)

        detections = []
        for contour in _extract_smooth_contours(mask):
            area = cv2.contourArea(contour)
            if area < self._min_area_px:
                continue
            m = cv2.moments(contour)
            if m["m00"] == 0:
                continue
            centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
            detections.append(Detection(centroid_px=centroid, area_px=area, contour=contour, confidence=1.0))
        self.last_frame = frame_bgr
        self.last_detections = detections
        return detections

    def close(self) -> None:
        self._cap.release()
