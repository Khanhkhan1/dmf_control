from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from pathlib import Path

import cv2
import webview
from serial.tools import list_ports

from dmf_control.calibration import build_proximity, droplet_volume_ul, estimate_mm_per_px
from dmf_control.config import (
    CORNER_IDS,
    MAX_DROPLETS,
    MODEL_PATH,
    ROOT,
    build_calibration,
    load_adjacency,
    load_chip_profile,
    load_pixel_calibration,
    order_detections_by_pads,
    parse_pad_pairs,
    save_pixel_calibration,
)
from dmf_control.detector import MASK_THRESHOLD, MAX_ZOOM, CameraSource, open_camera, zoom_window
from dmf_control.engine import Engine
from dmf_control.serial_link import SerialLink
from dmf_control.state_machine import StateMachine
from dmf_control.tracking import SETTLE_RADIUS_FRACTION, VisionLoop, wait_for_settled_droplets

PREVIEW_W, PREVIEW_H = 1008, 576
HTML_PATH = ROOT / "web" / "index.html"
START_HOLD_S = 1.0
SEQM_MAX_STEPS = 32
CYCLE_MODES = ("pairs", "custom", "all")


def list_serial_options() -> list[dict[str, str]]:
    options = []
    for port in list_ports.comports():
        label = port.device
        if port.description and port.description != "n/a":
            label = f"{port.device} - {port.description}"
        options.append({"value": port.device, "label": label})
    return options


def list_camera_options(max_index: int = 6) -> list[dict[str, int | str]]:
    options = []
    for index in range(max_index):
        cap = open_camera(index)
        try:
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    options.append({"value": index, "label": f"Camera {index}"})
        finally:
            cap.release()
    if not options:
        options.append({"value": 0, "label": "Camera 0"})
    return options


class DMFController:
    def __init__(self, model_path: Path) -> None:
        self.window: webview.Window | None = None
        self._closed = False
        self._log_buffer: list[tuple[str, str]] = []
        self._running = False
        self._abort_event = threading.Event()
        self._state_machine: StateMachine | None = None
        self._engine: Engine | None = None
        self._model_path = model_path
        self._selected_port: str | None = None
        self._selected_camera = 0
        self._show_pad_overlay = False
        self._show_volume = False
        self._glass = False
        self._calibrating_pads = False
        self._calibration_points: list[tuple[float, float]] = []
        self._last_preview_scale = 1.0
        saved = load_pixel_calibration()
        self._pixel_points = saved["pixel_points"]
        self._calibrated_size = tuple(saved["frame_size"] or ())
        self._rotate_180 = saved["rotate_180"]
        self._zoom = saved["zoom"]
        self._frame_size_checked = False
        self._manual_electrodes: list[int] = []

        self.profile = load_chip_profile()
        self.electrodes = {e["id"]: (e["x_mm"], e["y_mm"]) for e in self.profile["electrodes"]}
        self.adjacency = load_adjacency(self.profile)
        self.proximity = build_proximity(
            self.electrodes, self.profile["pitch_mm"], self.profile["large_electrode_ids"]
        )
        self.calibration = build_calibration(self.electrodes, self._pixel_points) if self._pixel_points else None
        volume_config = self.profile["droplet_volume_calibration"]
        self._plate_gap_mm = volume_config["plate_gap_um"] / 1000
        self._electrode_pitch_mm = volume_config["electrode_pitch_mm"]
        self.mm_per_px: float | None = None
        self._update_mm_per_px()

        self.serial: SerialLink | None = None
        self.vision_source: CameraSource | None = None
        self.vision_loop: VisionLoop | None = None
        self.serial_ok = False
        self.vision_ok = False

    def on_ready(self) -> None:
        for message, level in self._log_buffer:
            self._push_log(message, level)
        self._log_buffer.clear()
        self._eval(
            f"setHardwareOptions({json.dumps(self.get_hardware_options())}, "
            f"{json.dumps(self._selected_port)}, {json.dumps(self._selected_camera)})"
        )
        self._eval(f"setAppInfo({json.dumps(self._app_info())})")
        self._eval(f"setStatus({json.dumps(self.serial_ok)}, {json.dumps(self.vision_ok)})")
        self._log("Select a serial port and camera, then click Connect.")
        threading.Thread(target=self._poll_preview_loop, daemon=True).start()

    def _app_info(self) -> dict[str, object]:
        return {
            "port": self._selected_port,
            "camera": self._selected_camera,
            "checkpoint": self._model_path.name,
            "threshold": MASK_THRESHOLD,
            "sensingElectrode": self.profile["sensing_electrode_id"],
            "overlapMs": self.profile["overlap_ms"],
            "voltage": self.profile.get("voltage_v"),
            "electrodes": len(self.electrodes),
            "calibrated": self.calibration is not None,
            "rotate180": self._rotate_180,
            "zoom": self._zoom,
            "maxZoom": MAX_ZOOM,
        }

    def get_hardware_options(self) -> dict[str, list]:
        ports = list_serial_options()
        cameras = list_camera_options()

        if self._selected_port and all(port["value"] != self._selected_port for port in ports):
            ports.append({"value": self._selected_port, "label": f"{self._selected_port} (selected)"})

        if all(int(camera["value"]) != int(self._selected_camera) for camera in cameras):
            cameras.append({"value": self._selected_camera, "label": f"Camera {self._selected_camera} (selected)"})

        return {"ports": ports, "cameras": cameras}

    def _eval(self, script: str) -> None:
        if self.window is not None and not self._closed:
            self.window.evaluate_js(script)

    def _push_log(self, message: str, level: str) -> None:
        self._eval(f"appendLog({json.dumps(message)}, {json.dumps(level)})")

    def _log(self, message: str, level: str = "info") -> None:
        if self.window is None:
            self._log_buffer.append((message, level))
        else:
            self._push_log(message, level)

    def _step(self, message: str) -> None:
        self._eval(f"setPhase({json.dumps(message)})")
        self._log(message)

    def _poll_preview_loop(self) -> None:
        reported_error = None
        while not self._closed:
            vision_loop = self.vision_loop
            if vision_loop is not None:
                if vision_loop.error is not None and vision_loop.error is not reported_error:
                    reported_error = vision_loop.error
                    self.vision_ok = False
                    self._eval(f"setStatus({json.dumps(self.serial_ok)}, false)")
                    self._log(f"Camera/model error: {vision_loop.error}", "error")
                snapshot = vision_loop.latest()
                if snapshot.frame is not None:
                    if not self._frame_size_checked:
                        self._check_calibration_frame_size()
                    self._push_preview(snapshot.frame, snapshot.detections)
            time.sleep(0.2)

    def _check_calibration_frame_size(self) -> None:
        self._frame_size_checked = True
        full_size = self.vision_source.full_size if self.vision_source is not None else None
        if self.calibration is None or full_size is None or full_size == self._calibrated_size:
            return
        old_w, old_h = self._calibrated_size
        self.calibration = None
        self._show_pad_overlay = False
        self._update_mm_per_px()
        self._zoom = 1.0
        self.vision_source.zoom = 1.0
        self._eval(f"setAppInfo({json.dumps(self._app_info())})")
        self._eval("setOverlay(false)")
        self._log(
            f"The camera image is {full_size[0]}x{full_size[1]} but the pads were calibrated on a "
            f"{old_w}x{old_h} image: recalibrate the pads.",
            "warn",
        )

    def _filter_pad_detections(self, detections) -> list:
        if self.calibration is None:
            return []
        return [detection for detection in detections if self._detection_electrode(detection) is not None]

    def _update_mm_per_px(self) -> None:
        self.mm_per_px = (
            estimate_mm_per_px(self.calibration, self.electrodes, self.adjacency, self._electrode_pitch_mm)
            if self.calibration is not None
            else None
        )

    def _volumes_ul(self, detections) -> list[float] | None:
        if self.mm_per_px is None or not detections:
            return None
        return [droplet_volume_ul(det.area_px, self.mm_per_px, self._plate_gap_mm) for det in detections]

    def _log_volumes(self, detections) -> None:
        if not self._show_volume:
            return
        volumes = self._volumes_ul(detections)
        if volumes is not None:
            self._log("Droplet volume: " + ", ".join(f"{v:.2f} µL" for v in volumes))

    def _detection_electrode(self, detection) -> int | None:
        if self.calibration is None:
            return None
        return self.calibration.pixel_to_electrode(
            detection.centroid_px,
            self.electrodes,
            self.profile["pad_assign_threshold_mm"],
        )

    def _push_preview(self, frame_bgr, detections) -> None:
        h, w = frame_bgr.shape[:2]
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        self._last_preview_scale = scale
        frame = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if self._show_pad_overlay and self.calibration is not None:
            self._draw_pad_overlay(frame, scale)
        if self._calibrating_pads:
            self._draw_calibration_points(frame, scale)
        engine = self._engine
        if engine is not None:
            self._draw_planned_moves(frame, scale, *engine.planned_moves())
        volumes = (self._volumes_ul(detections) if self._show_volume else None) or [None] * len(detections)
        droplet_of_track = {t: d for d, t in engine.droplet_tracks().items()} if engine is not None else {}
        for det, volume in zip(detections, volumes):
            x, y = det.centroid_px[0] * scale, det.centroid_px[1] * scale
            cv2.circle(frame, (int(x), int(y)), 8, (0, 255, 0), 2)
            if det.track_id is not None:
                org = (int(x) + 12, int(y) + 24)
                droplet_id = droplet_of_track.get(det.track_id)
                label = f"D{droplet_id}" if droplet_id is not None else f"#{det.track_id}"
                cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 210, 255), 2, cv2.LINE_AA)
            if volume is not None and det.track_id is not None:
                org = (int(x) + 12, int(y) - 12)
                text = f"{volume:.2f} uL"
                cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            return
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
        detection_payload = [
            {
                "x": round(det.centroid_px[0], 1),
                "y": round(det.centroid_px[1], 1),
                "area": round(det.area_px, 1),
                "confidence": round(det.confidence, 2),
            }
            for det in detections
        ]
        self._eval(f"updatePreview({json.dumps(data_uri)}, {json.dumps(detection_payload)})")

    def _draw_pad_overlay(self, frame, scale: float) -> None:
        for electrode_id, point in self.electrodes.items():
            try:
                x, y = self.calibration.physical_to_pixel(point)
            except Exception:
                continue
            center = (int(round(x * scale)), int(round(y * scale)))
            cv2.circle(frame, center, 9, (255, 191, 0), 1)
            cv2.circle(frame, center, 2, (255, 255, 255), -1)
            cv2.putText(
                frame,
                str(electrode_id),
                (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    def _draw_planned_moves(
        self, frame, scale: float, targets: dict[int, int], paths: dict[int, list[int]]
    ) -> None:
        color = (255, 0, 255)

        def pixel(pad: int) -> tuple[int, int]:
            x, y = self.calibration.physical_to_pixel(self.electrodes[pad])
            return int(round(x * scale)), int(round(y * scale))

        for path in paths.values():
            points = [pixel(pad) for pad in path]
            for a, b in zip(points, points[1:]):
                cv2.line(frame, a, b, color, 2, cv2.LINE_AA)
        shared = list(targets.values())
        for pad in set(shared):
            if shared.count(pad) > 1:
                role = "merge"
            elif pad == self.profile["sensing_electrode_id"]:
                role = "sensor"
            else:
                role = "target"
            center = pixel(pad)
            cv2.circle(frame, center, 16, color, 2, cv2.LINE_AA)
            org = (center[0] + 18, center[1] + 5)
            cv2.putText(frame, f"E{pad} {role}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, f"E{pad} {role}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    def _draw_calibration_points(self, frame, scale: float) -> None:
        for index, (x, y) in enumerate(self._calibration_points):
            center = (int(round(x * scale)), int(round(y * scale)))
            cv2.circle(frame, center, 10, (0, 210, 255), 2)
            cv2.circle(frame, center, 3, (0, 210, 255), -1)
            cv2.putText(
                frame,
                f"E{CORNER_IDS[index]}",
                (center[0] + 8, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 210, 255),
                1,
                cv2.LINE_AA,
            )

    def _detect_stable(self, required_count: int) -> list | None:
        radius = SETTLE_RADIUS_FRACTION * self.profile["pad_assign_threshold_mm"]
        return wait_for_settled_droplets(self.vision_loop, required_count, radius, self.calibration.pixel_to_physical)

    def _close_connections(self) -> None:
        if self.serial is not None:
            try:
                self.serial.all_off()
                self.serial.set_led(False)
                self.serial.close()
            except Exception as exc:
                self._log(f"Error closing the old serial port: {exc}", "error")
        if self.vision_loop is not None:
            self.vision_loop.stop()
            self.vision_loop = None
        if self.vision_source is not None:
            try:
                self.vision_source.close()
            except Exception as exc:
                self._log(f"Error closing the old camera/model: {exc}", "error")
        self.serial = None
        self.vision_source = None
        self.serial_ok = False
        self.vision_ok = False
        self._manual_electrodes = []

    def connect_hardware(self, port: str, camera: int) -> dict[str, bool | str]:
        if self._running:
            self._log("Cannot change the connection while a cycle is running.", "warn")
            return {"ok": False}
        if not port:
            self._log("Select a serial port first.", "warn")
            return {"ok": False}

        self._abort_event.set()
        self._close_connections()
        self._abort_event.clear()
        self._selected_port = port
        self._selected_camera = int(camera)
        self._log(f"Connecting to {port}, camera {camera}...")

        try:
            self.serial = SerialLink(port)
            self.serial_ok = True
        except Exception as exc:
            self.serial_ok = False
            self._log(f"Could not open the serial port: {exc}", "error")

        try:
            self.vision_source = CameraSource(
                self._model_path, self._selected_camera, rotate_180=self._rotate_180, zoom=self._zoom
            )
            self.vision_loop = VisionLoop(self.vision_source, detection_filter=self._filter_pad_detections)
            self._frame_size_checked = False
            self.vision_loop.start()
            self.vision_ok = True
        except Exception as exc:
            self.vision_ok = False
            self._log(f"Could not open the camera/model: {exc}", "error")

        self._eval(f"setAppInfo({json.dumps(self._app_info())})")
        self._eval(f"setStatus({json.dumps(self.serial_ok)}, {json.dumps(self.vision_ok)})")

        if self.serial_ok and self.vision_ok:
            self._log("Connected.", "ok")
            if self.calibration is None:
                self._log("Pads are not calibrated yet: click Calibrate pads, then the 4 corner pads on the image.", "warn")
            return {"ok": True}
        self._log("Connection incomplete, see the errors above.", "warn")
        return {"ok": False}

    def set_pad_overlay(self, enabled: bool) -> dict[str, bool]:
        if enabled and self.calibration is None:
            self._log("Pads are not calibrated yet, so the pad grid cannot be drawn.", "warn")
            return {"enabled": False}
        self._show_pad_overlay = bool(enabled)
        return {"enabled": self._show_pad_overlay}

    def set_rotate_180(self, enabled: bool) -> dict[str, bool]:
        enabled = bool(enabled)
        if enabled == self._rotate_180:
            return {"enabled": enabled}
        if self._running or self._calibrating_pads:
            self._log("Cannot rotate the camera while a cycle or pad calibration is running.", "warn")
            return {"enabled": self._rotate_180}
        if self.calibration is not None:
            frame = self.vision_loop.latest().frame if self.vision_loop is not None else None
            if frame is None:
                self._log("Connect the camera first: the pad calibration is rotated together with the image.", "warn")
                return {"enabled": self._rotate_180}
            h, w = frame.shape[:2]
            points = [(w - 1 - x, h - 1 - y) for x, y in self._pixel_points]
            try:
                self._save_calibration(points, enabled, self._zoom)
            except OSError as exc:
                self._log(f"Could not save the rotated pad calibration: {exc}", "error")
                return {"enabled": self._rotate_180}
            self.calibration = build_calibration(self.electrodes, points)
            self._update_mm_per_px()
        self._rotate_180 = enabled
        if self.vision_source is not None:
            self.vision_source.rotate_180 = enabled
        self._log(
            ("Camera rotated 180°: detection, tracking and pads now use the rotated image." if enabled
             else "Camera back to its normal orientation.")
            + (" Pad calibration rotated with it." if self.calibration is not None else "")
        )
        return {"enabled": enabled}

    def set_zoom(self, zoom: float) -> dict[str, float]:
        zoom = round(min(max(float(zoom), 1.0), MAX_ZOOM), 2)
        if zoom == self._zoom:
            return {"zoom": zoom}
        if self._running or self._calibrating_pads:
            self._log("Cannot change the zoom while a cycle or pad calibration is running.", "warn")
            return {"zoom": self._zoom}
        if self.calibration is not None:
            full_size = self.vision_source.full_size if self.vision_source is not None else None
            if full_size is None:
                self._log("Connect the camera first: the pad calibration is moved together with the zoom.", "warn")
                return {"zoom": self._zoom}
            old = zoom_window(*full_size, self._zoom)
            new = zoom_window(*full_size, zoom)

            def move(point: tuple[float, float]) -> tuple[float, float]:
                x, y = point
                if self._rotate_180:
                    x, y = old[2] - 1 - x, old[3] - 1 - y
                x, y = x + old[0] - new[0], y + old[1] - new[1]
                if self._rotate_180:
                    x, y = new[2] - 1 - x, new[3] - 1 - y
                return x, y

            points = [move(point) for point in self._pixel_points]
            try:
                self._save_calibration(points, self._rotate_180, zoom)
            except OSError as exc:
                self._log(f"Could not save the zoomed pad calibration: {exc}", "error")
                return {"zoom": self._zoom}
            self.calibration = build_calibration(self.electrodes, points)
            self._update_mm_per_px()
            outside = 0
            for point in self.electrodes.values():
                x, y = self.calibration.physical_to_pixel(point)
                if not (0 <= x < new[2] and 0 <= y < new[3]):
                    outside += 1
            if outside:
                self._log(f"{outside} pads are outside the zoomed image; droplets on them cannot be seen.", "warn")
        self._zoom = zoom
        if self.vision_source is not None:
            self.vision_source.zoom = zoom
        self._log(
            f"Zoom {zoom:.1f}x: the model input is taken from the centre of the image."
            + (" Pad calibration moved with it." if self.calibration is not None else "")
        )
        return {"zoom": zoom}

    def set_glass_mode(self, enabled: bool) -> dict[str, bool]:
        if self._running:
            self._log("Cannot change glass mode while a cycle is running.", "warn")
            return {"enabled": self._glass, "volume": self._show_volume}
        self._glass = bool(enabled)
        if not self._glass:
            self._show_volume = False
        self._log(
            "Glass chip ON: volume display available, merges are also checked by droplet area." if self._glass
            else "Glass chip OFF: no volume display, merges are not checked by droplet area."
        )
        return {"enabled": self._glass, "volume": self._show_volume}

    def set_volume_display(self, enabled: bool) -> dict[str, bool]:
        if enabled and not self._glass:
            self._log("Volume display needs glass chip mode.", "warn")
            return {"enabled": False}
        if enabled and self.mm_per_px is None:
            self._log("Pads are not calibrated yet, so the volume cannot be computed.", "warn")
            return {"enabled": False}
        self._show_volume = bool(enabled)
        return {"enabled": self._show_volume}

    def _save_calibration(self, points, rotate_180: bool, zoom: float) -> None:
        save_pixel_calibration(points, self.vision_source.full_size, rotate_180, zoom)
        self._pixel_points = points
        self._calibrated_size = self.vision_source.full_size

    def start_pad_calibration(self) -> dict[str, object]:
        if self._running:
            self._log("Cannot calibrate pads while a cycle is running.", "warn")
            return {"ok": False}
        if self.vision_source is None or not self.vision_ok:
            self._log("Connect the camera and model before calibrating pads.", "warn")
            return {"ok": False}

        self._calibrating_pads = True
        self._calibration_points = []
        self._show_pad_overlay = False
        self._log(
            "Pad calibration: click the centre of pads "
            + ", ".join(f"E{eid}" for eid in CORNER_IDS)
            + " on the camera image, in that order."
        )
        return {"ok": True, "cornerIds": CORNER_IDS, "nextIndex": 0, "overlayEnabled": False}

    def cancel_pad_calibration(self) -> dict[str, object]:
        self._calibrating_pads = False
        self._calibration_points = []
        self._log("Pad calibration cancelled.")
        return {"ok": True}

    def add_pad_calibration_point(self, preview_x: float, preview_y: float) -> dict[str, object]:
        if not self._calibrating_pads:
            self._log("Pad calibration is not active.", "warn")
            return {"ok": False, "calibrating": False}
        if self._last_preview_scale <= 0:
            self._log("No valid camera image yet.", "warn")
            return {"ok": False, "calibrating": True, "nextIndex": len(self._calibration_points)}

        point = (float(preview_x) / self._last_preview_scale, float(preview_y) / self._last_preview_scale)
        self._calibration_points.append(point)
        clicked_id = CORNER_IDS[len(self._calibration_points) - 1]
        self._log(f"Recorded E{clicked_id} at ({point[0]:.1f}, {point[1]:.1f}).")

        if len(self._calibration_points) < len(CORNER_IDS):
            return {"ok": True, "calibrating": True, "done": False, "nextIndex": len(self._calibration_points)}

        self._calibrating_pads = False
        points, self._calibration_points = self._calibration_points, []
        try:
            self._save_calibration(points, self._rotate_180, self._zoom)
            self.calibration = build_calibration(self.electrodes, points)
            self._update_mm_per_px()
        except Exception as exc:
            self._log(f"Could not save the pad calibration: {exc}", "error")
            return {"ok": False, "calibrating": False}

        self._show_pad_overlay = True
        self._log("Pad calibration saved.", "ok")
        return {"ok": True, "calibrating": False, "done": True, "overlayEnabled": True}

    def _parse_electrode_codes(self, text: str, unique: bool = True) -> list[int]:
        tokens = text.replace(";", ",").replace(" ", ",").split(",")
        codes: list[int] = []
        for token in tokens:
            if not token:
                continue
            if not token.isdigit():
                raise ValueError(f"'{token}' is not an electrode number.")
            code = int(token)
            if code not in self.electrodes:
                raise ValueError(f"Electrode {code} does not exist in chip_profile.")
            if not unique or code not in codes:
                codes.append(code)
        if not codes:
            raise ValueError("Enter at least one electrode number.")
        return codes

    def _manual_blocked(self) -> bool:
        if self._running:
            self._log("Manual control is disabled while a cycle is running.", "warn")
            return True
        if self.serial is None or not self.serial_ok:
            self._log("The serial port is not connected.", "warn")
            return True
        return False

    def manual_electrodes(self, text: str) -> dict[str, object]:
        if self._manual_blocked():
            return {"ok": False}
        try:
            codes = self._parse_electrode_codes(text)
            self.serial.send_electrodes(codes)
        except Exception as exc:
            self._log(f"Could not switch electrodes on: {exc}", "error")
            return {"ok": False}

        self._manual_electrodes = codes
        self._log("Electrodes on: " + ", ".join(f"E{code}" for code in codes))
        return {"ok": True, "codes": codes}

    def manual_all_off(self) -> dict[str, object]:
        if self._manual_blocked():
            return {"ok": False}
        try:
            self.serial.all_off()
        except Exception as exc:
            self._log(f"Could not switch electrodes off: {exc}", "error")
            return {"ok": False}

        self._manual_electrodes = []
        self._log("All electrodes off.")
        return {"ok": True, "codes": []}

    def run_codeping_sequence(self, text: str) -> dict[str, object]:
        if self._manual_blocked():
            return {"ok": False}
        try:
            paths = [self._parse_electrode_codes(part, unique=False) for part in text.split(";") if part.strip()]
            if not paths:
                raise ValueError("Enter at least one electrode number.")
            if len(paths) == 1:
                self.serial.run_sequence(paths[0])
                command = "SEQ:" + ",".join(str(code) for code in paths[0])
            else:
                if len(paths) > MAX_DROPLETS:
                    raise ValueError(f"SEQM moves at most {MAX_DROPLETS} droplets.")
                if any(len(path) > SEQM_MAX_STEPS for path in paths):
                    raise ValueError(f"SEQM takes at most {SEQM_MAX_STEPS} pads per droplet.")
                self.serial.run_multi_sequence(paths)
                command = "SEQM:" + ";".join(",".join(str(code) for code in path) for path in paths)
        except Exception as exc:
            self._log(f"Could not send the sequence: {exc}", "error")
            return {"ok": False}

        self._manual_electrodes = []
        seconds = 3 * len(paths[0]) if len(paths) == 1 else max(len(path) for path in paths)
        self._log(f"Sent {command} (about {seconds} s, then all electrodes off).")
        return {"ok": True, "codes": []}

    def on_start(self, droplet_count: int, mode: str, pairs_text: str = "", led: bool = True) -> None:
        if self._running:
            self._log("A cycle is already running.", "warn")
            return
        if self.serial is None or self.vision_loop is None or not self.vision_ok:
            self._log("Connect the serial port and camera/model first.", "warn")
            self._eval("setRunState(false)")
            return
        if self.calibration is None:
            self._log("Pads are not calibrated yet.", "warn")
            self._eval("setRunState(false)")
            return
        pad_pairs = None
        if mode == "custom":
            try:
                pad_pairs = parse_pad_pairs(pairs_text, self.electrodes)
            except ValueError as exc:
                self._log(str(exc), "warn")
                self._eval("setRunState(false)")
                return
            droplet_count = 2 * len(pad_pairs)
        if mode not in CYCLE_MODES or not 2 <= droplet_count <= MAX_DROPLETS:
            self._log(f"Droplet count must be from 2 to {MAX_DROPLETS}.", "warn")
            self._eval("setRunState(false)")
            return
        if mode == "pairs" and droplet_count % 2:
            self._log("Closest pairs mode needs an even number of droplets.", "warn")
            self._eval("setRunState(false)")
            return
        if self._manual_electrodes:
            held = ", ".join(f"E{code}" for code in self._manual_electrodes)
            self._log(f"Manual electrodes {held} are still on; keeping them (no new E: command).")
        self._running = True
        self._abort_event.clear()
        self._eval("setRunState(true)")
        threading.Thread(target=self._run_cycle, args=(droplet_count, mode, pad_pairs, led), daemon=True).start()

    def _run_cycle(
        self, droplet_count: int, mode: str, pad_pairs: list[tuple[int, int]] | None = None, led: bool = True
    ) -> None:
        outcome, summary = "failed", "Cycle ended unexpectedly."
        try:
            self._step("Detecting droplets...")
            detections = self._detect_stable(required_count=droplet_count)
            if detections is None:
                if self._abort_event.is_set():
                    outcome, summary = "stopped", "Stopped by emergency stop."
                else:
                    summary = f"Did not find {droplet_count} droplets standing still on the chip."
                self._log(summary, "error")
                return
            if pad_pairs is not None:
                detections = order_detections_by_pads(
                    detections, [pad for pair in pad_pairs for pad in pair], self._detection_electrode
                )
            droplet_ids = list(range(1, droplet_count + 1))

            engine = Engine(
                serial=self.serial,
                calibration=self.calibration,
                electrodes=self.electrodes,
                adjacency=self.adjacency,
                proximity=self.proximity,
                pad_threshold_mm=self.profile["pad_assign_threshold_mm"],
                overlap_ms=self.profile["overlap_ms"],
                vision=self.vision_loop,
                abort=self._abort_event,
                on_trace=lambda message: self._log(message, "trace"),
                area_check=self._glass,
                step_dwell_ms=self.profile["glass_step_dwell_ms" if self._glass else "open_step_dwell_ms"],
                on_reroute=lambda message: self._log(message, "warn"),
            )
            self._engine = engine
            for droplet_id, detection in zip(droplet_ids, detections):
                engine.seed_position(droplet_id, detection)
            self._log_volumes(detections)

            if self._manual_electrodes:
                self._log(f"Holding the starting electrodes for {START_HOLD_S:.1f} s before driving.")
                time.sleep(START_HOLD_S)

            self._state_machine = StateMachine(
                engine,
                self.serial,
                self.profile["sensing_electrode_id"],
                self.profile["large_electrode_ids"],
                abort=self._abort_event,
            )

            if pad_pairs is not None:
                mode_label = "chosen pairs " + ", ".join(
                    f"{2 * i + 1}+{2 * i + 2} (E{a}+E{b})" for i, (a, b) in enumerate(pad_pairs)
                )
            else:
                mode_label = "closest pairs" if mode == "pairs" else "all at once"
            led_label = "" if led else " No LED reading: merged droplets go back to their start pads."
            self._log(f"Found {droplet_count} droplets. Merge mode: {mode_label}.{led_label}")
            def on_step(message: str) -> None:
                self._step(message)
                self._log_volumes(self.vision_loop.latest().droplets)

            luxes: list[float | None] = []
            labels: list[str] = []

            def on_lux(group: list[int], lux: float | None) -> None:
                luxes.append(lux)
                labels.append("All" if mode == "all" else "+".join(f"D{d}" for d in group))
                self._log(f"Lux {labels[-1]}: {'n/a' if lux is None else f'{lux:.2f}'}")
                self._eval(f"setLux({json.dumps(luxes)}, {json.dumps(labels)})")

            if pad_pairs is not None:
                pairs = [(2 * i + 1, 2 * i + 2) for i in range(len(pad_pairs))]
                self._state_machine.run_merge_pairs(
                    droplet_ids, on_step=on_step, pairs=pairs, on_lux=on_lux, sense=led
                )
            elif mode == "pairs":
                self._state_machine.run_merge_pairs(droplet_ids, on_step=on_step, on_lux=on_lux, sense=led)
            else:
                self._state_machine.run_merge_all(droplet_ids, on_step=on_step, on_lux=on_lux, sense=led)
            self._state_machine.emergency_reset()
            lux_text = ", ".join(
                f"{label} {'n/a' if lux is None else f'{lux:.2f}'}" for label, lux in zip(labels, luxes)
            )
            outcome = "done"
            summary = f"Cycle finished. Lux: {lux_text}" if led else "Cycle finished (no LED reading)."
            self._log(summary, "ok")
        except Exception as exc:
            if self._abort_event.is_set():
                outcome, summary = "stopped", "Stopped by emergency stop."
            else:
                summary = f"Cycle failed: {exc}"
            self._log(summary, "error")
            if self.serial is not None:
                try:
                    self.serial.all_off()
                    self.serial.set_led(False)
                except Exception as off_exc:
                    self._log(f"Could not switch electrodes off: {off_exc}", "error")
        finally:
            self._running = False
            self._state_machine = None
            self._engine = None
            self._eval(f"endCycle({json.dumps(outcome)}, {json.dumps(summary)})")

    def on_emergency_stop(self) -> None:
        self._abort_event.set()
        if self._state_machine is not None:
            self._state_machine.emergency_reset()
        elif self.serial is not None:
            self.serial.all_off()
            self.serial.set_led(False)
        self._manual_electrodes = []
        self._eval("setManualActive([])")
        self._log(
            "EMERGENCY STOP: electrodes and LED off." if self.serial is not None
            else "EMERGENCY STOP pressed (no serial connection).",
            "error",
        )

    def on_close(self) -> None:
        self._closed = True
        self._abort_event.set()
        self._close_connections()


class Api:
    def __init__(self, controller: DMFController) -> None:
        self._controller = controller

    def start(self, droplet_count: int, mode: str, pairs: str = "", led: bool = True) -> None:
        self._controller.on_start(int(droplet_count), str(mode), str(pairs), bool(led))

    def refresh_hardware_options(self) -> dict[str, list]:
        return self._controller.get_hardware_options()

    def connect(self, port: str, camera: int) -> dict[str, bool | str]:
        return self._controller.connect_hardware(port, int(camera))

    def set_pad_overlay(self, enabled: bool) -> dict[str, bool | str]:
        return self._controller.set_pad_overlay(bool(enabled))

    def set_rotate_180(self, enabled: bool) -> dict[str, bool | str]:
        return self._controller.set_rotate_180(bool(enabled))

    def set_zoom(self, zoom: float) -> dict[str, float]:
        return self._controller.set_zoom(float(zoom))

    def set_glass_mode(self, enabled: bool) -> dict[str, bool | str]:
        return self._controller.set_glass_mode(bool(enabled))

    def set_volume_display(self, enabled: bool) -> dict[str, bool | str]:
        return self._controller.set_volume_display(bool(enabled))

    def start_pad_calibration(self) -> dict[str, object]:
        return self._controller.start_pad_calibration()

    def cancel_pad_calibration(self) -> dict[str, object]:
        return self._controller.cancel_pad_calibration()

    def add_pad_calibration_point(self, x: float, y: float) -> dict[str, object]:
        return self._controller.add_pad_calibration_point(float(x), float(y))

    def manual_electrodes(self, text: str) -> dict[str, object]:
        return self._controller.manual_electrodes(text)

    def manual_all_off(self) -> dict[str, object]:
        return self._controller.manual_all_off()

    def run_codeping_sequence(self, text: str) -> dict[str, object]:
        return self._controller.run_codeping_sequence(text)

    def emergency_stop(self) -> None:
        self._controller.on_emergency_stop()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    controller = DMFController(args.model)
    window = webview.create_window(
        "DMF Control",
        html=HTML_PATH.read_text(encoding="utf-8"),
        js_api=Api(controller),
        width=1180,
        height=780,
        min_size=(960, 640),
    )
    controller.window = window
    window.events.closed += controller.on_close
    webview.start(controller.on_ready)


if __name__ == "__main__":
    main()
