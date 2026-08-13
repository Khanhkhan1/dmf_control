from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from dmf_control.comm.serial_link import SerialLink
from dmf_control.control.state_machine import StateMachine
from dmf_control.sequencer.engine import Engine
from dmf_control.vision.calibration import Calibration, build_adjacency
from dmf_control.vision.capture_reference_frame import (
    REQUEST_H,
    REQUEST_W,
    crop_to_reference_ratio,
)
from dmf_control.vision.inference import ModelVisionSource

CHIP_PROFILE_PATH = Path(__file__).parent / "config" / "chip_profile.json"
PIXEL_CALIBRATION_PATH = Path(__file__).parent / "config" / "pixel_calibration.json"
CORNER_IDS = [63, 64, 27, 8]


def load_chip_profile() -> dict:
    return json.loads(CHIP_PROFILE_PATH.read_text())


def load_pixel_points() -> list[tuple[float, float]] | None:
    if not PIXEL_CALIBRATION_PATH.exists():
        return None
    data = json.loads(PIXEL_CALIBRATION_PATH.read_text())
    return [tuple(p) for p in data["pixel_points"]]


def save_pixel_points(pixel_points: list[tuple[float, float]]) -> None:
    PIXEL_CALIBRATION_PATH.write_text(json.dumps({"pixel_points": pixel_points}))


def calibrate_pixel_points_interactive(camera_index: int) -> list[tuple[float, float]]:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index} for calibration")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_H)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError("Could not read frame from camera for calibration")
    frame = crop_to_reference_ratio(frame)

    clicked: list[tuple[float, float]] = []

    def on_click(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < len(CORNER_IDS):
            clicked.append((float(x), float(y)))

    window = "Calibration: click the 4 corner electrodes in order of id " + ", ".join(map(str, CORNER_IDS))
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_click)
    while len(clicked) < len(CORNER_IDS):
        display = frame.copy()
        for i, (x, y) in enumerate(clicked):
            cv2.circle(display, (int(x), int(y)), 5, (0, 255, 0), -1)
            cv2.putText(display, str(i + 1), (int(x) + 8, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(window, display)
        if cv2.waitKey(20) & 0xFF == 27:
            cv2.destroyWindow(window)
            raise RuntimeError("User cancelled calibration (Esc)")
    cv2.destroyWindow(window)
    save_pixel_points(clicked)
    return clicked


def build_calibration(
    electrodes: dict[int, tuple[float, float]], pixel_points: list[tuple[float, float]]
) -> Calibration:
    physical_points = [electrodes[i] for i in CORNER_IDS]
    calibration = Calibration()
    calibration.fit(pixel_points, physical_points)
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(
        description="dmf_control: load 2 droplets onto the chip -> merge -> move to sensing position -> turn on LED -> read lux."
    )
    parser.add_argument("--port", required=True, help="Arduino COM/tty port")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the exported ONNX model")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--threshold", type=float, default=0.5, help="Sigmoid threshold")
    args = parser.parse_args()

    profile = load_chip_profile()
    electrodes = {e["id"]: (e["x_mm"], e["y_mm"]) for e in profile["electrodes"]}
    adjacency = build_adjacency(electrodes, profile["pitch_mm"], tolerance_mm=15.0)

    pixel_points = load_pixel_points()
    if pixel_points is None:
        print(f"No pixel calibration yet. Click the 4 corner electrodes (id {CORNER_IDS}) in the window that appears...")
        pixel_points = calibrate_pixel_points_interactive(args.camera)
    calibration = build_calibration(electrodes, pixel_points)

    serial = SerialLink(args.port)
    vision_source = ModelVisionSource(args.checkpoint, args.camera, args.threshold)

    detections = vision_source.get_detections()
    if len(detections) != 2:
        raise RuntimeError(
            f"Need exactly 2 droplets on the chip to start, but detected {len(detections)}."
        )

    engine = Engine(
        serial=serial,
        calibration=calibration,
        electrodes=electrodes,
        adjacency=adjacency,
        pad_threshold_mm=profile["pad_assign_threshold_mm"],
        overlap_ms=profile["overlap_ms"],
        get_detections=vision_source.get_detections,
    )
    engine.seed_position(1, detections[0].centroid_px)
    engine.seed_position(2, detections[1].centroid_px)

    state_machine = StateMachine(
        engine, serial, profile["sensing_electrode_id"], profile["merge_electrode_id"]
    )

    print("Detected 2 droplets. Merging and moving to sensing position...")
    lux = state_machine.run_merge_and_sense(1, 2)
    print(f"Lux reading: {lux}")

    state_machine.emergency_reset()
    vision_source.close()
    serial.close()


if __name__ == "__main__":
    main()
