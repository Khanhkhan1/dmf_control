import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from dmf_control.config import MODEL_PATH
from dmf_control.detector import DropletDetector
from dmf_control.tracking import DropletTracker

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
VIDEO_TYPES = (".mp4", ".mov", ".avi", ".mkv")


def choose_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select an image or video", filetypes=[("Images, videos", " ".join("*" + t for t in IMAGE_TYPES + VIDEO_TYPES))]
    )
    root.destroy()
    return path


def draw(frame, detections):
    scale = max(0.5, frame.shape[1] / 1400)
    thickness = max(1, round(scale * 2))
    cv2.drawContours(frame, [d.contour for d in detections], -1, (0, 255, 0), thickness, cv2.LINE_AA)
    for d in detections:
        label = f"{d.confidence:.2f}" if d.track_id is None else f"#{d.track_id} {d.confidence:.2f}"
        org = (int(d.centroid_px[0] + 12 * scale), int(d.centroid_px[1] + 24 * scale))
        cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 210, 255), thickness, cv2.LINE_AA)
    return frame


def predict_image(detector, path, output):
    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    detections = detector.detect(frame)
    cv2.imencode(".png", draw(frame, detections))[1].tofile(output)
    print(f"{len(detections)} droplets")


def predict_video(detector, path, output):
    cap, tracker, writer, count = cv2.VideoCapture(str(path)), DropletTracker(), None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        writer.write(draw(frame, tracker.update(detector.detect(frame))))
        count += 1
        print(f"\rFrame {count}", end="", flush=True)
    cap.release()
    if writer is None:
        raise SystemExit("Could not read the video.")
    writer.release()
    print()


def open_file(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=False)


def main():
    selected = sys.argv[1] if len(sys.argv) > 1 else choose_file()
    if not selected:
        return
    path = Path(selected)
    is_video = path.suffix.lower() in VIDEO_TYPES
    output = path.with_name(path.stem + "_result" + (".mp4" if is_video else ".png"))
    (predict_video if is_video else predict_image)(DropletDetector(MODEL_PATH), path, output)
    print(f"Saved: {output}")
    open_file(output)


if __name__ == "__main__":
    main()
