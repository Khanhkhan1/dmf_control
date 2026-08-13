import sys

import cv2

REQUEST_W, REQUEST_H = 1280, 720
TARGET_RATIO = 448 / 256


def crop_to_reference_ratio(frame):
    h, w = frame.shape[:2]
    current_ratio = w / h
    if current_ratio > TARGET_RATIO:
        new_w = int(h * TARGET_RATIO)
        x0 = (w - new_w) // 2
        return frame[:, x0 : x0 + new_w]
    else:
        new_h = int(w / TARGET_RATIO)
        y0 = (h - new_h) // 2
        return frame[y0 : y0 + new_h, :]


def capture_reference_frame(camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_H)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError("Could not read frame from camera")
    return crop_to_reference_ratio(frame)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 capture_reference_frame.py <output_path.jpg> [camera_index]")
        sys.exit(1)
    out_path = sys.argv[1]
    cam_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    frame = capture_reference_frame(cam_index)
    cv2.imwrite(out_path, frame)
    print(f"Saved {out_path}: {frame.shape[1]}x{frame.shape[0]}")
