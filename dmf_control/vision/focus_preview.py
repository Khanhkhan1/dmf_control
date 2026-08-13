import sys

import cv2

REQUEST_W, REQUEST_H = 1280, 720


def sharpness_score(frame_bgr) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def main() -> None:
    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Could not open camera index {cam_index}")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_H)

    window = "Focus - turn the focus ring until Sharpness peaks, 'q' to quit"
    best_seen = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read frame from camera.")
            break
        score = sharpness_score(frame)
        best_seen = max(best_seen, score)
        cv2.putText(
            frame, f"Sharpness: {score:.1f}  (peak seen: {best_seen:.1f})",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
        )
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
