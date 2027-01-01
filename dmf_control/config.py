import json
from pathlib import Path

from dmf_control.calibration import Calibration

ROOT = Path(__file__).resolve().parent
CHIP_PROFILE_PATH = ROOT / "config" / "chip_profile.json"
PIXEL_CALIBRATION_PATH = ROOT / "config" / "pixel_calibration.json"
MODEL_PATH = ROOT.parent / "model" / "best_efficientnet_unet.onnx"
CORNER_IDS = [63, 64, 27, 8]
MAX_DROPLETS = 8


def load_chip_profile():
    return json.loads(CHIP_PROFILE_PATH.read_text(encoding="utf-8"))


def load_adjacency(profile):
    adjacency = {e["id"]: [] for e in profile["electrodes"]}
    for a, b in profile["adjacent_pairs"]:
        adjacency[a].append(b)
        adjacency[b].append(a)
    return adjacency


def load_pixel_calibration():
    if not PIXEL_CALIBRATION_PATH.exists():
        return {"pixel_points": None, "frame_size": None, "rotate_180": False, "zoom": 1.0}
    return json.loads(PIXEL_CALIBRATION_PATH.read_text(encoding="utf-8"))


def save_pixel_calibration(points, frame_size, rotate_180, zoom):
    data = {"pixel_points": points, "frame_size": list(frame_size), "rotate_180": rotate_180, "zoom": zoom}
    PIXEL_CALIBRATION_PATH.write_text(json.dumps(data), encoding="utf-8")


def build_calibration(electrodes, pixel_points):
    calibration = Calibration()
    calibration.fit(pixel_points, [electrodes[i] for i in CORNER_IDS])
    return calibration


def parse_pad_pairs(text, electrodes):
    pairs, seen = [], set()
    for chunk in filter(None, (c.strip() for c in text.replace(";", ",").split(","))):
        parts = [part.strip().lstrip("Ee") for part in chunk.replace("-", "+").split("+")]
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise ValueError(f"'{chunk}' is not a pair of pads like 12+30.")
        pair = (int(parts[0]), int(parts[1]))
        for pad in pair:
            if pad not in electrodes:
                raise ValueError(f"Electrode {pad} does not exist in chip_profile.")
            if pad in seen:
                raise ValueError(f"E{pad} appears more than once in the pairs.")
            seen.add(pad)
        pairs.append(pair)
    if not pairs:
        raise ValueError("Enter at least one pair of pads, e.g. 12+30.")
    if 2 * len(pairs) > MAX_DROPLETS:
        raise ValueError(f"At most {MAX_DROPLETS // 2} pairs ({MAX_DROPLETS} droplets).")
    return pairs


def order_detections_by_pads(detections, pads, electrode_of):
    by_pad = {}
    for detection in detections:
        electrode = electrode_of(detection)
        if electrode is not None:
            by_pad.setdefault(electrode, detection)
    missing = [pad for pad in pads if pad not in by_pad]
    if missing:
        found = ", ".join(f"E{pad}" for pad in sorted(by_pad)) or "no pad"
        raise RuntimeError(f"No droplet on {', '.join(f'E{pad}' for pad in missing)} (droplets are on {found}).")
    return [by_pad[pad] for pad in pads]
