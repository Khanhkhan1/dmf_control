# DMF Droplet Control + ONNX Segmentation Inference

A closed-loop control library for digital microfluidic (DMF) chips: an ONNX
model segments droplets from a camera frame, centroids are mapped to
electrodes, and a sequencing engine drives droplets across the grid to merge
and sense them.

This repository contains only the **control and inference core** — no GUI,
no training code, no firmware. It is meant to be downloaded and adapted to a
reader's own chip layout, electrode driver, and serial protocol.

## How it works

1. **Segmentation** (`dmf_control/vision/inference.py`) — ONNX Runtime runs
   the EfficientNetV2-B0 / UNet++ model per frame and extracts droplet
   contours from the thresholded mask.
2. **Localization** (`dmf_control/vision/calibration.py`) — contour
   centroids are mapped to chip coordinates via homography and snapped to
   the nearest electrode.
3. **Sequencing** (`dmf_control/sequencer/engine.py`) — `Engine` moves
   droplets along BFS paths over the electrode adjacency graph, one step at
   a time over serial.
4. **Orchestration** (`dmf_control/control/state_machine.py`) —
   `StateMachine` merges two droplets, moves them to the sensing electrode,
   and reads the light sensor.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python -m dmf_control.main --port /dev/tty.usbmodem1101 --checkpoint model/best_efficientnet_unet.onnx
```

| Flag | Required | Description |
|---|---|---|
| `--port` | yes | Serial port of the electrode driver board |
| `--checkpoint` | yes | Path to the ONNX model |
| `--camera` | no (default `0`) | Camera device index |
| `--threshold` | no (default `0.5`) | Sigmoid threshold for the segmentation mask |

On first run (no `pixel_calibration.json` yet), a window prompts you to
click 4 known corner electrodes in the camera frame; the result is cached
for future runs.

Replace the electrode coordinates in `chip_profile.json` with your own
chip's layout before running against real hardware — the shipped values are
specific to the original chip.

## Docker

```bash
docker build -t dmf-control-onnx .
docker run --rm -it --device=/dev/ttyUSB0 --device=/dev/video0 \
  dmf-control-onnx --port /dev/ttyUSB0 --checkpoint model/best_efficientnet_unet.onnx
```

`--device` passes the serial port and camera through to the container;
adjust the paths to match your hardware.

## Serial protocol

`dmf_control/comm/serial_link.py` speaks a small line-based protocol:

| Direction | Line | Meaning |
|---|---|---|
| out | `E:<id>[,<id2>]\n` | Activate up to 2 electrodes by id (`E:0` turns all off) |
| out | `SEQ:<id>,<id2>,...\n` | Run a fixed electrode sequence |
| out | `L:<0\|1>\n` | Turn the sensing LED off/on |
| in | `LDR:<float>\n` | Light sensor reading |

At most 2 electrodes are ever active at once, and they never overlap — this
mirrors the electrode driver's own hardware constraint.

## Media

<img src="media/architecture.jpg" width="720"><br>
**Architecture** — EfficientNetV2-B0 encoder with a nested UNet++ decoder
and deep supervision.

<img src="media/model_benchmark.jpg" width="720"><br>
**Model selection** — inference speed (FPS, CPU) vs. validation mIoU across
5 candidate architectures. EfficientNetV2-B0 UNet++ selected (~24 FPS,
~0.975 mIoU).

<img src="media/centroid_detection.jpg" width="480"><br>
**Centroid detection** — droplet centroid from contour image moments.

<img src="media/electrode_assignment.jpg" width="480"><br>
**Electrode assignment** — centroid snapped to the nearest electrode within
a distance threshold δ.

<img src="media/demo.gif" width="720"><br>
**Closed-loop run** ([full video](media/demo.mov)) — detect, merge, and
sense, driven end-to-end by `Engine` and `StateMachine`.

## Layout

```
dmf-control-onnx/
├── README.md
├── requirements.txt
├── Dockerfile
├── model/
│   └── best_efficientnet_unet.onnx
├── dmf_control/
│   ├── main.py
│   ├── comm/
│   │   └── serial_link.py
│   ├── control/
│   │   └── state_machine.py
│   ├── sequencer/
│   │   └── engine.py
│   ├── vision/
│   │   ├── calibration.py
│   │   ├── capture_reference_frame.py
│   │   ├── detection.py
│   │   ├── focus_preview.py
│   │   └── inference.py
│   └── config/
│       ├── chip_profile.json
│       └── pixel_calibration.json
└── media/
```
