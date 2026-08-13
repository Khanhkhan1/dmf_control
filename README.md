# DMF Droplet Control + ONNX Segmentation Inference

A closed-loop control library for digital microfluidic (DMF) chips: a camera
frame is segmented with an ONNX model to locate droplets, their centroids are
mapped to the nearest electrodes, and a sequencing engine drives a pair of
droplets across the electrode grid to merge and sense them.

This repository contains only the **control and inference core** — no GUI,
no training code, no firmware. It is meant to be downloaded and adapted to a
reader's own chip layout, electrode driver, and serial protocol.

## How it works

1. **Segmentation** (`dmf_control/vision/inference.py`) — an ONNX Runtime
   session runs the EfficientNetV2-B0 / UNet++ model on each camera frame,
   thresholds the output mask, and extracts droplet contours.
2. **Localization** (`dmf_control/vision/calibration.py`) — each contour's
   centroid (image moments) is mapped from pixel space to chip millimeters via
   a homography, then snapped to the nearest electrode within a distance
   threshold.
3. **Sequencing** (`dmf_control/sequencer/engine.py`) — `Engine` computes a
   BFS path across the electrode adjacency graph and actuates electrodes one
   step at a time over serial, tracking each droplet's position from live
   detections with debounced arrival confirmation.
4. **Orchestration** (`dmf_control/control/state_machine.py`) — `StateMachine`
   runs the full cycle: merge two droplets onto one electrode, move the merged
   droplet to the sensing electrode, settle, turn on the sensing LED, and read
   the light sensor.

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

On first run, no `dmf_control/config/pixel_calibration.json` exists yet, so a
window opens asking you to click 4 known corner electrodes in the live camera
frame; the result is cached to that file for future runs.

Before running against real hardware, replace the electrode coordinates in
`dmf_control/config/chip_profile.json` with your own chip's layout — the
values shipped here are specific to the chip this project was developed on.

## Docker

```bash
docker build -t dmf-control-onnx .
docker run --rm -it --device=/dev/ttyUSB0 --device=/dev/video0 \
  dmf-control-onnx --port /dev/ttyUSB0 --checkpoint model/best_efficientnet_unet.onnx
```

The `--device` flags pass the serial port and camera through to the
container; adjust the paths to match your hardware.

## Serial protocol

`dmf_control/comm/serial_link.py` speaks a small line-based protocol over the
serial connection:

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
**Model architecture** — EfficientNetV2-B0 encoder (5 stages) feeding a nested
UNet++ decoder built from VGGBlock nodes with dense same-level skip
connections; an optional deep-supervision branch averages the logits from all
decoder outputs at the finest resolution.

<img src="media/model_benchmark.jpg" width="720"><br>
**Model selection** — ONNX inference speed (FPS, CPU) plotted against best
validation mIoU across 5 candidate architectures. EfficientNetV2-B0 UNet++
was selected (~24 FPS, ~0.975 mIoU) as the best accuracy/speed tradeoff.

<img src="media/centroid_detection.jpg" width="480"><br>
**Droplet centroid** — computed from image moments of the segmented contour
region (`xc = M10/M00`, `yc = M01/M00`).

<img src="media/electrode_assignment.jpg" width="480"><br>
**Electrode assignment** — a droplet centroid is assigned to the nearest
electrode whose distance is within a fixed threshold δ.

<img src="media/demo.gif" width="720"><br>
**Closed-loop run** ([full video](media/demo.mov)) — camera + segmentation
detects 2 droplets, `Engine` drives them together via synchronized
paired-electrode actuation along independent BFS paths to a shared merge
electrode, then `StateMachine` moves the merged droplet to the sensing
electrode, settles, turns on the LED, and reads the lux value.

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
