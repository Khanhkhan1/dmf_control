# DMF Control: Vision-Based Closed-Loop Droplet Control on a Digital Microfluidic Chip

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.31-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Arduino Nano](https://img.shields.io/badge/Firmware-Arduino_Nano-00878F?logo=arduino&logoColor=white)](firmware/CodePing/CodePing.ino)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

This system moves, merges and measures microlitre droplets on a 64-electrode digital microfluidic (DMF) chip. Conventional open-loop control energises each electrode for a fixed time and cannot detect a droplet that lags or sticks. Here, a camera and a segmentation network locate every droplet, and the next electrode command is issued only after the image confirms that the previous step is complete.

![Closed-loop control: camera frame, segmentation, tracking, path planning, actuation](docs/closed_loop.jpg)

## Demonstration

Six droplets merged in three operator-selected pairs on the physical chip (2× speed). Magenta lines show the planned paths, and circles mark the target electrodes.

![Six droplets merging in three pairs](docs/demo.gif)

## Method

| Stage | Operation | Code |
|---|---|---|
| 1. Segmentation | EfficientNet-UNet (EfficientNetV2-B0 encoder, UNet++ decoder, 6.41 M parameters) predicts a droplet mask from a 448 × 256 image | [`detector.py`](dmf_control/detector.py) |
| 2. Tracking | ByteTrack assigns a persistent ID to each droplet; detection confidence is the mean probability inside the region | [`tracking.py`](dmf_control/tracking.py) |
| 3. Localisation | A homography from four reference electrodes maps each centroid to the nearest electrode | [`calibration.py`](dmf_control/calibration.py) |
| 4. Motion planning | Breadth-first search, repeated at every step, finds a path that keeps droplets of different merge groups from occupying neighbouring electrodes | [`engine.py`](dmf_control/engine.py) |
| 5. Cycle control | Droplets are merged in pairs or all together, then either measured at electrode 43 or returned to a starting electrode | [`state_machine.py`](dmf_control/state_machine.py) |

A step is confirmed when the droplet is centred on the target electrode and its position is stable over four consecutive frames. If a droplet does not reach the next electrode within the step timeout (10 s), the system replans around the blocked electrode or retries the step; if this fails, it switches off all electrodes and the LED.

![Measurement cycle and closed motion loop](docs/control_logic.jpg)

## Hardware

![Experimental setup, hardware block diagram and image-processing pipeline](docs/hardware_and_pipeline.jpg)

| Component | Specification |
|---|---|
| Chip | 64 electrodes, including 5 reservoirs; 2.75 mm pitch |
| Driver | Arduino Nano and HV507 64-channel high-voltage driver, 200 V |
| Camera | Fixed USB camera above the chip |
| Optical sensing | 520 nm LED and TSL2561 light sensor at electrode 43 |
| Plate configuration | Open, or closed with an ITO glass plate and a 500 µm gap |

> **Warning:** the chip operates at 200 V. Disconnect the high-voltage supply before handling it.

## Results

| Evaluation | Result |
|---|---|
| Segmentation, validation set (610 images) | Dice 0.977, mIoU 0.976 |
| Segmentation, test set (images of this chip) | Dice 0.988; all 35 droplets detected |
| Tracking (two videos, 1,135 frames) | No ID switches |
| Volume estimation (one 6 µL droplet, closed configuration) | Median 6.10 µL (+1.6%) |
| Closed-loop merging on the chip (2, 4 and 6 droplets) | 6 of 6 pairs merged correctly |
| Model inference on Apple M2 | 23.9 FPS with ONNX Runtime on the CPU; about 3 ms per frame with Core ML |

## Usage

### Installation

Python 3.13 is recommended.

```bash
git clone https://github.com/Khanhkhan1/dmf_control.git
cd dmf_control
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Droplet detection without hardware

```bash
python -m dmf_control.predict path/to/image_or_video
```

The annotated file is saved next to the input with the suffix `_result`.

### Closed-loop control

Upload [`CodePing.ino`](firmware/CodePing/CodePing.ino) to the Arduino Nano, then start the application:

```bash
python -m dmf_control.gui
```

![Control software interface](docs/interface.jpg)

1. Select the serial port and camera, then click **Connect** (1).
2. Click **Recalibrate pads** (2) and mark the centres of electrodes 63, 64, 27 and 8, in that order.
3. Place 2–8 droplets on the chip, set the merge mode and number of droplets (3), then click **Start cycle**.
4. Use **Emergency stop** (9) to switch off all electrodes and the LED at any time.

To use another chip, edit the electrode coordinates, adjacency list and sensing electrode in [`chip_profile.json`](dmf_control/config/chip_profile.json), and the four calibration electrodes (`CORNER_IDS`) in [`config.py`](dmf_control/config.py).

### Tests

The unit tests cover path planning and camera calibration, and require no hardware.

```bash
pip install pytest
python -m pytest
```

## Serial Protocol

Commands are newline-terminated ASCII at 115200 baud.

| Direction | Message | Meaning |
|---|---|---|
| PC → Arduino | `E:30,31` | Energise only the listed electrodes; `E:0` switches all off |
| PC → Arduino | `L:1` / `L:0` | Switch the LED on or off |
| Arduino → PC | `ACK` | Command processed |

## Repository Structure

```
dmf_control/    Control software: vision, tracking, planning, interface
firmware/       Arduino Nano firmware
model/          Trained EfficientNet-UNet (ONNX)
tests/          Unit tests for path planning and calibration
docs/           Figures used in this document
```
