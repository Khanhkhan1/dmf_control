import cv2
import numpy as np
import pytest

from dmf_control.calibration import Calibration, droplet_volume_ul, estimate_mm_per_px
from dmf_control.config import CORNER_IDS, build_calibration

# Chip-to-image transform of a slightly tilted camera.
CHIP_TO_PIXEL = np.array([[1.2, 0.05, 40.0], [-0.03, 1.1, 25.0], [1e-5, 2e-5, 1.0]])


def project(point):
    return tuple(cv2.perspectiveTransform(np.array([[point]], dtype=np.float64), CHIP_TO_PIXEL)[0, 0])


@pytest.fixture
def calibration(electrodes):
    return build_calibration(electrodes, [project(electrodes[i]) for i in CORNER_IDS])


def test_four_corners_locate_every_electrode(calibration, electrodes, profile):
    for electrode, position in electrodes.items():
        pixel = project(position)
        assert calibration.pixel_to_physical(pixel) == pytest.approx(position, abs=0.1)
        assert calibration.pixel_to_electrode(pixel, electrodes, profile["pad_assign_threshold_mm"]) == electrode


def test_pixel_round_trip(calibration):
    pixel = (400.0, 300.0)
    assert calibration.physical_to_pixel(calibration.pixel_to_physical(pixel)) == pytest.approx(pixel, abs=0.1)


def test_centroid_far_from_all_electrodes_is_unassigned(calibration, electrodes):
    assert calibration.pixel_to_electrode(project((-500.0, -500.0)), electrodes, 34.0) is None


def test_uncalibrated_use_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        Calibration().pixel_to_physical((0.0, 0.0))


def test_physical_area_is_corrected_for_scale():
    calibration = Calibration()
    calibration.fit([(0, 0), (200, 0), (200, 200), (0, 200)], [(0, 0), (100, 0), (100, 100), (0, 100)])
    square = np.array([[20, 20], [60, 20], [60, 60], [20, 60]])
    assert calibration.physical_area(square) == pytest.approx(400.0, rel=1e-3)


def test_scale_and_volume():
    calibration = Calibration()
    calibration.fit([(0, 0), (100, 0), (100, 100), (0, 100)], [(0, 0), (100, 0), (100, 100), (0, 100)])
    scale = estimate_mm_per_px(calibration, {1: (0, 0), 2: (50, 0)}, {1: [2], 2: [1]}, 2.75)
    assert scale == pytest.approx(0.055)
    # A 12 mm2 droplet in a 0.5 mm gap holds 6 uL.
    assert droplet_volume_ul(12 / scale**2, scale, 0.5) == pytest.approx(6.0)
