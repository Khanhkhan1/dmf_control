from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    centroid_px: tuple[float, float]
    area_px: float
    contour: np.ndarray
    confidence: float
    timestamp: float = field(default_factory=time.time)
