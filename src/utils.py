"""Shared helpers: colour palette, FPS counter and the COCO class list."""

from __future__ import annotations

import colorsys
import time
from collections import deque
from typing import Deque, List, Tuple

# A colour is expressed in OpenCV's native BGR order: (blue, green, red).
Color = Tuple[int, int, int]


def _build_palette(size: int = 120) -> List[Color]:
    """Create ``size`` visually distinct BGR colours by sweeping the HSV hue.

    Saturation/value are kept moderately high so colours stay readable on both
    light and dark frames.
    """
    palette: List[Color] = []
    for i in range(size):
        hue = i / float(size)
        r, g, b = colorsys.hsv_to_rgb(hue, 0.62, 0.95)
        palette.append((int(b * 255), int(g * 255), int(r * 255)))
    return palette


# Pre-computed at import time so every track ID maps deterministically to a color.
PALETTE: List[Color] = _build_palette(120)


def get_color(track_id: int) -> Color:
    """Return a stable, distinct colour for the given track ID.

    The same ID always yields the same colour within a session, which makes it
    easy for a human to follow an individual object across frames.
    """
    try:
        idx = int(track_id)
    except (TypeError, ValueError):
        idx = 0
    return PALETTE[idx % len(PALETTE)]


def contrast_color(color: Color) -> Color:
    """Pick black or white text so it stays legible on top of ``color``."""
    b, g, r = color
    # Rec. 601 luma approximation.
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return (0, 0, 0) if luminance > 140 else (255, 255, 255)


class FPSCounter:
    """Sliding-window FPS estimator based on wall-clock timestamps."""

    def __init__(self, window: int = 30) -> None:
        self._timestamps: Deque[float] = deque(maxlen=max(2, int(window)))

    def update(self) -> float:
        """Record a new frame and return the current FPS estimate.

        Returns ``0.0`` until at least two frames have been recorded, which is
        the correct value for the very first frame.
        """
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        self._timestamps.clear()


# COCO class names in the exact order used by the Ultralytics YOLOv8 models.
COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]
