"""Drawing utilities: bounding boxes, labels, IDs, confidence and trails.

All drawing happens in-place on the supplied BGR frame; the (possibly new) frame
is returned for convenience.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .tracker import Track
from .utils import Color, contrast_color, get_color

Point = Tuple[int, int]


class Annotator:
    """Stateful annotator that also remembers per-track motion trails."""

    def __init__(self, trail_length: int = 30) -> None:
        """
        Parameters
        ----------
        trail_length:
            Number of recent centre points kept per track for trail drawing.
        """
        self.trail_length = max(2, int(trail_length))
        self._trails: Dict[int, Deque[Point]] = defaultdict(
            lambda: deque(maxlen=self.trail_length)
        )

    def reset(self) -> None:
        """Clear all stored trails (call when the video source changes)."""
        self._trails.clear()

    def draw(
        self,
        frame: np.ndarray,
        tracks: Sequence[Track],
        *,
        show_labels: bool = True,
        show_conf: bool = True,
        show_ids: bool = True,
        show_trail: bool = False,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Draw every track on ``frame`` and return it.

        The label text is assembled from three independent toggles so the user
        can show/hide the class name, the track ID and the confidence separately.
        """
        active_ids: Set[int] = set()
        for track in tracks:
            active_ids.add(track.track_id)
            color = get_color(track.track_id)

            if show_trail:
                self._draw_trail(frame, track, color)

            x1, y1 = int(track.x1), int(track.y1)
            x2, y2 = int(track.x2), int(track.y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            label = self._build_label(track, show_labels, show_conf, show_ids)
            if label:
                self._draw_label(frame, label, x1, y1, color)

        # Drop trails that belong to IDs no longer on screen.
        self._prune_trails(active_ids)

        if fps is not None:
            self._draw_fps(frame, fps)

        return frame

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_label(
        track: Track, show_labels: bool, show_conf: bool, show_ids: bool
    ) -> str:
        parts: List[str] = []
        if show_labels:
            parts.append(track.class_name)
        if show_ids:
            parts.append(f"#{track.track_id}")
        if show_conf:
            parts.append(f"{track.confidence:.2f}")
        return " ".join(parts)

    @staticmethod
    def _draw_label(frame: np.ndarray, text: str, x: int, y: int, color: Color) -> None:
        """Draw ``text`` on a filled background just above the box corner."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness, pad = 0.5, 1, 4
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        box_left = max(0, x)
        box_top = max(0, y - text_h - baseline - 2 * pad)
        box_right = box_left + text_w + 2 * pad
        box_bottom = box_top + text_h + baseline + 2 * pad

        cv2.rectangle(frame, (box_left, box_top), (box_right, box_bottom), color, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            text,
            (box_left + pad, box_top + text_h + pad),
            font,
            scale,
            contrast_color(color),
            thickness,
            cv2.LINE_AA,
        )

    def _draw_trail(self, frame: np.ndarray, track: Track, color: Color) -> None:
        """Append the current centre and draw the accumulated polyline."""
        trail = self._trails[track.track_id]
        trail.append(track.center)
        points = list(trail)
        if len(points) < 2:
            return
        for i in range(1, len(points)):
            # Fade the line in: older segments are thinner.
            alpha = i / len(points)
            thickness = max(1, int(round(3 * alpha)))
            cv2.line(frame, points[i - 1], points[i], color, thickness, cv2.LINE_AA)

    def _prune_trails(self, active_ids: Set[int]) -> None:
        for track_id in list(self._trails.keys()):
            if track_id not in active_ids:
                del self._trails[track_id]

    @staticmethod
    def _draw_fps(frame: np.ndarray, fps: float) -> None:
        text = f"FPS: {fps:.1f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Dark halo then white glyphs so the overlay is readable on any background.
        cv2.putText(frame, text, (12, 32), font, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, 32), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
