"""Deep SORT tracker wrapper.

Bridges the :class:`~src.detector.Detection` objects produced by YOLO to the
``deep-sort-realtime`` library and exposes a clean :class:`Track` dataclass with
a persistent ID and a stable colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from .detector import Detection
from .utils import get_color

Color = Tuple[int, int, int]


@dataclass
class Track:
    """A confirmed, persistently-identified object."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    class_name: str
    confidence: float
    color: Color

    @property
    def xyxy(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def center(self) -> Tuple[int, int]:
        """Integer centre point used for drawing track trails."""
        return (int((self.x1 + self.x2) / 2.0), int((self.y1 + self.y2) / 2.0))


class DeepSortTracker:
    """Stateful Deep SORT wrapper.

    One instance must be reused across frames so that IDs stay consistent. Create
    a fresh instance (or call :meth:`reset`) whenever the video source changes.
    """

    def __init__(self, max_age: int = 30, n_init: int = 3, nn_budget: int = 100) -> None:
        """
        Parameters
        ----------
        max_age:
            Maximum number of frames a track is kept alive without a detection
            before it is deleted.
        n_init:
            Number of consecutive detections required before a track is confirmed.
        nn_budget:
            Maximum number of stored appearance descriptors per track.
        """
        self.max_age = int(max_age)
        self.n_init = int(n_init)
        # Our frames come from OpenCV and are therefore BGR (``bgr=True``).
        # The built-in MobileNetV2 embedder transparently falls back to CPU when
        # no CUDA device is available, so no explicit device handling is needed.
        self._tracker = DeepSort(
            max_age=self.max_age,
            n_init=self.n_init,
            nms_max_overlap=1.0,
            max_cosine_distance=0.2,
            nn_budget=nn_budget,
            bgr=True,
        )

    def update(self, detections: Sequence[Detection], frame: np.ndarray) -> List[Track]:
        """Advance the tracker by one frame.

        Parameters
        ----------
        detections:
            Detections produced by the YOLO wrapper for this frame.
        frame:
            The corresponding BGR frame (used by the appearance embedder).

        Returns
        -------
        list of Track
            Only *confirmed* tracks are returned, each carrying its persistent ID.
        """
        # Convert to the ``([left, top, w, h], confidence, class_name)`` tuples
        # that deep-sort-realtime expects. Boxes with non-positive size are
        # dropped here because the library filters them out anyway.
        raw_detections = [
            (
                [float(d.x1), float(d.y1), float(d.x2 - d.x1), float(d.y2 - d.y1)],
                float(d.confidence),
                d.class_name,
            )
            for d in detections
            if (d.x2 - d.x1) > 0 and (d.y2 - d.y1) > 0
        ]

        deep_tracks = self._tracker.update_tracks(raw_detections, frame=frame)

        tracks: List[Track] = []
        for track in deep_tracks:
            if not track.is_confirmed():
                continue
            # ``to_ltrb`` returns the Kalman-filtered box as [min_x, min_y, max_x, max_y].
            left, top, right, bottom = track.to_ltrb()
            track_id = int(track.track_id)
            confidence = float(track.det_conf) if track.det_conf is not None else 0.0
            class_name = track.det_class if track.det_class is not None else "object"
            tracks.append(
                Track(
                    track_id=track_id,
                    x1=float(left),
                    y1=float(top),
                    x2=float(right),
                    y2=float(bottom),
                    class_name=str(class_name),
                    confidence=confidence,
                    color=get_color(track_id),
                )
            )
        return tracks

    def reset(self) -> None:
        """Forget every track (e.g. when a new video is loaded)."""
        self._tracker.delete_all_tracks()
