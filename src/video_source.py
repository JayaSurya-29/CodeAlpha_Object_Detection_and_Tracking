"""A small, safe wrapper around ``cv2.VideoCapture``.

It hides the differences between a webcam (opened by integer index) and a video
file (opened by path), and guarantees that the underlying capture is always
released.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import cv2
import numpy as np


class VideoSource:
    """Uniform interface for reading frames from a webcam or a video file."""

    def __init__(self, source: Union[int, str]) -> None:
        """
        Parameters
        ----------
        source:
            An ``int`` for a webcam index (e.g. ``0``) or a ``str`` path to a
            video file.

        Raises
        ------
        IOError
            If the source cannot be opened (webcam missing/busy, bad codec...).
        """
        self.source = source
        self.cap: Optional[cv2.VideoCapture] = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.release()
            raise IOError(f"Unable to open video source: {source!r}")

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def is_file(self) -> bool:
        """True when reading from a file, False when reading from a webcam."""
        return isinstance(self.source, str)

    @property
    def fps(self) -> float:
        """Declared frames-per-second of the source (0.0 if unknown)."""
        if self.cap is None:
            return 0.0
        try:
            return float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        except Exception:
            return 0.0

    @property
    def size(self) -> Tuple[int, int]:
        """``(width, height)`` of the source in pixels (``(0, 0)`` if unknown)."""
        if self.cap is None:
            return (0, 0)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return (width, height)

    def frame_count(self) -> int:
        """Total number of frames for files (0 for live streams)."""
        if self.cap is None:
            return 0
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # ------------------------------------------------------------------ #
    # I/O
    # ------------------------------------------------------------------ #
    def is_open(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame.

        Returns ``(False, None)`` when the stream is finished or unavailable,
        which is the standard OpenCV contract used by the callers.
        """
        if not self.is_open():
            return False, None
        return self.cap.read()

    def release(self) -> None:
        """Release the capture. Safe to call multiple times."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    # ------------------------------------------------------------------ #
    # Context-manager support (``with VideoSource(...) as src:``)
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
