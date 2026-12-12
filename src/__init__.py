"""Core computer-vision modules for the Object Detection & Tracking project.

The package is intentionally split so that the Streamlit UI (``app.py``) and the
command-line runner (``main_cli.py``) only orchestrate these building blocks:

* :mod:`src.detector`      - YOLOv8 wrapper that turns frames into detections.
* :mod:`src.tracker`       - Deep SORT wrapper that assigns persistent IDs.
* :mod:`src.video_source`  - Safe webcam / video-file reader.
* :mod:`src.annotator`     - Drawing of boxes, labels, IDs and trails.
* :mod:`src.utils`         - Shared helpers (palette, FPS counter, class list).
"""

from __future__ import annotations

__all__ = ["detector", "tracker", "video_source", "annotator", "utils"]
