"""YOLOv8 detector wrapper.

Wraps :class:`ultralytics.YOLO` and converts the raw ``Results`` object into a
list of plain :class:`Detection` dataclasses that the rest of the pipeline can
consume without knowing anything about Ultralytics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    """A single object detection in absolute pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def xyxy(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def tlwh(self) -> List[float]:
        """Convert to the ``[left, top, width, height]`` format Deep SORT wants.

        This is the conversion that is easy to get wrong: Deep SORT expects the
        *top-left corner* plus the *width and height*, not ``x2``/``y2``.
        """
        return [self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1]


class YOLODetector:
    """Thin, cache-friendly wrapper around a pre-trained Ultralytics YOLOv8 model."""

    #: Map of the short size selector to the actual weight file name.
    MODEL_FILES = {
        "n": "yolov8n.pt",
        "s": "yolov8s.pt",
        "m": "yolov8m.pt",
    }

    def __init__(self, size: str = "n", device: Optional[str] = None) -> None:
        """
        Parameters
        ----------
        size:
            One of ``"n"``, ``"s"``, ``"m"`` (nano / small / medium). Weights are
            downloaded automatically by Ultralytics on first use.
        device:
            Torch device string (e.g. ``"cpu"``, ``"0"``). ``None`` lets
            Ultralytics auto-select.

        Raises
        ------
        ValueError
            If ``size`` is not a supported option.
        """
        size = str(size).lower()
        if size not in self.MODEL_FILES:
            raise ValueError(
                f"Unsupported model size {size!r}. Choose from {sorted(self.MODEL_FILES)}."
            )
        self.size = size
        self.device = device
        self.model = YOLO(self.MODEL_FILES[size])
        # ``model.names`` is a ``{class_id: class_name}`` mapping.
        self.names = self.model.names

    @property
    def class_names(self) -> List[str]:
        """Sorted list of the class names the model can predict."""
        return [self.names[i] for i in sorted(self.names)]

    def detect(
        self,
        frame: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
    ) -> List[Detection]:
        """Run inference on a single BGR ``frame``.

        Parameters
        ----------
        frame:
            BGR image as returned by OpenCV.
        conf:
            Confidence threshold passed to the model.
        iou:
            IoU (NMS) threshold passed to the model.
        class_names:
            Optional whitelist of class names to keep. ``None`` keeps all
            classes; an empty selection returns no detections.

        Returns
        -------
        list of Detection
            Detections in absolute pixel coordinates.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        class_ids: Optional[List[int]] = None
        if class_names is not None:
            wanted = set(class_names)
            class_ids = [cid for cid, name in self.names.items() if name in wanted]
            if not class_ids:
                # The user filtered out every available class.
                return []

        results = self.model.predict(
            source=frame,
            conf=conf,
            iou=iou,
            classes=class_ids,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy().reshape(-1)
        cls_ids = boxes.cls.cpu().numpy().reshape(-1).astype(int)

        detections: List[Detection] = []
        for (x1, y1, x2, y2), score, cid in zip(xyxy, confs, cls_ids):
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(score),
                    class_id=int(cid),
                    class_name=str(self.names.get(int(cid), str(cid))),
                )
            )
        return detections
