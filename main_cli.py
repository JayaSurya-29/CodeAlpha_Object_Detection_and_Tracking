"""Command-line runner: a plain OpenCV-window version of the pipeline.

It performs the exact same detect -> track -> annotate pipeline as the
Streamlit UI in :mod:`app`, but renders the annotated frames in a native
OpenCV window and can optionally write the output to a video file.

Examples
--------
Webcam (default camera)::

    python main_cli.py --source 0

A video file with the medium model and an output recording::

    python main_cli.py --source clip.mp4 --model m --conf 0.4 --save outputs/out.mp4

Press ``q`` (or ``Esc``) in the window to quit. Always releases the capture and
the writer, even when an error occurs (see the ``try/finally`` block in
:func:`run`).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Sequence

import cv2

from src.annotator import Annotator
from src.detector import YOLODetector
from src.tracker import DeepSortTracker
from src.utils import FPSCounter
from src.video_source import VideoSource

WINDOW_NAME = "Real-Time Object Detection & Tracking"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    ``--source`` accepts either an integer webcam index (e.g. ``0``) or a path
    to a video file. Anything that is a valid integer is treated as an index.
    """
    parser = argparse.ArgumentParser(
        description="Real-time object detection (YOLOv8) and tracking (Deep SORT).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0) or path to a video file (mp4/avi/mov).",
    )
    parser.add_argument(
        "--model",
        default="n",
        choices=["n", "s", "m"],
        help="YOLOv8 model size: n (nano), s (small) or m (medium).",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU (NMS) threshold.")
    parser.add_argument("--max-age", type=int, default=30, help="Deep SORT max_age.")
    parser.add_argument("--n-init", type=int, default=3, help="Deep SORT n_init.")
    parser.add_argument(
        "--classes",
        default=None,
        help="Comma-separated class names to keep (default: all classes).",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Optional path to write the annotated output video (e.g. outputs/out.mp4).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open a window (useful with --save for headless machines).",
    )
    parser.add_argument(
        "--trail",
        action="store_true",
        help="Draw motion trails behind each tracked object.",
    )
    return parser.parse_args(argv)


def _coerce_source(raw: str):
    """Return an ``int`` when ``raw`` looks like a webcam index, else a path."""
    raw = raw.strip()
    try:
        return int(raw)
    except ValueError:
        return raw


def _parse_classes(raw: Optional[str]) -> Optional[List[str]]:
    """Turn ``"person,car"`` into ``["person", "car"]`` (or ``None`` for all)."""
    if raw is None:
        return None
    names = [name.strip() for name in raw.split(",") if name.strip()]
    return names or None


def _ensure_parent_dir(path: str) -> None:
    """Create the parent folder of ``path`` if it does not exist yet."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def run(args: argparse.Namespace) -> int:
    """Run the pipeline until the video ends or the user quits.

    Returns the process exit code (``0`` on success, ``1`` on a handled error).
    """
    source = _coerce_source(args.source)
    class_names = _parse_classes(args.classes)

    # --- Build the model first so download errors surface early and clearly. ---
    try:
        detector = YOLODetector(size=args.model)
    except Exception as exc:  # model download / torch failure
        print(f"[error] Could not load YOLOv8 model '{args.model}': {exc}", file=sys.stderr)
        return 1

    # --- Open the video source. ---
    try:
        video = VideoSource(source)
    except IOError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        if isinstance(source, int):
            print(
                "[hint] The webcam may be missing or in use by another application.",
                file=sys.stderr,
            )
        return 1

    tracker = DeepSortTracker(max_age=args.max_age, n_init=args.n_init)
    annotator = Annotator(trail_length=30)
    fps_counter = FPSCounter(window=30)

    writer: Optional[cv2.VideoWriter] = None
    try:
        # --- Prepare an optional output writer once the frame size is known. ---
        if args.save:
            width, height = video.size
            if width == 0 or height == 0:
                # Fall back to the first frame's size if the metadata is missing.
                ok, probe = video.read()
                if not ok or probe is None:
                    print("[error] Could not read a frame to size the output video.", file=sys.stderr)
                    return 1
                height, width = probe.shape[:2]
            output_fps = video.fps if video.fps and video.fps > 0 else 25.0
            _ensure_parent_dir(args.save)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(args.save, fourcc, float(output_fps), (width, height))
            if not writer.isOpened():
                print(
                    f"[warning] Could not open the writer for '{args.save}'. "
                    "Continuing without saving the output.",
                    file=sys.stderr,
                )
                writer = None
            else:
                print(f"[info] Saving annotated output to '{args.save}'.")

        printed_header = False
        while True:
            ok, frame = video.read()
            if not ok or frame is None:
                # End of file - a normal, expected stop condition.
                if video.is_file:
                    print("[info] Reached the end of the video.")
                break

            detections = detector.detect(
                frame, conf=args.conf, iou=args.iou, class_names=class_names
            )
            tracks = tracker.update(detections, frame)
            fps_value = fps_counter.update()

            annotator.draw(
                frame,
                tracks,
                show_labels=True,
                show_conf=True,
                show_ids=True,
                show_trail=args.trail,
                fps=fps_value,
            )

            if not printed_header:
                print(
                    "[info] Running. Press 'q' or 'Esc' in the window to quit."
                )
                printed_header = True

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or Esc
                    print("[info] Quit requested.")
                    break

        return 0
    finally:
        # Guaranteed cleanup path: always close the window, the writer, and the
        # capture even if an exception is raised above.
        if not args.no_display:
            cv2.destroyAllWindows()
        if writer is not None:
            writer.release()
        video.release()


def main() -> int:
    args = parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
