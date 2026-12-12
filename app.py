"""Streamlit UI for the Real-Time Object Detection & Tracking application.

This file contains *presentation and session orchestration only*. Every piece of
computer-vision logic lives in the :mod:`src` package so that the UI stays thin
and testable.

Run with::

    streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

import cv2
import streamlit as st
from PIL import Image

from src.annotator import Annotator
from src.detector import YOLODetector
from src.tracker import DeepSortTracker
from src.utils import COCO_CLASSES, FPSCounter
from src.video_source import VideoSource

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------- #
# Page configuration & custom theme
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Real-Time Object Detection & Tracking",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**Real-Time Object Detection & Tracking**\n\n"
            "YOLOv8 detection with Deep SORT tracking, presented through a "
            "Streamlit dashboard. Built for the CodeAlpha AI Internship."
        )
    },
)

CUSTOM_CSS = """
<style>
    :root {
        --accent: #3B82F6;
        --bg: #0B1220;
        --panel: #111A2E;
        --border: #1F2A44;
        --text: #E6EDF7;
        --muted: #94A3B8;
        --ok: #22C55E;
        --warn: #F59E0B;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {padding-top: 1.5rem; padding-bottom: 1.5rem;}

    /* ---- Header ---- */
    .app-header {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 1.25rem;
        padding: 1.1rem 1.35rem;
        background: linear-gradient(180deg, #131D33 0%, #0F1729 100%);
        border: 1px solid var(--border);
        border-left: 4px solid var(--accent);
        border-radius: 12px;
        margin-bottom: 1.15rem;
    }
    .app-header-main { min-width: 0; }
    .app-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text);
        margin: 0;
        line-height: 1.25;
        letter-spacing: 0.2px;
    }
    .app-subtitle {
        color: var(--accent);
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.25rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .app-desc {
        color: var(--muted);
        font-size: 0.87rem;
        margin-top: 0.55rem;
        max-width: 78ch;
        line-height: 1.5;
    }
    .status-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .status-badge::before {
        content: "";
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 0.5rem;
        background: currentColor;
    }
    .badge-idle    { background: rgba(148,163,184,0.15); color: #CBD5E1; border: 1px solid #334155; }
    .badge-running { background: rgba(34,197,94,0.15);  color: #4ADE80; border: 1px solid #166534; }
    .badge-stopped { background: rgba(245,158,11,0.15); color: #FBBF24; border: 1px solid #92400E; }

    /* ---- Section labels (main area) ---- */
    .section-label {
        color: var(--muted);
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 1.1rem 0 0.5rem 0;
    }

    /* ---- Metric cards ---- */
    .metric-card {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        height: 100%;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text);
        line-height: 1.15;
    }
    .metric-label {
        color: var(--muted);
        font-size: 0.71rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.3rem;
    }

    /* ---- Class table ---- */
    .class-table { width: 100%; border-collapse: collapse; }
    .class-table th, .class-table td {
        text-align: left;
        padding: 0.4rem 0.65rem;
        border-bottom: 1px solid var(--border);
        color: var(--text);
        font-size: 0.86rem;
    }
    .class-table th {
        color: var(--muted);
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] .sidebar-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--text);
        margin-bottom: 0.35rem;
    }
    /* Section headings are rendered as h4 so they can carry a Material icon.
       NOTE: no text-transform here - uppercasing would break the icon ligature. */
    [data-testid="stSidebar"] h4 {
        color: var(--accent);
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        margin: 1.2rem 0 0.35rem 0;
    }
    [data-testid="stSidebar"] hr {
        margin: 0.9rem 0 0.1rem 0;
        border-color: var(--border);
    }

    /* ---- Footer ---- */
    .footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid var(--border);
        color: var(--muted);
        font-size: 0.82rem;
        text-align: center;
    }
    .footer-author { color: var(--text); font-weight: 600; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    """Create every session-state key the app relies on (idempotent)."""
    defaults = {
        "running": False,
        "finished": False,
        "source": None,
        "detector": None,
        "tracker": None,
        "annotator": None,
        "fps_counter": None,
        "writer": None,
        "unique_ids": set(),
        "frames_processed": 0,
        "display_frame": None,
        "last_fps": 0.0,
        "last_inference_ms": 0.0,
        "last_obj_count": 0,
        "last_class_counts": {},
        "output_path": None,
        "error": None,
        "needs_final_rerun": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_detector(size: str) -> YOLODetector:
    """Load (and cache) a YOLOv8 model. Cached so it is only built once.

    The cache is keyed on ``size``, so switching the model size loads a new
    detector while re-starting with the same size reuses the existing one.
    """
    return YOLODetector(size=size)


def _create_source() -> VideoSource:
    """Build a :class:`VideoSource` from the current sidebar configuration."""
    if st.session_state.source_type == "Webcam":
        index = int(st.session_state.cam_index)
        try:
            return VideoSource(index)
        except IOError as exc:  # noqa: B904 - re-raised with a friendlier message
            raise IOError(
                f"Webcam at index {index} could not be opened. "
                "Make sure it is connected and not in use by another application "
                "(e.g. Zoom, Teams or another browser tab)."
            ) from exc

    upload = st.session_state.uploaded_file if "uploaded_file" in st.session_state else None
    if upload is None:
        raise ValueError("Please upload a video file before starting.")

    extension = os.path.splitext(upload.name)[1].lower()
    if extension not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise ValueError(
            f"Unsupported file type '{extension}'. Please upload an MP4, AVI or MOV file."
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    temp_path = os.path.join(OUTPUT_DIR, f"input_{_timestamp()}{extension}")
    with open(temp_path, "wb") as handle:
        handle.write(upload.getbuffer())
    try:
        return VideoSource(temp_path)
    except IOError as exc:  # noqa: B904
        raise IOError(
            "The uploaded video could not be opened. Its codec may be unsupported "
            "by OpenCV; try re-encoding it to H.264 MP4."
        ) from exc


def _release_resources() -> None:
    """Release the capture and the writer, tolerating any failure."""
    source = st.session_state.source
    if source is not None:
        try:
            source.release()
        finally:
            st.session_state.source = None

    writer = st.session_state.writer
    if writer is not None:
        try:
            writer.release()
        finally:
            st.session_state.writer = None


def _start_session() -> None:
    """Initialise all runtime objects and enter the ``running`` state."""
    st.session_state.error = None
    _release_resources()

    try:
        detector = load_detector(st.session_state.model_size)
    except Exception as exc:  # model download / torch failure
        st.session_state.error = f"Failed to load the YOLOv8 model: {exc}"
        st.session_state.running = False
        return

    try:
        source = _create_source()
    except (IOError, ValueError) as exc:
        st.session_state.error = str(exc)
        st.session_state.running = False
        return

    st.session_state.detector = detector
    st.session_state.source = source
    st.session_state.tracker = DeepSortTracker(
        max_age=int(st.session_state.max_age),
        n_init=int(st.session_state.n_init),
    )
    st.session_state.annotator = Annotator(trail_length=30)
    st.session_state.fps_counter = FPSCounter(window=30)
    st.session_state.unique_ids = set()
    st.session_state.frames_processed = 0
    st.session_state.display_frame = None
    st.session_state.last_fps = 0.0
    st.session_state.last_inference_ms = 0.0
    st.session_state.last_obj_count = 0
    st.session_state.last_class_counts = {}
    st.session_state.writer = None
    st.session_state.output_path = None
    st.session_state.finished = False
    st.session_state.running = True


def _stop_session() -> None:
    """Leave the ``running`` state and free the resources."""
    st.session_state.running = False
    _release_resources()
    st.session_state.finished = True


def _save_snapshot() -> None:
    """Save the most recent annotated frame as a PNG."""
    frame = st.session_state.display_frame
    if frame is None:
        st.sidebar.warning("There is no frame to capture yet. Start the video first.")
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"snapshot_{_timestamp()}.png")
    Image.fromarray(frame).save(path)  # ``display_frame`` is RGB.
    st.sidebar.success(f"Snapshot saved to outputs/{os.path.basename(path)}")


def _stream_interval() -> Optional[float]:
    """Return the fragment auto-rerun interval, or ``None`` when idle."""
    if not st.session_state.running:
        return None
    source = st.session_state.source
    fps = 30.0
    if source is not None:
        source_fps = source.fps
        if source_fps and source_fps > 0:
            fps = float(source_fps)
    fps = max(1.0, min(fps, 60.0))
    return max(0.01, min(1.0 / fps, 0.1))


def _ensure_writer(frame) -> None:
    """Lazily create the output ``VideoWriter`` once the frame size is known."""
    if not st.session_state.save_output or st.session_state.writer is not None:
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    height, width = frame.shape[:2]
    source = st.session_state.source
    fps = 25.0
    if source is not None and source.fps and source.fps > 0:
        fps = float(source.fps)
    path = os.path.join(OUTPUT_DIR, f"annotated_{_timestamp()}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not writer.isOpened():
        st.session_state.error = (
            "Could not initialise the video writer (codec unavailable). "
            "Output will not be saved."
        )
        st.session_state.writer = None
        st.session_state.output_path = None
        return
    st.session_state.writer = writer
    st.session_state.output_path = path


def _process_one_frame() -> bool:
    """Run the detect -> track -> annotate pipeline for a single frame.

    Returns ``True`` while frames are still available, and ``False`` once the
    stream has ended or become unavailable (so the caller can stop cleanly).
    """
    source = st.session_state.source
    if source is None or not source.is_open():
        return False

    ok, frame = source.read()
    if not ok or frame is None:
        return False

    _ensure_writer(frame)

    detector = st.session_state.detector
    tracker = st.session_state.tracker
    annotator = st.session_state.annotator

    start = datetime.now()
    detections = detector.detect(
        frame,
        conf=float(st.session_state.conf),
        iou=float(st.session_state.iou),
        # Pass the list as-is (even when empty) so that deselecting every class
        # means "detect nothing" rather than falling back to "detect everything".
        class_names=list(st.session_state.class_filter),
    )
    tracks = tracker.update(detections, frame)
    inference_ms = (datetime.now() - start).total_seconds() * 1000.0

    class_counts: dict = {}
    for track in tracks:
        st.session_state.unique_ids.add(track.track_id)
        class_counts[track.class_name] = class_counts.get(track.class_name, 0) + 1

    fps_value = st.session_state.fps_counter.update()
    annotator.draw(
        frame,
        tracks,
        show_labels=bool(st.session_state.show_labels),
        show_conf=bool(st.session_state.show_conf),
        show_ids=bool(st.session_state.show_ids),
        show_trail=bool(st.session_state.show_trail),
        fps=fps_value if st.session_state.show_fps else None,
    )

    if st.session_state.writer is not None:
        st.session_state.writer.write(frame)  # BGR frame on disk.

    st.session_state.display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    st.session_state.frames_processed += 1
    st.session_state.last_fps = fps_value
    st.session_state.last_inference_ms = inference_ms
    st.session_state.last_obj_count = len(tracks)
    st.session_state.last_class_counts = class_counts
    return True


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _render_header() -> None:
    if st.session_state.running:
        status, badge_class = "Running", "badge-running"
    elif st.session_state.finished:
        status, badge_class = "Stopped", "badge-stopped"
    else:
        status, badge_class = "Idle", "badge-idle"

    st.markdown(
        f"""
        <div class="app-header">
          <div class="app-header-main">
            <div class="app-title">Real-Time Object Detection &amp; Tracking</div>
            <div class="app-subtitle">YOLOv8 + Deep SORT</div>
            <div class="app-desc">
              Detect and follow objects in a live camera feed or an uploaded video.
              Each object is boxed, labelled with its confidence, and given a unique
              ID that stays with it as it moves across the screen.
            </div>
          </div>
          <div class="status-badge {badge_class}">{status}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _sidebar_section(icon: str, label: str) -> None:
    """Render a consistent, icon-labelled section heading in the sidebar.

    A level-4 Markdown heading is used so the heading can carry a Material
    Symbols icon; it is styled through ``[data-testid="stSidebar"] h4``.
    """
    st.sidebar.markdown(f"#### :material/{icon}: {label}")


def _render_sidebar() -> None:
    sidebar = st.sidebar
    sidebar.markdown('<div class="sidebar-title">Control panel</div>', unsafe_allow_html=True)

    with sidebar.expander("How to use", icon=":material/help_outline:"):
        st.markdown(
            "1. Choose a **video source** — your webcam or an uploaded file.\n"
            "2. Adjust the **model** or **object classes** if needed.\n"
            "3. Select **Start detection**; use **Stop** to end the session."
        )

    # ---- Video source ----
    _sidebar_section("videocam", "Video source")
    sidebar.radio(
        "Source",
        ["Webcam", "Upload video"],
        key="source_type",
        help="Use a connected camera, or analyse a video file you upload.",
    )
    if st.session_state.source_type == "Webcam":
        sidebar.number_input(
            "Camera number",
            min_value=0, max_value=10, value=0, step=1, key="cam_index",
            help="Which camera to use. 0 is usually the built-in webcam; "
                 "try 1 or 2 for an external one.",
        )
    else:
        sidebar.file_uploader(
            "Video file",
            type=["mp4", "avi", "mov", "mkv"],
            key="uploaded_file",
            help="Supported formats: MP4, AVI, MOV and MKV.",
        )

    # ---- Detection model ----
    _sidebar_section("memory", "Detection model")
    sidebar.selectbox(
        "Model",
        ["n", "s", "m"],
        index=0,
        key="model_size",
        format_func=lambda value: {
            "n": "Nano — fastest (recommended)",
            "s": "Small — balanced",
            "m": "Medium — most accurate",
        }[value],
        help="Larger models detect more accurately but run slower. "
             "Nano gives the smoothest real-time performance on a CPU.",
    )
    sidebar.slider(
        "Confidence threshold",
        0.05, 0.95, 0.35, 0.05, key="conf",
        help="Minimum confidence for a detection to be shown. "
             "Raise it to reduce false positives.",
    )
    sidebar.slider(
        "Overlap threshold (IoU)",
        0.10, 0.90, 0.45, 0.05, key="iou",
        help="Controls how strongly overlapping boxes are merged. "
             "Lower values remove more duplicate boxes.",
    )

    # ---- Object classes ----
    _sidebar_section("category", "Object classes")
    sidebar.multiselect(
        "Classes to detect",
        options=COCO_CLASSES,
        default=COCO_CLASSES,
        key="class_filter",
        help="Choose which object types to look for. All 80 common (COCO) "
             "classes are selected by default; clear the list to disable detection.",
    )

    # ---- Tracking ----
    _sidebar_section("timeline", "Tracking")
    sidebar.slider(
        "Remember lost objects (frames)",
        1, 120, 30, 1, key="max_age",
        help="How many frames an object may be missing before its ID is retired. "
             "Technical name: max_age.",
    )
    sidebar.slider(
        "Frames before confirming",
        1, 10, 3, 1, key="n_init",
        help="How many consecutive detections are needed before an object is "
             "shown with an ID. Technical name: n_init.",
    )
    sidebar.toggle(
        "Show movement trails", value=False, key="show_trail",
        help="Draw a fading line that follows each tracked object.",
    )

    # ---- On-screen overlay ----
    _sidebar_section("visibility", "On-screen overlay")
    sidebar.toggle(
        "Class labels", value=True, key="show_labels",
        help="Show the object's class name on its box.",
    )
    sidebar.toggle(
        "Confidence score", value=True, key="show_conf",
        help="Show the detection confidence on its box.",
    )
    sidebar.toggle(
        "Object IDs", value=True, key="show_ids",
        help="Show the persistent tracking ID on its box.",
    )
    sidebar.toggle(
        "Frames per second", value=True, key="show_fps",
        help="Overlay the current processing speed on the video.",
    )

    # ---- Output ----
    _sidebar_section("save", "Output")
    sidebar.checkbox(
        "Record annotated video", value=False, key="save_output",
        help="Save the processed video to the outputs/ folder. "
             "A download link appears when the session finishes.",
    )
    snapshot_clicked = sidebar.button(
        "Capture snapshot",
        icon=":material/photo_camera:",
        use_container_width=True,
        key="snapshot_btn",
        help="Save the current frame as a PNG image.",
    )

    # ---- Controls ----
    _sidebar_section("play_circle", "Controls")
    col_start, col_stop = sidebar.columns(2)
    start_clicked = col_start.button(
        "Start",
        type="primary",
        icon=":material/play_arrow:",
        use_container_width=True,
        key="start_btn",
        help="Begin detection and tracking.",
    )
    stop_clicked = col_stop.button(
        "Stop",
        icon=":material/stop:",
        use_container_width=True,
        key="stop_btn",
        help="End the current session.",
    )

    if start_clicked:
        _start_session()
    if stop_clicked and st.session_state.running:
        _stop_session()
    if snapshot_clicked:
        _save_snapshot()

    if st.session_state.error:
        sidebar.error(st.session_state.error)
        st.session_state.error = None


def _render_metrics() -> None:
    st.markdown('<div class="section-label">Live metrics</div>', unsafe_allow_html=True)
    columns = st.columns(5)
    metrics = [
        ("Frames / sec", f"{st.session_state.last_fps:.1f}"),
        ("Objects in frame", str(st.session_state.last_obj_count)),
        ("Unique tracks", str(len(st.session_state.unique_ids))),
        ("Frames processed", str(st.session_state.frames_processed)),
        ("Inference time", f"{st.session_state.last_inference_ms:.0f} ms"),
    ]
    for column, (label, value) in zip(columns, metrics):
        column.markdown(
            f'<div class="metric-card"><div class="metric-value">{value}</div>'
            f'<div class="metric-label">{label}</div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "“Objects in frame” is the current frame; “unique tracks” is the total "
        "number of distinct objects seen since the session started."
    )


def _render_class_table() -> None:
    st.markdown(
        '<div class="section-label">Objects by class — current frame</div>',
        unsafe_allow_html=True,
    )
    counts = st.session_state.last_class_counts
    if not counts:
        st.caption("Nothing detected in the current frame yet.")
        return
    rows = "".join(
        f"<tr><td>{name}</td><td>{count}</td></tr>"
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    )
    st.markdown(
        '<table class="class-table"><thead><tr><th>Class</th><th>Count</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>",
        unsafe_allow_html=True,
    )


def _render_media_panel() -> None:
    """Video panel + metrics + per-class table. Rendered inside the fragment."""
    if st.session_state.running:
        try:
            stream_alive = _process_one_frame()
        except Exception as exc:  # never let a single frame crash the whole app
            st.session_state.error = f"Runtime error while processing frames: {exc}"
            stream_alive = False

        if not stream_alive:
            # Stream ended (or failed): stop cleanly and request one full rerun so
            # the header badge and the download button refresh. Note that
            # ``st.rerun`` is intentionally *not* called inside the try/except
            # above, so it can never be swallowed by the broad handler.
            st.session_state.running = False
            _release_resources()
            st.session_state.finished = True
            st.session_state.needs_final_rerun = True

    with st.container(border=True):
        frame = st.session_state.display_frame
        if frame is None:
            st.markdown(
                '<div style="color:#94A3B8;padding:3rem 1rem;text-align:center;'
                'font-size:0.95rem;line-height:1.7;">'
                "<b>No video is playing yet.</b><br>"
                "Choose a source in the left panel, then select "
                "<b>Start detection</b>.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.image(frame, channels="RGB", use_column_width=True)

    _render_metrics()
    _render_class_table()

    if st.session_state.needs_final_rerun:
        st.session_state.needs_final_rerun = False
        # A full rerun re-registers this fragment with ``run_every=None``, which
        # halts the auto-refresh loop. ``scope`` requires Streamlit >= 1.37.
        try:
            st.rerun(scope="app")
        except TypeError:  # very old Streamlit without the ``scope`` argument
            st.rerun()


def _render_download() -> None:
    path = st.session_state.output_path
    if not path or not os.path.exists(path):
        return
    with open(path, "rb") as handle:
        data = handle.read()
    st.markdown('<div class="section-label">Recording ready</div>', unsafe_allow_html=True)
    st.download_button(
        "Download annotated video",
        data=data,
        file_name=os.path.basename(path),
        mime="video/mp4",
        icon=":material/download:",
        key="download_btn",
    )


def _render_footer() -> None:
    st.markdown(
        '<div class="footer">Developed for CodeAlpha AI Internship'
        ' &nbsp;|&nbsp; Author: <span class="footer-author">Your Name</span></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    _init_state()
    _render_header()
    _render_sidebar()

    # The fragment owns the live video panel. ``run_every`` is recomputed on each
    # full script run (i.e. whenever Start/Stop is pressed), which is exactly how
    # Streamlit's documented "start/stop a streaming fragment" pattern works.
    @st.fragment(run_every=_stream_interval())
    def _stream_fragment() -> None:
        _render_media_panel()

    _stream_fragment()

    if (not st.session_state.running) and st.session_state.finished:
        _render_download()

    _render_footer()


if __name__ == "__main__":
    main()
