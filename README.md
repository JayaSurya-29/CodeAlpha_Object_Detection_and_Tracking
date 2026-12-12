# Real-Time Object Detection & Tracking

A production-quality computer-vision application that detects and tracks objects
in a live webcam feed or an uploaded video, in real time. It pairs the
**YOLOv8** detector with the **Deep SORT** tracker and presents everything
through a clean, enterprise-style **Streamlit** dashboard.

> Developed for the **CodeAlpha AI Internship** — Task 4 (Object Detection &
> Tracking).

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [How It Works](#how-it-works)
- [Screenshots](#screenshots)
- [Troubleshooting](#troubleshooting)
- [Manual Test Checklist](#manual-test-checklist)
- [Future Improvements](#future-improvements)
- [Author & Acknowledgement](#author--acknowledgement)

---

## Overview

This project demonstrates a complete real-time perception pipeline:

1. **Detect** every object in a frame with a pre-trained YOLOv8 model.
2. **Track** each object across frames with Deep SORT, assigning a *persistent
   unique ID* that stays the same for the lifetime of the object.
3. **Annotate** the frame with bounding boxes, class labels, confidences and
   track IDs, using a distinct, stable colour per ID.
4. **Visualise** the annotated stream live in a Streamlit dashboard with live
   metrics, a per-class breakdown, and optional video recording.

The heavy lifting is fully modularised under `src/`, so the Streamlit UI
(`app.py`) and the OpenCV command-line runner (`main_cli.py`) share exactly the
same, well-tested pipeline.

---

## Features

- **Flexible video input** — webcam (by index) or uploaded video file
  (`mp4`, `avi`, `mov`, `mkv`).
- **Selectable detector** — `YOLOv8n` / `YOLOv8s` / `YOLOv8m`; weights download
  automatically on first run.
- **Tunable inference** — adjustable confidence threshold and IoU (NMS)
  threshold.
- **Class filtering** — restrict detection to any subset of the 80 COCO classes.
- **Persistent tracking** — Deep SORT gives every object a stable ID shown on its
  box, e.g. `person #12 0.87`, with a consistent colour per ID.
- **Motion trails** — optional fading trajectory behind each tracked object.
- **Live dashboard** — FPS, Objects in Frame, Unique Tracks, Frames Processed and
  Inference Time (ms) metric cards, plus a live per-class count table.
- **Recording & snapshots** — optionally save the annotated video to
  `outputs/` (with a download button) and capture PNG snapshots.
- **Graceful failure** — friendly messages for a missing/busy webcam, an
  unsupported file, or a model download failure. The app never shows a raw
  traceback.
- **Two front-ends** — the Streamlit web UI and a lightweight OpenCV-window CLI.

---

## Tech Stack

| Component        | Library / Version        | Role                                     |
| ---------------- | ------------------------ | ---------------------------------------- |
| Language         | Python 3.10 / 3.11       | Runtime                                  |
| Detection        | `ultralytics==8.3.40`    | Pre-trained YOLOv8 object detector       |
| Tracking         | `deep-sort-realtime==1.3.2` | Deep SORT multi-object tracker        |
| Video I/O        | `opencv-python==4.10.0.84` | Capture, drawing, video writing        |
| Web UI           | `streamlit==1.39.0`      | Dashboard / live streaming UI            |
| Numerics         | `numpy==1.26.4`          | Array maths                              |
| Imaging          | `Pillow==10.4.0`         | PNG snapshot encoding                    |
| Deep learning    | `torch==2.4.1` / `torchvision==0.19.1` | Model runtime (CPU build by default) |
| Matching         | `scipy==1.14.1`          | Hungarian assignment inside Deep SORT    |

No paid APIs are used. All model weights are downloaded automatically the first
time the app runs.

---

## Project Structure

```
CodeAlpha_ObjectDetectionTracking/
├── app.py                     # Streamlit UI (presentation + session orchestration only)
├── main_cli.py                # Optional OpenCV-window runner (no Streamlit)
├── src/
│   ├── __init__.py            # Package marker / module overview
│   ├── detector.py            # YOLOv8 wrapper -> Detection dataclasses
│   ├── tracker.py             # Deep SORT wrapper -> Track dataclasses (persistent IDs)
│   ├── video_source.py        # Safe webcam / file reader with guaranteed release
│   ├── annotator.py           # Drawing: boxes, labels, IDs, trails, FPS
│   └── utils.py               # FPS counter, colour palette, COCO class list
├── .streamlit/
│   └── config.toml            # Dark navy/slate theme + server settings
├── requirements.txt           # Pinned dependencies
├── README.md                  # This file
├── .gitignore                 # Ignores weights, outputs, venv, __pycache__
├── assets/                    # Screenshots (see Screenshots section)
└── outputs/                   # Annotated videos & snapshots written at runtime
```

---

## Installation

### 1. Get the code

```bash
git clone https://github.com/JayaSurya-29/CodeAlpha_ObjectDetectionTracking.git
cd CodeAlpha_ObjectDetectionTracking
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

> If PowerShell blocks the activation script, run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

**Windows (Command Prompt):**

```bat
python -m venv venv
venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> The first install downloads the PyTorch wheel (~200 MB), so it can take a few
> minutes. On first **run**, YOLOv8 downloads the selected weight file
> (`yolov8n.pt` by default) to the project folder.

---

## How to Run

### Option A — Streamlit web app (recommended)

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually <http://localhost:8501>), choose your
source in the sidebar and press **Start**.

### Option B — OpenCV command-line runner

```bash
# Default webcam
python main_cli.py --source 0

# A video file, medium model, and save the annotated output
python main_cli.py --source clip.mp4 --model m --conf 0.4 --save outputs/out.mp4
```

Press **`q`** or **`Esc`** in the window to quit. Run
`python main_cli.py --help` to see all options (`--iou`, `--max-age`,
`--n-init`, `--classes`, `--trail`, `--no-display`, ...).

---

## How It Works

The pipeline is a simple, linear flow — the same in both front-ends:

```
        ┌──────────────┐   ┌───────────────┐   ┌────────────────┐   ┌──────────────────┐
frame → │ Video source │ → │ YOLOv8 detect │ → │ Deep SORT      │ → │ Annotate & show  │
        │ (webcam/file)│   │ boxes+labels  │   │ assign IDs     │   │ boxes + IDs + FPS│
        └──────────────┘   └───────────────┘   └────────────────┘   └──────────────────┘
```

1. **Frame acquisition** — `VideoSource` reads a BGR frame from the webcam or
   video file (`src/video_source.py`).
2. **Detection** — `YOLODetector.detect()` runs YOLOv8 and converts the raw
   results into `Detection` objects in absolute pixel coordinates, applying the
   confidence / IoU thresholds and the optional class filter
   (`src/detector.py`).
3. **Tracking** — each detection is converted to the
   `[left, top, width, height]` format Deep SORT expects, plus a confidence and
   class name. `DeepSortTracker.update()` returns *confirmed* tracks, each with a
   persistent ID, a Kalman-filtered box and a stable colour
   (`src/tracker.py`).
4. **Annotation** — `Annotator.draw()` renders the bounding boxes, the
   `class #id conf` label, optional motion trails and the FPS overlay
   (`src/annotator.py`).
5. **Display** — the Streamlit UI converts BGR → RGB and streams the frame while
   updating the metric cards and the per-class table; the CLI shows a native
   OpenCV window instead.

### Design notes

- **Module boundaries** — the UI contains *no* computer-vision logic; all of it
  lives in `src/`, which makes the code testable and reusable.
- **Model caching** — the Streamlit app uses `st.cache_resource` so the YOLO
  model is loaded once and reused across reruns.
- **Clean start/stop** — the live panel runs inside an `@st.fragment`, and the
  Start/Stop buttons toggle its `run_every` interval, so **Stop** halts the loop
  cleanly.
- **Guaranteed cleanup** — captures and writers are always released via
  `try/finally`, even on error.

---

## Screenshots

> Replace the placeholders below with your own captures after running the app.

| Dashboard (running) | Sidebar controls |
| ------------------- | ---------------- |
| ![Dashboard](assets/dashboard.png) | ![Sidebar](assets/sidebar.png) |

| Tracking with IDs | Class count table |
| ----------------- | ----------------- |
| ![Tracking](assets/tracking.png) | ![Classes](assets/classes.png) |

To add your own screenshots: run the app, capture the window, save the images
into `assets/`, and update the paths above.

---

## Troubleshooting

**Webcam not found / "could not be opened"**
- Make sure no other application is using the camera (Zoom, Teams, another
  browser tab).
- On Windows: *Settings → Privacy & security → Camera* → enable
  "Let desktop apps access your camera".
- On macOS: *System Settings → Privacy & Security → Camera* → allow Terminal /
  your IDE.
- Try a different camera index in the sidebar (0, 1, 2, ...).

**Low FPS / laggy stream**
- Use the smallest model (`yolov8n`) — it is the default and by far the fastest.
- Lower the input resolution of your video, or reduce it at capture time.
- Enable GPU inference: install a CUDA build of PyTorch (see the note in
  `requirements.txt`), then YOLO and the Deep SORT embedder use the GPU
  automatically.
- Raise the confidence threshold to reduce the number of boxes drawn.

**PyTorch / torchvision install issues**
- Make sure you are on Python 3.10 or 3.11 and that `pip` is upgraded:
  `python -m pip install --upgrade pip`.
- For a clean install: `pip install torch==2.4.1 torchvision==0.19.1 --force-reinstall`.
- For GPU support, install from the CUDA index (example for CUDA 12.1):
  `pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121`.
- On Apple Silicon, the standard wheels include MPS acceleration.

**Model download fails**
- The app catches this and shows a friendly message instead of crashing.
- Check your internet connection, then retry — Ultralytics downloads
  `yolov8n.pt` into the project folder on first run. You can also download the
  `.pt` file manually and place it next to `app.py`.

**Output video won't play**
- The writer uses the `mp4v` codec. If your player refuses it, try VLC, or
  re-mux to H.264 with `ffmpeg -i out.mp4 -c:v libx264 out_h264.mp4`.

---

## Manual Test Checklist

Run through these after installation:

- [ ] **Webcam run** — select *Webcam*, press **Start**; boxes + IDs appear live
      and the FPS metric updates.
- [ ] **Video upload run** — select *Upload Video*, upload an `mp4`; the stream
      plays and ends cleanly at the end of the file.
- [ ] **Stop button** — press **Stop** while running; the stream halts and the
      badge switches to *Stopped*.
- [ ] **Class filter** — deselect e.g. everything except `person`; only people
      are boxed.
- [ ] **Save output** — enable *Save output video*, run, then use the
      **Download annotated video** button; open the file and confirm it plays.
- [ ] **Snapshot** — press **Save snapshot**; a PNG appears in `outputs/`.
- [ ] **Display toggles** — turn labels / confidence / IDs / FPS / trails on and
      off; each one takes effect immediately.
- [ ] **CLI** — `python main_cli.py --source 0` opens a window; `q` quits.
- [ ] **Error handling** — try an unused camera index; a friendly error appears
      and the app does not crash.

---

## Future Improvements

- Swap in a faster tracker (ByteTrack / OC-SORT) or a ReID-aware variant.
- Add instance segmentation (YOLOv8-seg) for pixel-accurate masks.
- Support RTSP / IP-camera streams and multi-camera grids.
- Add zone / line-crossing analytics and per-object dwell time.
- Export tracking data (IDs, trajectories, timestamps) to CSV / JSON.
- Bundle a Dockerfile and a one-command GPU deployment.
- Add unit tests for the detection→tracker box conversion and the annotator.

---

## Author & Acknowledgement

- **Author:** Paravada Jaya Surya (GitHub: [@JayaSurya-29](https://github.com/JayaSurya-29))
- **Acknowledgement:** Built for the **CodeAlpha AI Internship** program.

> Update the author name above before publishing.
