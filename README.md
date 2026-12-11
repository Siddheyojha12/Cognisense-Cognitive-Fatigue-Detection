# Cognisense

Local, real-time webcam prototype for facial landmark tracking, Eye Aspect Ratio (EAR) blink analysis, and cognitive fatigue monitoring on Windows.

---

## 1. Project Description

**Cognisense** (UI header: *CognitiveSense*) is a Python computer-vision mini-project that monitors ocular cues locally from a laptop webcam without cloud services, network telemetry, or video recording.

It combines:
- A stabilized legacy **Haar Cascade** face/eye pipeline (`FatigueTracker`) producing an experimental Cognitive Fatigue Index (`CFI`).
- A modular **68-point facial landmark wireframe** and **calibrated EAR temporal blink analyzer** (`FacialLandmarkTracker`, `EyeAspectRatioMonitor`, `TemporalBlinkAnalyzer`) running alongside the legacy pipeline for live visual validation.

---

## 2. Problem Statement

Extended screen exposure, study sessions, and sleep deprivation degrade alertness and increase visual/cognitive fatigue. Many camera-based monitoring tools rely on proprietary hardware, transmit video frames off-device, or suffer from naive computer-vision failure modes (such as treating missing-face frames as closed eyes or flagging fatigue at cold start before any blinks occur). Cognisense addresses this by running strictly on-device with explicit missing-face gating, baseline calibration, non-blocking camera capture, and transparent separation between experimental heuristics and validated metrics.

---

## 3. Features

- **Non-blocking webcam pipeline (`CameraCaptureWorker`):** Dedicated background capture thread using Windows Media Foundation (`CAP_MSMF`) as primary backend with DirectShow (`CAP_DSHOW`) fallback, rejecting `None`, empty, and black frames (`mean < 0.5`).
- **68-point facial landmark wireframe (`cognisense/landmarks.py`):** Tracks one primary face (`0.5x` downscaled `dlib` HOG detector with Haar bounding-box fallback), clamps coordinates, smooths jitter via EMA (`alpha = 0.55`) with head-jump reset, and draws jawline, eyebrows, nose, eyes, and lips (`M` key toggles wireframe without pausing calculations).
- **Calibrated EAR & hysteresis blink state machine (`cognisense/ear.py`, `cognisense/blink.py`):**
  - 45-frame median resting baseline calibration (with `CALIB_FAILED` safety at `300` attempts).
  - Left, right, and average 6-point EAR (`36..41`, `42..47`).
  - Dual-threshold hysteresis (`close_threshold` and `reopen_threshold`) separating ordinary blinks (`60–500 ms`) from sustained eye closures (`>= 500 ms`, `SUSTAINED_CLOSURE`).
  - Rolling blinks/min, average & latest blink duration, and time-weighted experimental EAR eye-closure ratio (`closed_dt / valid_dt` over `60s`), excluding missing-face/landmark intervals.
- **Preserved legacy fatigue dashboard (`FatigueTracker`):** Cold-start initialization gate (`COLLECTING DATA` until `>= 30` frames and `>= 10s` tracked time), face-loss exclusion, `60s` sliding window, and legacy `CFI` score (`0–100`) kept separate from experimental EAR metrics.
- **Clean local launcher & shutdown (`scripts/`):** Duplicate-instance protection, timestamped stdout/stderr logs, and clean camera release on `Q`, `Esc`, window `X`, or `stop_cognisense.ps1`.

---

## 4. System Architecture

```text
Webcam (640x480, CAP_MSMF primary / CAP_DSHOW fallback)
   │
   ▼
CameraCaptureWorker (background thread, is_valid_frame filter, sequence lock)
   │
   ▼  (latest valid frame only; stale frames skipped)
Main GUI Loop (demo.py)
   ├─► Haar face_cascade + eye_cascade ─► FatigueTracker ─► Legacy CFI & PERCLOS (proxy)
   └─► FacialLandmarkTracker (0.5x dlib HOG + Haar fallback, 68-pt predictor, EMA)
         ├─► draw_facial_wireframe() [toggled via M]
         └─► TemporalBlinkAnalyzer (45-frame EAR calibration, hysteresis, 60s window)
   │
   ▼
render_hud() + render_ear_panel() ─► cv2.imshow("Cognisense - Live Demo") + cv2.waitKey()
```

### Repository Layout
```text
Cognisense/
├── demo.py                              # Entry point, capture worker, legacy FatigueTracker, HUD
├── cognisense/
│   ├── __init__.py
│   ├── landmarks.py                     # 68-point tracking, EMA smoothing, wireframe rendering
│   ├── ear.py                           # 6-point EAR computation & 45-frame calibration
│   └── blink.py                         # Hysteresis blink state machine & closure ratio
├── scripts/
│   ├── launch_cognisense.ps1            # Persistent launcher with duplicate-instance guard & logs
│   └── stop_cognisense.ps1              # Targeted shutdown for demo.py
├── tests/
│   ├── test_fatigue_tracker.py          # 19 tests (FatigueTracker, camera backends, HUD, exit)
│   ├── test_landmarks_and_ear.py        # 9 tests (model load, validation, EAR, smoothing, loop)
│   └── test_temporal_blink.py           # 11 tests (blinks, sustained closure, windowing, loss)
├── docs/                                # Technical audit, methodology, setup, and demo checklist
├── haarcascade_frontalface_default.xml  # OpenCV Haar frontal face cascade
├── requirements.txt                     # Pinned Python dependencies
└── .gitignore
```

---

## 5. Technology Stack

| Component | Package / Asset | Purpose |
| :--- | :--- | :--- |
| Language | Python `3.13.7` | Core runtime |
| Computer Vision & UI | `opencv-python==4.13.0.92` | Camera I/O (`MSMF`/`DSHOW`), Haar cascades, HighGUI window |
| Numerical Math | `numpy==2.4.6` | Euclidean distances, median calibration, array validation |
| Landmark Detection | `dlib-bin==20.0.1.post1` | Prebuilt Python 3.13 Windows wheel for `dlib` HOG + 68-pt ERT |
| Landmark Model | `shape_predictor_68_face_landmarks.dat` | Local 68-point facial landmark predictor *(not tracked in Git)* |
| Face/Eye Cascades | `haarcascade_frontalface_default.xml` + OpenCV `haarcascade_eye.xml` | Legacy `FatigueTracker` detectors |

---

## 6. Installation Instructions (Windows)

1. **Clone the repository and enter the project directory:**
   ```powershell
   git clone <your-repo-url>
   cd Cognisense
   ```
2. **Create and activate a Python 3.13 virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
4. **Download the 68-point landmark model:**
   Follow [docs/MODEL_SETUP.md](docs/MODEL_SETUP.md) to place `shape_predictor_68_face_landmarks.dat` in the project root.

---

## 7. How to Run Cognisense

### Direct Run
```powershell
.\.venv\Scripts\python.exe demo.py
```

### Launcher & Stop Scripts (Windows PowerShell)
- **Start (prevents duplicate instances and logs to `logs/`):**
  ```powershell
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\launch_cognisense.ps1"
  ```
- **Stop cleanly:** Press **`Q`**, **`Esc`**, or click **`X`** on the window, or run:
  ```powershell
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\stop_cognisense.ps1"
  ```
- **Wireframe toggle:** Press **`M`** in the live window to show/hide the facial wireframe without stopping EAR or blink tracking.

---

## 8. Testing Instructions

Run the full automated unit and synthetic sequence test suite (`39` tests across 3 test modules):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run Python bytecode compilation and dependency integrity checks:

```powershell
.\.venv\Scripts\python.exe -m py_compile demo.py cognisense\__init__.py cognisense\landmarks.py cognisense\ear.py cognisense\blink.py
.\.venv\Scripts\python.exe -m pip check
```

*(Note: Automated tests use synthetic landmark sequences and mocked `VideoCapture` objects; they verify deterministic logic and error handling, not real-world clinical accuracy.)*

---

## 9. Demonstration Instructions

See [docs/FINAL_DEMO_CHECKLIST.md](docs/FINAL_DEMO_CHECKLIST.md) for the complete presenter script, including:
1. Closing competing camera apps and confirming a clean process state via `scripts/stop_cognisense.ps1`.
2. Holding normal open-eye posture for ~2 seconds during the 45-frame EAR calibration phase.
3. Demonstrating the 68-point wireframe toggle (`M`), normal blinks vs. sustained closure (`>= 500 ms`), face-loss exclusion (`NO FACE` / `UNAVAILABLE`), and local privacy (`LOCAL ONLY | NO DATA SENT`).

---

## 10. Limitations

- **Heuristic metrics only:** Neither the legacy `CFI` score (`GOOD SLEEP` / `MILD FATIGUE` / `POOR SLEEP`) nor the experimental `eye_closure_ratio` is a clinically validated sleep or PERCLOS (P80) measurement.
- **2D EAR sensitivity:** Strong downward gaze, steep head pitch, extreme profile angles, or intense eyeglasses glare can lower apparent EAR or temporarily interrupt `dlib`/Haar face detection.
- **Haar eye detection limits:** The legacy `FatigueTracker` still relies on binary `haarcascade_eye.xml` detection; EAR metrics are intentionally kept separate pending real-world evaluation.
- **Windows-centric launcher:** PowerShell launcher scripts and `CAP_MSMF`/`CAP_DSHOW` camera ordering target Windows; non-Windows hosts fall back to OpenCV's default backend.

---

## 11. Future Scope

- Replace Haar eye-box presence inside `FatigueTracker` with calibrated EAR blink dynamics and closure ratio once validated on labeled video data.
- Add head-pose estimation (`solvePnP`) and Mouth Aspect Ratio (MAR) yawn cues to handle off-axis gaze and multi-signal fatigue estimation.
- Add opt-in local session summaries (CSV/JSON without storing video frames) and configurable fatigue/break notifications.

---

## Additional Documentation
- [Final Project Summary](docs/FINAL_PROJECT_SUMMARY.md)
- [Final Demo Checklist](docs/FINAL_DEMO_CHECKLIST.md)
- [68-Point Model Setup & Licensing](docs/MODEL_SETUP.md)
- [Facial Landmark Tracking](docs/FACE_LANDMARK_TRACKING.md)
- [EAR Methodology](docs/EAR_METHODOLOGY.md)
- [Blink Detection](docs/BLINK_DETECTION.md)
- [Eye-Closure Analysis](docs/EYE_CLOSURE_ANALYSIS.md)
- [Technical Project Audit](docs/PROJECT_AUDIT.md)
