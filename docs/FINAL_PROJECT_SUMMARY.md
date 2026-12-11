# Cognisense — Final Mini-Project Summary

**Date:** 2026-12-10  
**Project Root:** `<project-root>`  
**Python Environment:** `.venv\Scripts\python.exe` (`Python 3.13.7`)

---

## 1. Problem Being Addressed

Prolonged screen work, study sessions, and sleep deprivation degrade attention and increase visual/cognitive fatigue. Many commercial fatigue-monitoring systems require dedicated hardware or transmit video streams to remote servers, raising cost and privacy concerns. Cognisense explores a strictly local, real-time, laptop-webcam prototype that observes ocular and facial cues on-device without storing video or sending data over a network.

---

## 2. Project Objectives

1. Stabilize an existing OpenCV prototype into a reproducible, reliable Windows desktop application.
2. Separate camera acquisition from the Win32 GUI event loop so webcam latency never freezes the dashboard.
3. Add 68-point facial landmark tracking with a real-time wireframe overlay while reusing existing local model assets.
4. Compute calibrated Eye Aspect Ratio (EAR), temporal blink dynamics (count, rate, duration, sustained closure), and an experimental time-windowed eye-closure ratio separately from the legacy Cognitive Fatigue Index (CFI) score.
5. Provide reliable local launch/stop tooling, automated unit tests, and accurate documentation separating implemented capabilities from unvalidated heuristics and future work.

---

## 3. Actual Implemented Functionality

### Implemented & Integrated (`demo.py` + `cognisense/`)
- **Non-blocking webcam acquisition (`CameraCaptureWorker`):** Background capture thread using Windows Media Foundation (`cv2.CAP_MSMF`) as primary backend with DirectShow (`cv2.CAP_DSHOW`) fallback, rejecting `None`, empty, and completely black frames (`mean < 0.5`).
- **Dual-pipeline facial & ocular tracking:**
  - *Legacy Haar Cascade pipeline (`FatigueTracker`):* Frontal face + upper-face eye detection, face-loss exclusion, 10s/`30`-frame cold-start initialization (`COLLECTING DATA`), 60s rolling blink rate, Haar eye-non-detection PERCLOS proxy, and legacy CFI (`0–100`).
  - *68-point Facial Landmark & Wireframe pipeline (`FacialLandmarkTracker`, `cognisense/landmarks.py`):* Tracks one primary face (`0.5x` downscaled `dlib` HOG detector with Haar bounding-box fallback), extracts 68 landmarks, validates/clamps coordinates, applies EMA smoothing (`alpha = 0.55`) with jump reset, and draws connected contours (jawline, eyebrows, nose bridge/contour, eyes, outer/inner lips), toggleable via `M` / `m`.
  - *EAR & Temporal Blink State Machine (`EyeAspectRatioMonitor`, `TemporalBlinkAnalyzer`, `cognisense/ear.py`, `cognisense/blink.py`):* 45-frame median resting EAR calibration, dual-threshold hysteresis (`close_threshold` and `reopen_threshold`), `60–500 ms` ordinary blink detection, `SUSTAINED_CLOSURE` detection (`>= 500 ms`, excluded from ordinary blink count), rolling blinks/min, average & latest blink duration, and time-weighted experimental EAR eye-closure ratio (`closed_dt / valid_dt` over 60s).
- **Dual-panel OpenCV HUD:** Left `CognitiveSense` CFI/signals sidebar + top-right `EAR & BLINK TRACKER` card, with `LOCAL ONLY | NO DATA SENT` privacy behavior (in-memory only, zero network calls).
- **Desktop launch & process management (`scripts/`):** `scripts/launch_cognisense.ps1`, `scripts/stop_cognisense.ps1`, and Desktop shortcut `Cognisense - Launch.lnk` with duplicate-instance protection and timestamped stdout/stderr logs.

---

## 4. Technology Stack and Model Choices

| Component | Choice | Details |
| :--- | :--- | :--- |
| Language & Runtime | Python `3.13.7` (`.venv`) | Minimal pinned dependencies in `requirements.txt` |
| Computer Vision & UI | `opencv-python==4.13.0.92` | Camera I/O (`MSMF`/`DSHOW`), Haar cascades, HighGUI rendering |
| Numerical Math | `numpy==2.4.6` | Vectorized Euclidean distance, median baseline, array validation |
| Landmark Inference | `dlib-bin==20.0.1.post1` | Prebuilt `cp313-win_amd64` wheel chosen over source `dlib` (no CMake/MSVC installed) and `mediapipe` (pulls `opencv-contrib-python` 5.x conflict + 18 packages) |
| Face & Eye Cascades | `haarcascade_frontalface_default.xml` + OpenCV `haarcascade_eye.xml` | Legacy prototype detector preserved for `FatigueTracker` |
| Landmark Model | `shape_predictor_68_face_landmarks.dat` (~95.1 MiB) | Existing local ERT 68-point model reused without extra downloads |

---

## 5. System Architecture and Processing Pipeline

```text
Webcam (640x480, CAP_MSMF primary / CAP_DSHOW fallback)
   │
   ▼
CameraCaptureWorker (daemon thread, is_valid_frame filter, sequence lock)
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

---

## 6. Facial Landmark Tracking Methodology

- **Detector:** `dlib.get_frontal_face_detector()` runs on `0.5x` downscaled grayscale (`320x240`, `upsample=0`) selecting the largest face; if `dlib` HOG misses (e.g., moderate tilt/rotation), falls back to the largest OpenCV Haar face box.
- **Predictor & Validation:** `dlib.shape_predictor` extracts 68 `(x, y)` coordinates on the full `640x480` grayscale frame. `validate_landmarks()` checks shape `(68, 2)`, finiteness, and frame-bounds plausibility before clamping coordinates inside the frame.
- **Temporal Smoothing:** `LandmarkSmoother` applies EMA (`alpha = 0.55`) to reduce frame-to-frame jitter and resets immediately when face center displacement exceeds `0.35 * face_width` or when the face leaves the frame.

---

## 7. EAR Calculation and Calibration Methodology

- **6-Point EAR:** Computed independently for subject right eye (`36..41`) and left eye (`42..47`):
  $$\text{EAR} = \frac{\|p_1 - p_5\|_2 + \|p_2 - p_4\|_2}{2 \, \|p_0 - p_3\|_2}$$
- **Individual Baseline Calibration:** Collects `45` plausible open-eye `avg_ear` samples (`>= 0.12`, rejecting blink dips), computes `baseline_ear = median(samples)`, and derives:
  - `close_threshold = clamp(baseline_ear * 0.72, 0.14, 0.28)`
  - `reopen_threshold = max(close_threshold + 0.025, min(baseline_ear * 0.85, baseline_ear))`
- **Failure Safety:** If `300` calibration frames pass without `45` plausible samples, enters `CALIB_FAILED` rather than guessing thresholds.

---

## 8. Existing Fatigue Scoring and PERCLOS Limitations

- **Unvalidated CFI Heuristic:** The legacy CFI (`blink_score * 0.40 + perclos_score * 0.60`) and status strings (`GOOD SLEEP` / `MILD FATIGUE` / `POOR SLEEP`) are inherited prototype heuristics, not clinically validated fatigue or sleep-quality predictions.
- **Haar vs. EAR Separation:** `FatigueTracker` still uses Haar eye-box absence as a binary proxy; the newer EAR blink state machine and `eye_closure_ratio` (`closed_dt / valid_dt`) are displayed separately and intentionally **not** merged into CFI yet.
- **2D EAR Proxy Limits:** EAR approximates palpebral aperture from 2D landmarks and is **not** true eyelid-pupil coverage PERCLOS (P80); downward gaze, strong head pitch, eyeglasses glare, or extreme profile turns can still lower EAR or drop tracking.

---

## 9. Testing Performed and Actual Results

- **Automated Unit & Synthetic Sequence Tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`):**
  - **39/39 passed** across:
    - `tests/test_fatigue_tracker.py` (19 tests: face-loss exclusion, cold-start behavior, 60s windowing, cascade loading, `MSMF`/`DSHOW` validation/fallback, worker failure cleanup, exit keys, 480p/720p HUD smoke).
    - `tests/test_landmarks_and_ear.py` (9 tests: `.dat` model loading, missing/corrupt model errors, coordinate validation, EAR math, calibration, face-loss handling, EMA smoothing, wireframe/HUD rendering, worker integration).
    - `tests/test_temporal_blink.py` (11 tests: normal blink, consecutive blinks, sustained closure separation, threshold fluctuations/hysteresis, missing face/landmarks, irregular `dt` time-weighting, tracking-loss reset, window expiry, calibration failure, HUD rendering).
- **Compilation & Dependency Checks:**
  - `python -m py_compile` on all modules and tests exited `0`.
  - `python -m pip check` reported `No broken requirements found.`
- **Controlled Live-Camera & Launcher Smoke Checks (Isolated Tool Session):**
  - Controlled 10-frame `demo.main()` run: `MSMF` opened `640x480` in `2.07s`, `imshow` called `10` times, `waitKey` called `27` times, `WND_PROP_VISIBLE = 1.0`, window rect `(48, 71, 960, 540)`, exited `0` in `3.99s`.
  - `launch_cognisense.ps1` + duplicate prevention + `stop_cognisense.ps1` cycle verified `PID` creation, timestamped stdout/stderr logs, duplicate skip, and clean shutdown.
  - *Boundary note:* Automated tests use synthetic/mocked data, and live smoke checks ran in an isolated tool desktop rather than the interactive presenter desktop.

---

## 10. Current Limitations and Future Work

### Deliberately Deferred / Future Work
- Integrating validated EAR blink rate, blink duration, sustained closures, and closure ratio into a calibrated fatigue index (replacing Haar eye-box reliance).
- Empirical threshold tuning and evaluation against labeled real-world drowsiness datasets.
- Optional yawn / Mouth Aspect Ratio (MAR) or head-pose estimation (`solvePnP`) to compensate for downward gaze/pitch.
- Opt-in local session summary export (CSV/JSON without video storage) and non-intrusive break alerts.
