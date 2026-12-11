# Cognisense — Technical Project Audit

**Audit Date:** 2026-12-09  
**Workspace:** `<project-root>`  
**Audit Scope:** Read-only discovery, static code inspection, environment verification, and documentation. No application code, models, or dependencies were modified.

---

## 1. Project Overview

**Cognisense** (referred to as `"CognitiveSense"` in the UI and `"Sleep quality inference"` in the subtitle) is an early-stage, single-script Python computer-vision prototype intended to estimate cognitive fatigue / sleep quality in real time from a webcam feed.

At its current stage, the repository consists of a single 172-line OpenCV prototype (`demo.py`), two model/cascade files (`haarcascade_frontalface_default.xml` and an unused `shape_predictor_68_face_landmarks.dat`), and a relocated Python 3.13 virtual environment (`venv/`). There is no package structure, configuration system, dependency manifest, test suite, or prior documentation.

---

## 2. Existing Architecture

The entire application lives in `demo.py` as a synchronous, single-threaded procedural loop combining camera capture, computer vision, metric calculation, fatigue scoring, and GUI rendering:

```text
Webcam (cv2.VideoCapture(0), 1280x720)
   │
   ▼
Grayscale conversion (cv2.cvtColor)
   │
   ▼
Face Detection: Haar Cascade (haarcascade_frontalface_default.xml)
   │  └─ Takes faces[:1] only
   ▼
Eye Detection: Haar Cascade (cv2.data.haarcascades + haarcascade_eye.xml)
   │  └─ Runs on upper half of face ROI; eyes_detected = (len(eyes) >= 2)
   ▼
Temporal State Tracking (module-level globals)
   ├─ eye_history: deque(maxlen=90) of 1/0 per frame
   └─ blink_times: deque(maxlen=200) of {'t', 'dur'} on False->True (50 < dur_ms < 600)
   │
   ▼
Metrics & Heuristic Scoring
   ├─ blink_rate = blinks in last 60s / min(elapsed, 60) * 60  (if elapsed > 2s)
   ├─ perclos    = 1.0 - mean(eye_history)                     (if len > 10 frames)
   └─ cfi        = int((max(0, 1 - blink_rate/20)*0.40 + min(perclos/0.25, 1.0)*0.60) * 100)
   │
   ▼
OpenCV HighGUI Dashboard ("CognitiveSense — Live Demo")
   └─ Translucent 360px sidebar + live video + eye/face overlays; 'q' to quit
```

### Computer Vision Stack Check
- **In use:** OpenCV (`cv2`) Haar Cascade classifiers only (`haarcascade_frontalface_default.xml` and `haarcascade_eye.xml`).
- **Not in use:** MediaPipe is not installed and not imported. `dlib` is not installed and not imported, although `shape_predictor_68_face_landmarks.dat` is present in the project root.

---

## 3. File-by-File Breakdown

| Path | Size | Status | Purpose & Observations |
| :--- | :--- | :--- | :--- |
| `demo.py` | 6,971 B (172 lines) | Active (AST valid) | Monolithic prototype implementing webcam capture, Haar face/eye detection, blink counting, PERCLOS approximation, CFI scoring, and OpenCV HUD overlay. |
| `haarcascade_frontalface_default.xml` | 930,127 B | Active (loaded via CWD) | Intel/OpenCV 24x24 frontal face Haar cascade. SHA-256 (`0F7D4527844EB514D4A4948E822DA90FBB16A34A0BBBBC6ADC6498747A5AAFB0`) is byte-identical to `venv/Lib/site-packages/cv2/data/haarcascade_frontalface_default.xml`. |
| `shape_predictor_68_face_landmarks.dat` | 99,693,937 B (~95.1 MiB) | **Unused / Orphaned** | Standard `dlib` 68-point facial landmark predictor model (`FBDC2CB80EB9AA7A758672CBFDDA32BA6300EFE9B6E6C7A299FF7E736B11B92F`). Not referenced in `demo.py`; `dlib` is not installed in `venv`. |
| `venv/` | Directory | Partially broken (relocated) | Python 3.13.7 virtual environment originally created at `<previous-user-home>\cogfatigue\venv` (per `venv/pyvenv.cfg`). `python.exe` works, while `pip.exe`, `activate`, and `activate.bat` contain stale paths. |

### Missing Standard Project Files
- No `requirements.txt`, `pyproject.toml`, `setup.py`, or `Pipfile`.
- No `.gitignore`, `README.md`, `LICENSE`, configuration files, datasets, or test files (`tests/`).
- No `.git` repository exists in `<project-root>` at the time of this initial audit.

---

## 4. Dependencies and Environment Status

### Python & Virtual Environment
- **Python version in `venv`:** `Python 3.13.7` (`include-system-site-packages = false`).
- **Relocation artifacts:** `venv/pyvenv.cfg` records `command = <python-exe> -m venv <previous-user-home>\cogfatigue\venv`.
  - `.\venv\Scripts\python.exe` and `.\venv\Scripts\python.exe -m pip` execute normally.
  - `.\venv\Scripts\pip.exe` exits immediately with code `1` and no output (stale launcher shebang).
  - `venv/Scripts/activate` and `venv/Scripts/activate.bat` hardcode `VIRTUAL_ENV=<previous-user-home>\cogfatigue\venv`. (`venv/Scripts/Activate.ps1` dynamically resolves `$VenvDir`.)

### Installed Packages in `venv` (`python -m pip list`)

| Package | Version | Used by `demo.py`? | Notes |
| :--- | :--- | :--- | :--- |
| `opencv-python` | `4.13.0.92` | Yes (`import cv2`) | Loads cascades cleanly (`empty() == False`). |
| `opencv-contrib-python` | `4.13.0.92` | No (shares `cv2` namespace) | **Hazard:** Installing both `opencv-python` and `opencv-contrib-python` in the same environment overwrites/conflicts inside `cv2/`. |
| `numpy` | `2.4.6` | **Imported, unused** | Imported on line 2 (`import numpy as np`), never referenced in `demo.py`. |
| `scipy` | `1.17.1` | No | Commonly used for Euclidean distance / EAR landmark math, currently unused. |
| `matplotlib` | `3.10.9` | No | Unused. |
| `pillow` | `12.2.0` | No | Unused. |
| `sounddevice` | `0.5.5` | No | Unused (capable of audio I/O; transitive dependency pattern matches `mediapipe`). |
| `absl-py` | `2.4.0` | No | Unused (typical `mediapipe` dependency). |
| `flatbuffers` | `25.12.19` | No | Unused (typical `mediapipe` dependency). |
| `certifi`, `cffi`, `contourpy`, `cycler`, `fonttools`, `kiwisolver`, `packaging`, `pip`, `pycparser`, `pyparsing`, `python-dateutil`, `six` | Various | No | Standard/transitive packages (`pip 26.1.1`, etc.). |

### Missing / Uninstalled CV Dependencies
- `dlib`: **Not installed** (despite `shape_predictor_68_face_landmarks.dat` being present). Note that `dlib` often lacks prebuilt wheels for Python 3.13 on Windows and requires CMake/C++ build tools if compiled from source.
- `mediapipe`: **Not installed** (transitive artifacts such as `absl-py`, `flatbuffers`, `sounddevice`, `matplotlib`, `opencv-contrib-python` suggest an earlier attempt or removal).

---

## 5. Implemented Features

Verification basis: static inspection of `demo.py`, AST parsing (`ast.parse`), and direct import/cascade loading checks in `.\venv\Scripts\python.exe`. **Live webcam execution (`cv2.VideoCapture(0)` / `cv2.imshow`) was not run during this read-only audit.**

| Feature | Implementation Location | Verification Status | Notes |
| :--- | :--- | :--- | :--- |
| Webcam capture setup | `demo.py:34-36` | Inspected (not live-tested) | Opens device `0`, requests `1280x720`. No `cap.isOpened()` check. |
| Frontal face detection | `demo.py:7, 48-57` | Cascade load verified; runtime inferred | Uses `haarcascade_frontalface_default.xml` on full grayscale frame (`faces[:1]`). |
| Eye region detection | `demo.py:8-10, 59-74` | Cascade load verified; runtime inferred | Uses `haarcascade_eye.xml` on upper half of face; draws green circles on `eyes[:2]`. |
| Blink event counting | `demo.py:79-89` | Inspected (fragile logic) | Counts `eyes_detected` transitions (`True -> False -> True`) lasting `50 < dur_ms < 600`. |
| 60s rolling blink rate | `demo.py:92-95` | Inspected (flawed cold start) | Computes blinks/min over last 60s once `elapsed > 2`s. |
| PERCLOS approximation | `demo.py:16, 77, 97-101` | Inspected (flawed logic) | `1.0 - sum(eye_history)/len(eye_history)` over last 90 frames when `len > 10`. |
| CFI score & status label | `demo.py:22-25, 103-111` | Inspected (unvalidated formula) | Combines `blink_score` (40%) and `perclos_score` (60%) into 0–100 score and 3 status bands. |
| OpenCV HUD dashboard | `demo.py:27-31, 113-168` | Inspected (not live-tested) | Renders translucent sidebar, CFI bar, 5 signal bars, session timer, privacy badge, `'q'` exit. |

---

## 6. Incomplete Features

1. **68-Point Facial Landmark / Eye Aspect Ratio (EAR) Pipeline:** `shape_predictor_68_face_landmarks.dat` (~95 MB) and `scipy` are present in the workspace/venv, indicating intent to compute geometric landmarks/EAR, but no landmark detector is installed or integrated.
2. **Blink Duration Analytics:** `demo.py:85` stores `'dur': dur_ms` in each `blink_times` dictionary, but `dur` is never read, averaged, displayed, or used in CFI scoring (e.g., to detect prolonged microsleeps).
3. **Sleep Quality Inference:** The UI subtitles the tool `"Sleep quality inference"` and labels CFI bands `"GOOD SLEEP"` / `"MILD FATIGUE"` / `"POOR SLEEP"`, yet there is no sleep-history input, baseline calibration, or validated sleep-prediction model.
4. **Unused Variables / Partial Drawing Code:**
   - `roi_color = frame[fy:fy+fh//2, fx:fx+fw]` (`demo.py:61`) is sliced and never used.
   - `face_color` (`demo.py:137`) is computed (`green`/`red`) and never passed to `draw_bar` or `putText` (the face metric bar uses hardcoded `(80, 160, 255)`).
   - `import numpy as np` (`demo.py:2`) is never used.

---

## 7. Bugs and Technical Limitations

### Critical Logic & Mathematical Bugs
1. **Missing-Face Frames Corrupt PERCLOS and CFI (`demo.py:52, 77`):**
   - `eyes_detected` defaults to `False` before the face loop. When `len(faces) == 0`, `eye_history.append(0)` still runs.
   - Looking away, leaning out of frame, poor lighting, or brief face-detector misses are recorded as "eyes closed," driving `perclos` toward `100%` and pushing `CFI` to `60–100` (`"POOR SLEEP"`).
2. **Cold-Start False Fatigue Penalty (`demo.py:95, 104`):**
   - After `2` seconds (`elapsed > 2`), before the user has blinked (or with very low initial blink count), `blink_rate == 0`.
   - `blink_score = max(0, 1 - 0 / 20) * 0.40 = 0.40`, immediately producing `CFI = 40` (`"MILD FATIGUE"`) even when the user is fully alert with eyes open.
3. **Questionable Blink-Rate Polarity & Unvalidated CFI Formula (`demo.py:104-106`):**
   - `max(0, 1 - blink_rate / 20) * 0.40` assumes higher blink rates are strictly healthier (saturation at 20/min) and low blink rates always indicate fatigue. While visual concentration reduces blink rate, drowsiness/fatigue often presents with **elevated** blink frequency and **increased blink duration** / slow eyelid closures—neither of which is modeled.
   - No baseline calibration exists; normal resting blink rates vary substantially across individuals and tasks.
4. **Frame-Count PERCLOS Instead of Time-Windowed PERCLOS (`demo.py:16, 98-99`):**
   - `deque(maxlen=90)` assumes a steady 30 FPS (~3 seconds). On slower hardware or webcams running at 10–15 FPS, 90 frames spans 6–9 seconds, and clinical/automotive PERCLOS typically evaluates 1–3 minute windows of continuous percentage eyelid closure (e.g., P80: pupil >=80% covered), not binary Haar detection failures.
5. **Active-Time vs. Wall-Clock Denominator (`demo.py:94`):**
   - `elapsed = min(now - session_start, 60)` uses total wall-clock elapsed time rather than face-tracked duration, further skewing `blink_rate` downward if the user steps away.

### Computer Vision Reliability Limitations
6. **Haar Cascade Fragility (`demo.py:48, 63`):**
   - `haarcascade_eye.xml` is an open-eye binary classifier; it fails under eyeglasses glare, off-angle head poses, shadows, or partial occlusion, and frequently produces false positives on eyebrows, nostrils, or glasses rims.
   - Requiring `len(eyes) >= 2` (`demo.py:67`) with no left/right spatial validation means detecting two boxes on one eye counts as "both eyes open," while losing detection on one eye counts as "eyes closed" and can trigger false blink transitions.
   - Haar detection cannot measure partial eyelid droop (EAR), so drowsiness before full eye closure goes unmeasured.
7. **Frame-Rate Sensitivity of Blink Detection (`demo.py:84`):**
   - Valid blinks are gated by `50 < dur_ms < 600`. If frame processing drops below ~15 FPS (frame step >67 ms), fast blinks (100–150 ms) may be skipped entirely or fall outside the window; conversely, single-frame Haar detector flicker at ~10–15 FPS (66–100 ms gap) will be falsely counted as a blink.

### Reliability, Path, and Performance Issues
8. **CWD-Dependent Relative Model Path (`demo.py:7`):**
   - `cv2.CascadeClassifier("haarcascade_frontalface_default.xml")` fails silently (creating an empty classifier) if `demo.py` is launched from any working directory other than `<project-root>`, crashing on line 48 (`detectMultiScale`). Meanwhile, line 9 uses `cv2.data.haarcascades`.
9. **No Startup Validation (`demo.py:7-10, 34`):**
   - Missing `face_cascade.empty()` / `eye_cascade.empty()` checks and missing `cap.isOpened()` check; if no camera is available, `demo.py` exits immediately printing `"Session complete. Total blinks: 0"` with no error message.
10. **CPU Performance Bottlenecks (`demo.py:35-36, 48, 114-116`):**
    - Running `detectMultiScale` on full `1280x720` grayscale frames on every loop iteration is expensive on CPU compared to downscaled detection frames.
    - `overlay = frame.copy()` and `cv2.addWeighted` copy and blend the entire `1280x720` BGR frame every iteration instead of slicing only the `360px` sidebar region (`frame[:, :360]`).
11. **Dual OpenCV Package Conflict Risk:**
    - Both `opencv-python` and `opencv-contrib-python` (`4.13.0.92`) are installed in `venv`, which can cause broken installations upon upgrades/uninstalls.

---

## 8. Privacy Assessment

### Current Behavior (Verified in `demo.py`)
- **No external data transmission:** `demo.py` imports only `cv2`, `numpy`, `time`, and `collections.deque`. There are no HTTP clients, sockets, telemetry SDKs, analytics hooks, or cloud API calls.
- **No persistent storage:** Frames, cropped face images, metrics, and blink logs remain solely in volatile RAM and are discarded on exit. No `cv2.imwrite`, `VideoWriter`, or file writes occur.
- The UI badge `"LOCAL ONLY | NO DATA SENT"` (`demo.py:158`) accurately reflects `demo.py`'s current behavior.

### Remaining Privacy Gaps to Address Before Broader Use
- **Immediate camera activation without consent/preview gate:** `cv2.VideoCapture(0)` begins capturing immediately on launch with no explicit user confirmation or camera-device selection.
- **Unused audio-capable dependency in `venv`:** `sounddevice` is installed in `venv` (though unused by `demo.py`); unused hardware-access packages should be removed when cleaning dependencies.
- **Future logging guardrails:** Any future addition of session history, CSV/SQLite export, or calibration profiles should keep raw video frames unstored and restrict persistence to anonymized summary metrics with explicit opt-in.

---

## 9. Recommended Fixes

### Immediate / Quick Fixes (Preserving Current Prototype Architecture)
1. **Gate PERCLOS & blink state on `len(faces) > 0`:** Only append to `eye_history`, update blink transitions, and accumulate tracked seconds when a face is actively detected; freeze/decay or mark metrics `"PAUSED (NO FACE)"` otherwise.
2. **Fix cold-start CFI bias:** Require a minimum warm-up period (e.g., 15–30s of tracked face time) before scoring blink rate, or display `"CALIBRATING"` instead of defaulting `blink_score` to `0.40`.
3. **Fix cascade loading path & startup checks:** Load `haarcascade_frontalface_default.xml` via `cv2.data.haarcascades` (or `Path(__file__).resolve().parent`), validate `not cascade.empty()`, and check `cap.isOpened()` with a clear error message.
4. **Clean up UI/performance hotspots:** Blend only the `frame[:, :360]` ROI for the sidebar, run Haar detection on a downscaled copy (e.g., 640x360) and scale coordinates back, apply `face_color` to the Face status indicator, and remove unused `numpy` / `roi_color`.
5. **Reconstruct clean `venv` & `requirements.txt`:** Recreate the virtual environment cleanly in `<project-root>\venv` (fixing `pip.exe` and `activate*` scripts), remove conflicting `opencv-contrib-python` and unused packages, and pin dependencies in `requirements.txt`.

### Core Computer Vision & Scoring Fixes
6. **Replace Haar eye detection with facial landmark EAR:** Use a landmark detector compatible with Python 3.13 (either MediaPipe Face Landmarker if supported on target Python version, OpenCV FaceMark/YuNet+LBF, or a Python 3.13-compatible `dlib` wheel to leverage the existing `shape_predictor_68_face_landmarks.dat`) to compute continuous left/right Eye Aspect Ratio (EAR) instead of binary Haar eye-box counts.
7. **Use time-based PERCLOS and blink duration:** Compute PERCLOS over a sliding time window (e.g., 60s) using timestamped samples rather than a fixed 90-frame deque, and incorporate mean blink duration / prolonged closure (>400–500 ms) into fatigue scoring.
8. **Revise CFI formula & terminology:** Replace `"GOOD SLEEP"` / `"POOR SLEEP"` with accurate real-time cognitive/ocular fatigue labels (e.g., `"ALERT"`, `"MILD FATIGUE"`, `"HIGH FATIGUE"`), add an initial baseline calibration step, and validate the scoring weights against recorded test videos.

---

## 10. Prioritized Development Roadmap

| Priority | Phase | Objectives |
| :--- | :--- | :--- |
| **P0** | **Stabilize Environment & Prototype** | Add `requirements.txt` and `.gitignore`; rebuild `venv` cleanly (resolve dual OpenCV packages and stale `cogfatigue` paths); fix relative cascade path, startup checks (`isOpened`, `empty()`), and no-face PERCLOS/cold-start bugs in `demo.py`. |
| **P1** | **Modularize & Add Test Harness** | Split `demo.py` into clean modules (`capture.py`, `detector.py`, `metrics.py`, `ui.py`, `config.py`); add support for `--video <path>` input so detection and metrics are reproducible without a live webcam; add unit tests for blink, PERCLOS, and CFI math. |
| **P2** | **Upgrade Eye & Fatigue Detection** | Transition from Haar eye boxes to facial landmarks + Eye Aspect Ratio (EAR) using either a Python-compatible landmark backend (evaluating `dlib` + existing `.dat` vs. MediaPipe/ONNX); implement time-windowed PERCLOS, blink-duration/microsleep tracking, and head-pose/face-presence gating. |
| **P3** | **Calibration & Validated Scoring** | Add a short per-user baseline calibration phase (resting EAR and blink rate); revise CFI formula and status labels to reflect real-time fatigue accurately; benchmark FPS and detection stability across lighting/eyeglasses conditions. |
| **P4** | **UX, Alerts & Opt-in Session Insights** | Add non-intrusive fatigue/break alerts, optional opt-in local CSV/JSON summary logging (no video saved), FPS/diagnostic indicators, and optional yawn (MAR) / head-nod cues. |
