# Cognisense — Facial Landmark Mapping & Tracking

**Date:** 2026-12-09  
**Phase:** Phase 3 — Facial Landmark Mapping and Tracking  
**Modules:** `cognisense/landmarks.py`, `demo.py`

---

## 1. Model Selection & Compatibility Evaluation

Before choosing a backend for Python `3.13.7` on Windows (`win_amd64`), prebuilt package availability and build tooling were verified in `.venv`:

| Option | Compatibility on Python 3.13.7 (Windows x64) | Trade-Offs |
| :--- | :--- | :--- |
| **`dlib` (official PyPI package)** | **Incompatible without local C++ toolchain** — `pip install --only-binary=:all: dlib` returned `ERROR: No matching distribution found for dlib`, and neither `cmake` nor MSVC `cl` is installed on this machine. | Cannot be installed from source or binary directly. |
| **`dlib-bin==20.0.1.post1` (Selected)** | **Compatible** — provides a prebuilt `cp313-cp313-win_amd64` wheel (`2.8 MB`) with zero transitive dependencies; verified working with `numpy==2.4.6` and `opencv-python==4.13.0.92`. | Directly reuses the existing local `shape_predictor_68_face_landmarks.dat` (~`95.1 MiB`) with no extra model download and no OpenCV package conflicts. |
| **`mediapipe==1.3.0`** | Installs on Python 3.13, **but** pulls 18 dependencies including `opencv-contrib-python==5.1.0.95` (conflicting with pinned `opencv-python==4.13.0.92`), `sounddevice`, `matplotlib`, `absl-py`, and `flatbuffers`, and cannot load `.dat` models (requires downloading `face_landmarker.task`). | Heavy dependency footprint and OpenCV namespace conflict risk. |

### Observed CPU Benchmarks (`640x480` grayscale frame)
- Model load (`shape_predictor_68_face_landmarks.dat` + `dlib.get_frontal_face_detector()`): `1.081s` once at startup.
- `dlib` HOG detector at `0.5x` downscale (`320x240`, `upsample=0`): `6.57 ms` average.
- `dlib.shape_predictor` at `640x480`: `1.95 ms` average.

---

## 2. Architecture & Tracking Pipeline

All facial landmark logic is isolated in `cognisense/landmarks.py`, while `demo.py` preserves the existing `CameraCaptureWorker`, Haar Cascade detector, `FatigueTracker`, and CFI calculation untouched:

```text
CameraCaptureWorker (MSMF primary / DSHOW fallback, 640x480)
   │
   ▼
Grayscale frame
   ├─► Existing Haar face_cascade + eye_cascade ─► FatigueTracker (unchanged CFI/PERCLOS)
   └─► FacialLandmarkTracker.update(gray, fallback_face_boxes=faces)
         ├─ Primary detector: dlib HOG on 0.5x downscaled grayscale (largest face)
         ├─ Fallback box: largest Haar face box if dlib HOG misses (e.g. tilt/rotation)
         ├─ 68-point shape_predictor on full-resolution gray ROI
         ├─ validate_landmarks(): shape (68,2), finite check, in-bounds check & clamp
         └─ LandmarkSmoother: EMA (alpha=0.55) with jump reset (> 0.35 * face_width)
   │
   ▼
draw_facial_wireframe() [toggled via M/m without stopping calculations]
   │
   ▼
render_hud() + render_ear_panel() ─► cv2.imshow("Cognisense - Live Demo")
```

---

## 3. 68-Point Wireframe Regions

`draw_facial_wireframe()` connects standard iBUG 68-point contours using anti-aliased `cv2.polylines`:

| Region | Landmark Indices | Geometry |
| :--- | :--- | :--- |
| Jawline | `0..16` | Open polyline |
| Right eyebrow (subject right) | `17..21` | Open polyline |
| Left eyebrow (subject left) | `22..26` | Open polyline |
| Nose bridge | `27..30` | Open polyline |
| Nose contour | `[30, 31, 32, 33, 34, 35]` | Closed contour |
| Right eye (subject right) | `36..41` | Closed 6-point contour + corner/lid nodes |
| Left eye (subject left) | `42..47` | Closed 6-point contour + corner/lid nodes |
| Outer lips | `48..59` | Closed 12-point contour |
| Inner lips | `60..67` | Closed 8-point contour |
| Structural brow-nose bridges | `(21, 27)`, `(22, 27)` | Connecting wireframe struts |

---

## 4. Controls, Privacy & Limitations

- **Controls:** Press **`M`** (or `m`) to toggle the wireframe overlay on/off while keeping landmark tracking and EAR computation active; press **`Q`**, **`Esc`**, or **`X`** to exit.
- **Privacy:** Processing remains 100% local and in-memory (`LOCAL ONLY | NO DATA SENT`). No frames or landmarks are written to disk or transmitted externally.
- **Limitations:**
  - `dlib` HOG + 68-point ERT handles moderate head rotation (~±20° yaw) and falls back to Haar boxes when needed, but extreme profile poses, heavy occlusion, or strong eyeglasses glare can still cause temporary face loss (`NO FACE`).
  - Passing an OpenCV Haar bounding box (fallback path) to `dlib.shape_predictor` can exhibit slightly looser jawline/brow alignment than native `dlib` HOG boxes.
  - Because `dlib-bin` is a third-party repackaged wheel of `dlib 20.0.1`, future Python upgrades should re-verify wheel availability.
