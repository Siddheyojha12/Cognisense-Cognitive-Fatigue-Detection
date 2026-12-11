# Cognisense — Phase 2 Changelog (Core Prototype Repair)

**Date:** 2026-12-09  
**Workspace:** `<project-root>`  
**Phase:** Phase 2 — Core Prototype Repair

---

## 1. Problems Fixed

1. **Missing-Face Frames Polluting PERCLOS & Blink State (`demo.py`):**
   - Previously, `eyes_detected` defaulted to `False` and `eye_history.append(0)` executed even when `len(faces) == 0`, treating absent faces as closed eyes.
   - `FatigueTracker.update()` now excludes frames where `face_detected=False` from `observations`, clears `_eyes_open_prev` and `_closed_start`, and stops accumulating active tracked time (`_last_face_time = None`) during face loss.
   - Temporary face loss neither increases PERCLOS nor creates false blink counts across the gap.
2. **Cold-Start Fatigue Misclassification:**
   - Previously, after `2` seconds with `0` blinks, `blink_score` evaluated to `0.40` (`CFI = 40`, `"MILD FATIGUE"`).
   - Added a neutral initialization phase (`"COLLECTING DATA"`, `cfi=None`, `perclos=None`) until both `min_valid_observations` (`30` face-detected frames) and `min_tracked_seconds` (`10.0`s of active face tracking) are satisfied.
   - Added `blink_warmup_sec` (`30.0`s): during early startup when `0` blinks have occurred, `blink_score` remains `0.0` rather than penalizing normal startup blink absence as fatigue.
3. **PERCLOS Window & Eye-State Ambiguity:**
   - Replaced the un-timestamped 90-frame `eye_history` deque with a timestamped sliding window (`observation_window_sec = 60.0`) containing only valid face-detected observations (`EyeObservation`).
   - Distinguished unavailable eye state (`"UNAVAILABLE"`, shown as `"N/A (NO FACE)"` in the UI) from face-present eye non-detection (`"NOT_DETECTED"`, shown as `"NO"`) and detected eyes (`"DETECTED"`, shown as `"YES"`).
   - Labeled the HUD metric `"PERCLOS (proxy)"` to reflect that Haar Cascade non-detection is a binary detection proxy, not true eyelid closure measurement.
4. **Hardcoded Thresholds & Magic Numbers:**
   - Consolidated all detection, windowing, blink, scoring, and UI layout parameters into the `FatigueConfig` dataclass.
5. **Camera, Path, and Classifier Error Handling:**
   - Added `resolve_cascade_path()` using `Path(__file__).resolve().parent` with `cv2.data.haarcascades` fallback so `demo.py` works from any working directory.
   - Added `_load_single_cascade()` and `load_cascades()` checking `cascade.empty()` and catching OpenCV XML parse errors (`cv2.error`, `SystemError`).
   - Added `cap.isOpened()` validation in `main()`, graceful frame-read failure handling, and a `try ... finally` block guaranteeing `cap.release()` and `cv2.destroyAllWindows()`.
   - Guarded execution behind `if __name__ == "__main__":` so `demo.py` can be safely imported by tests without opening the webcam.
6. **Minor Rendering & Code Cleanups:**
   - Scoped sidebar alpha blending to `frame[:, :panel_w]` rather than copying the full `1280x720` frame.
   - Applied `face_color` (green/red) to the `Face` signal bar and removed unused `roi_color`.

---

## 2. Files Modified & Added

| File | Action | Purpose |
| :--- | :--- | :--- |
| `demo.py` | Modified | Refactored in-place to add `FatigueConfig`, `EyeObservation`, `FatigueSnapshot`, `FatigueTracker`, `resolve_cascade_path`, `load_cascades`, `render_hud`, and guarded `main()`. Preserves original Haar Cascade + OpenCV HUD architecture. |
| `tests/test_fatigue_tracker.py` | Added | Automated `unittest` suite (12 tests) covering synthetic face/eye/blink/window scenarios, CWD-independent cascade resolution, invalid/empty cascade errors, mocked camera-open failure, and synthetic HUD rendering. |
| `docs/PHASE2_CHANGELOG.md` | Added | This changelog documenting fixes, scoring changes, test results, and remaining limitations. |

All original assets (`haarcascade_frontalface_default.xml`, `shape_predictor_68_face_landmarks.dat`, `venv/`) remain untouched.

---

## 3. Scoring Logic Changes

- **Initialization Gate:** No `perclos`, `blink_rate`, or `cfi` score is generated until `len(observations) >= min_valid_observations` (`30`) **and** active `tracked_seconds >= min_tracked_seconds` (`10.0`). Status displays `"COLLECTING DATA"` (or `"NO FACE DETECTED"` if no face is visible).
- **Active Tracked Time Denominator:** `blink_rate` is computed over active face-tracked seconds within the `60.0`s sliding window (`sum(obs.dt)`), excluding time spent with no face detected.
- **Startup Zero-Blink Handling:** While `len(blink_times) == 0` and `tracked_seconds < blink_warmup_sec` (`30.0`s), `blink_score = 0.0` so absence of a blink at startup does not trigger `"MILD FATIGUE"`.
- **PERCLOS Proxy Calculation:** Computed strictly over valid `face_detected=True` observations inside `[now - 60.0, now]` as `closed_obs / valid_count`.
- **Steady-State Formula Preserved:** Once initialized and past blink warmup (or after blinks are observed), the prototype's weighted formula remains:
  - `blink_score = max(0.0, 1.0 - blink_rate / 20.0) * 0.40`
  - `perclos_score = min(perclos / 0.25, 1.0) * 0.60`
  - `cfi = int((blink_score + perclos_score) * 100)`

---

## 4. Tests Performed and Results

Executed in `.venv` (`Python 3.13.7`) using:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Result:** **12 passed, 0 failed (`OK`, 0.145s)**

| Test Case | Scope Covered | Result |
| :--- | :--- | :--- |
| `test_1_no_face_detected_excluded_from_perclos` | No face detected (`50` frames) | PASS |
| `test_2_face_detected_eyes_detected` | Face + eyes detected (`30` frames over `7.25s`) | PASS |
| `test_3_face_detected_eyes_not_detected` | Face detected, eyes not detected (`perclos=1.0`, `cfi>=60`) | PASS |
| `test_4_insufficient_observations_does_not_score` | Too few frames and too few tracked seconds | PASS |
| `test_5_startup_with_zero_blinks_not_treated_as_fatigue` | Initialization state at `2s` and post-init `0` blinks at `12s` | PASS |
| `test_6_temporary_face_loss_does_not_inflate_perclos_or_blinks` | Open eyes → closed frame → 2s face loss → face return | PASS |
| `test_7_normal_observations_over_configured_window` | 70s synthetic stream (10 Hz, 15 blinks/min) verifying 60s pruning & CFI | PASS |
| `test_resolve_cascade_path_independent_of_cwd` | Resolving & loading cascades from temp CWD outside repo | PASS |
| `test_missing_cascade_raises` | `FileNotFoundError` on missing cascade XML | PASS |
| `test_empty_or_invalid_cascade_raises_runtime_error` | `RuntimeError` on malformed XML and empty OpenCV storage XML | PASS |
| `test_camera_open_failure_releases_and_exits_nonzero` | Mocked `VideoCapture.isOpened() == False` releases & returns `1` | PASS |
| `test_render_hud_smoke_on_synthetic_frame` | `render_hud()` execution on synthetic `720x1280` BGR frame | PASS |

> **Verification Boundary:** All tests use synthetic state inputs, mocked `VideoCapture` failure, and synthetic frames. Real-world webcam capture (`cv2.VideoCapture(0)` + `cv2.imshow`) was **not** launched or tested against live camera hardware, and synthetic tests do not validate real-world fatigue detection accuracy.

---

## 5. Remaining Limitations

- **Haar Cascade Limitations:** `haarcascade_eye.xml` remains sensitive to eyeglasses glare, head angle, lighting changes, and eyebrows/shadows; it provides binary eye-box detection (`len(eyes) >= 2`), **not** true eyelid aperture or P80 PERCLOS measurement.
- **Unvalidated Scoring Model:** The `CFI` weights (`0.40` blink rate / `0.60` PERCLOS proxy), inverse linear blink-rate curve, and `"GOOD SLEEP"` / `"MILD FATIGUE"` / `"POOR SLEEP"` labels are uncalibrated heuristics inherited from the original prototype.
- **Unused Blink Duration & Calibration:** Blink duration (`dur_ms`) is recorded in `blink_times` but not yet factored into drowsiness scoring, and there is no per-user baseline calibration.
- **Live Camera Testing Pending:** End-to-end interactive webcam execution (`.\.venv\Scripts\python.exe demo.py`) remains to be tested on a machine with an active camera and display.
