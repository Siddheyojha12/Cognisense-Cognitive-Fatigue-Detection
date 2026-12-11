# Cognisense — Runtime Stability & Capture Loop Fix

**Date:** 2026-12-09  
**Workspace:** `<project-root>`  
**Modified Files:** `demo.py`, `tests/test_fatigue_tracker.py`

---

## 1. Stale Process Check & Webcam Release

- Checked for `PID 11396` and `PID 43236` (`python.exe demo.py` observed during prior diagnostics). Both processes had already exited before termination was attempted, and `Get-Process python*` confirmed no lingering `demo.py` processes remained.
- Verified webcam release directly via `cv2.VideoCapture(0, cv2.CAP_MSMF)`: opened at `(640.0, 480.0)` and captured a valid non-black frame (`mean=44.1`), then released immediately.

---

## 2. Camera Initialization Changes (`demo.py`)

- **Primary Backend Switched to Media Foundation (`CAP_MSMF`):** On Windows (`sys.platform == "win32"`), `open_camera()` now tries `cv2.CAP_MSMF` first and falls back to `cv2.CAP_DSHOW` only if Media Foundation fails to open or fails to deliver a valid non-black frame.
- **Frame Validation (`is_valid_frame`):** Rejects `None`, empty arrays, and black/zero-output frames (`float(frame.mean()) < min_frame_mean`, default `0.5`). `ret=True` alone is no longer accepted.
- **Initialization Probe (`_try_open_backend`):** Probes up to `init_probe_frames` (`5`) frames for a valid non-black frame before accepting a backend; otherwise calls `cap.release()` before trying the fallback backend.
- **Stable Capture Resolution (`640x480`) Without Unnecessary Reconfiguration:** Updated `FatigueConfig` defaults to `frame_width=640`, `frame_height=480` (with matching `face_min_size=(80, 80)` and `eye_min_size=(20, 20)`). `_configure_capture()` checks the camera's active dimensions first and skips redundant `cap.set(...)` calls when the device already opened at `640x480`.

---

## 3. Non-Blocking Frame Acquisition & GUI Responsiveness (`demo.py`)

- **Dedicated Capture Worker (`CameraCaptureWorker`):**
  - Runs `cap.read()` on a daemon background thread (`CognisenseCaptureWorker`) so synchronous camera reads cannot block the main Win32 OpenCV HighGUI thread.
  - Validates each read with `is_valid_frame()`, storing the latest valid frame and incrementing a sequence counter under a `threading.Lock`.
  - Uses sequence tracking (`get_latest_frame(last_seq)`) so stale frames are never re-processed repeatedly.
  - Tracks consecutive invalid/failed reads (`max_consecutive_read_failures = 15`), pausing `0.02s` on failures to prevent 100% CPU busy-spinning and reporting a clear `fatal_error` on repeated failure.
- **Responsive Main Event Loop (`main`):**
  - When no new frame is ready yet, pumps `cv2.waitKey(cfg.idle_wait_ms)` (`15 ms`) and checks exit conditions instead of spinning or blocking.
  - Adapted `render_hud()` with a compact layout when `frame.shape[0] < 580` so all 5 signals, CFI bar, session timer, and privacy badge fit cleanly inside `640x480` frames (while preserving the existing `1280x720` layout).

---

## 4. Exit Handling & Resource Cleanup (`demo.py`)

- Added `should_exit(window_title, key)` handling:
  - `'q'` and `'Q'`
  - `Esc` (`27`)
  - Window close `X` button (`cv2.getWindowProperty(..., cv2.WND_PROP_VISIBLE) < 1`, catching `cv2.error`)
- Wrapped the main loop in `try ... finally:` so `worker.stop()` (stopping the thread via `threading.Event` and joining with timeout before always calling `cap.release()`) and `cv2.destroyAllWindows()` execute on normal exit, repeated camera errors, or unhandled exceptions.

---

## 5. Verification Results

### Automated Test Suite
Executed in `.venv`:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
- **Result:** **19 passed, 0 failed (`OK`, 0.532s)**.
- Added coverage in `tests/test_fatigue_tracker.py` for:
  - `is_valid_frame` rejection of `None`, empty arrays, and black/near-black frames.
  - `CAP_MSMF` primary selection and skipping redundant `cap.set` at `640x480`.
  - Rejecting `CAP_MSMF` black frames and falling back to `CAP_DSHOW`.
  - Releasing both backends when both return black frames.
  - `CameraCaptureWorker` stale-frame skipping, repeated-failure error reporting, and guaranteed `cap.release()` on `stop()`.
  - `should_exit` on `q`, `Q`, `Esc`, and window close.
  - `main()` pumping `cv2.waitKey` while `cap.read()` blocks and releasing resources on unhandled exception.
  - `render_hud()` smoke check at both `480x640` and `720x1280`.

### Hardware Backend Check (Non-GUI)
Executed `demo.open_camera(demo.FatigueConfig())` once against the laptop webcam (without launching `cv2.imshow`):
- **Observed:** `open_camera: MSMF (480, 640, 3) 45.08` (immediately released afterward).

> **Manual Verification Pending:** Live interactive webcam dashboard operation on your desktop has **not** been claimed and should be verified manually with:
> ```powershell
> .\.venv\Scripts\python.exe demo.py
> ```
