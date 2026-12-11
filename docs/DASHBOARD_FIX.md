# Cognisense — Dashboard Visibility & Camera Backend Fix

**Date:** 2026-12-09  
**Workspace:** `<project-root>`  
**Modified Files:** `demo.py`, `tests/test_fatigue_tracker.py`

---

## 1. Summary of Changes

### Camera Backend Selection with Fallback (`demo.py`)
- Added `open_camera(config)` and `_configure_capture(cap, config)`:
  - On Windows (`sys.platform == "win32"`), attempts `cv2.VideoCapture(config.camera_index, cv2.CAP_DSHOW)` first, applies the configured capture resolution (`1280x720`), and validates a first frame via `dshow_cap.read()`.
  - If DirectShow fails to open or fails to capture a valid frame (`not ret or frame is None`), `dshow_cap.release()` is called and `open_camera()` falls back to the default OpenCV backend (`cv2.VideoCapture(config.camera_index)`) with `1280x720` capture configuration.
  - If the DirectShow probe succeeds, the captured `first_frame` is passed into the main loop so it is processed immediately without dropping a frame.

### Explicit Window Creation, Sizing, Positioning & Foreground Activation (`demo.py`)
- Added UI window defaults to `FatigueConfig`:
  - `window_title: str = "Cognisense - Live Demo"` (ASCII-only)
  - `window_width: int = 960`
  - `window_height: int = 540`
  - `window_pos_x: int = 40`
  - `window_pos_y: int = 40`
- Before entering the `while True:` loop in `main()`:
  - Calls `cv2.namedWindow(cfg.window_title, cv2.WINDOW_NORMAL)`
  - Calls `cv2.resizeWindow(cfg.window_title, 960, 540)` (while keeping camera capture resolution at `1280x720`)
  - Calls `cv2.moveWindow(cfg.window_title, 40, 40)`
- Inside the processing loop:
  - Retains `cv2.imshow(cfg.window_title, frame)` and `cv2.waitKey(1)`.
  - On the first displayed frame (`first_display`), temporarily sets `cv2.WND_PROP_TOPMOST` to `1`, pumps `cv2.waitKey(1)`, and immediately resets `cv2.WND_PROP_TOPMOST` to `0` so the window surfaces above the terminal/IDE without remaining permanently always-on-top.

### Preserved Behavior
- Fatigue calculation (`FatigueTracker`), blink detection, PERCLOS proxy logic, Haar Cascade detection parameters, and HUD rendering (`render_hud`) were left unchanged.
- No new dependencies were added.

---

## 2. Modified Files

| File | Summary of Edits |
| :--- | :--- |
| `demo.py` | Added window layout fields in `FatigueConfig`, added `_configure_capture()` and `open_camera()` (DirectShow primary + default fallback on Windows), added explicit `cv2.namedWindow`/`resizeWindow`/`moveWindow` before the loop and one-shot `WND_PROP_TOPMOST` `1 -> 0` activation on first frame display. |
| `tests/test_fatigue_tracker.py` | Updated `test_camera_open_failure_releases_and_exits_nonzero` for DirectShow + fallback release checks; added `test_directshow_read_failure_falls_back_to_default_backend` and `test_directshow_success_preserves_first_frame`. |
| `docs/DASHBOARD_FIX.md` | Added this fix summary. |

---

## 3. Verification Results

### Automated Unit Tests
Executed in `.venv`:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
- **Result:** **14 passed, 0 failed (`OK`, 0.157s)**.
- Covers all 7 synthetic `FatigueTracker` scenarios, CWD-independent cascade loading, invalid/empty cascade errors, mocked DirectShow success, mocked DirectShow-to-default fallback on read failure, mocked total camera failure release/exit code, and synthetic HUD rendering.

### Non-Interactive Win32 Window API Check (Synthetic Frame)
Verified the exact `namedWindow` → `resizeWindow(960, 540)` → `moveWindow(40, 40)` → `imshow` → `WND_PROP_TOPMOST (1 -> 0)` sequence in `.venv` on a synthetic `1280x720` frame:
- `FindWindowW(None, "Cognisense - Live Demo")` returned a valid handle (`1379306`).
- `WND_PROP_VISIBLE`: `1.0`
- `WND_PROP_TOPMOST`: `0.0` (`WS_EX_TOPMOST`: `False`)
- `cv2.getWindowImageRect`: `(48, 71, 960, 540)`

> **Pending Verification:** Interactive visual verification of the live webcam dashboard on your desktop has **not** been performed yet and awaits running `.\.venv\Scripts\python.exe demo.py`.
