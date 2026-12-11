# Cognisense — Final Live Demo Checklist

Use this checklist before and during the mini-project presentation (`<project-root>`).

---

## 1. Pre-Demo Verification (10 Minutes Before Presentation)

1. **Close competing camera apps:** Ensure Windows Camera, Zoom, Teams, Meet, or OBS are closed so the laptop webcam is free.
2. **Confirm no stale Cognisense process is running:**
   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\stop_cognisense.ps1"
   ```
   Expected output: `No running Cognisense demo.py process found.`
3. **Check lighting & seating:** Position the presenter facing steady front/ambient lighting (avoid strong backlight behind your head or intense glare on eyeglasses).
4. **Optional quick verification of tests (if demonstrating engineering rigor):**
   ```powershell
   cd <project-root>
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
   Expected output: `Ran 39 tests ... OK`.

---

## 2. Launching the Live Demo

### Option A — Desktop Shortcut (Recommended)
Double-click **`Cognisense - Launch`** on the Windows Desktop (`<UserDesktop>\Cognisense - Launch.lnk`).

### Option B — PowerShell Launcher
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\launch_cognisense.ps1"
```

### Expected Startup Behavior
- Wait ~2–3 seconds for `.dat` landmark model loading (`~1s`) and Media Foundation (`MSMF`) camera startup (`~2s`).
- Window **`Cognisense - Live Demo`** appears at `(40, 40)` sized `960x540` with live `640x480` webcam feed.
- Launching a second time while already running safely skips duplicate creation (`Cognisense is already running (PID: ...)`).

---

## 3. Live Walkthrough Script (What to Demonstrate)

1. **Startup & Calibration (~2–3 seconds):**
   - Keep eyes naturally open looking at the camera.
   - Point out the left panel initializing (`COLLECTING DATA`, avoiding the cold-start false fatigue bug) and the top-right `EAR & BLINK TRACKER` panel showing `CALIB <%>` while learning your personal resting baseline EAR.
2. **Facial Landmark Wireframe & Toggle (`M` key):**
   - Show the 68-point wireframe tracking jawline, eyebrows, nose bridge/contour, eyes, and outer/inner lips smoothly during normal head movement.
   - Press **`M`** once to hide the wireframe and show that `EAR`, `Eye state`, and blink tracking continue running underneath; press **`M`** again to restore the wireframe.
3. **EAR & Blink State Machine:**
   - Blink normally a few times and point out `Blinks`, rolling rate (`/min`), `Avg dur` (`ms`), and `Left`/`Right`/`Avg EAR` updating live.
   - Close eyes steadily for `> 0.5s` to show `Eye state` transitioning to `SUSTAINED (<ms>)` without falsely incrementing ordinary `Blinks`, while `Closure*` (`(exp)`) rises.
4. **Face-Loss Safety:**
   - Briefly turn away or cover the camera/step out of frame; show `Track: NO FACE`, `Eye state: UNAVAILABLE`, and that `Closure*` and `PERCLOS (proxy)` do not falsely spike during missing-face frames.
5. **Privacy Guarantee:**
   - Point out `LOCAL ONLY | NO DATA SENT` — all processing is strictly in-memory on CPU with zero network calls or video recording.

---

## 4. Clean Shutdown

- **From GUI:** Press **`Q`**, **`Esc`**, or click the window's **`X`** button.
- **From PowerShell (emergency/backup):**
  ```powershell
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\stop_cognisense.ps1"
  ```
- Confirm webcam LED turns off after exiting.

---

## 5. Quick Troubleshooting During Presentation

| Symptom | Cause | Action |
| :--- | :--- | :--- |
| Camera error on launch | Another app holds webcam, or stale process | Run `scripts\stop_cognisense.ps1`, close other camera apps, relaunch. |
| `CALIB_FAILED` shown in EAR card | Eyes stayed closed/squinted during first frames | Press `Q` and relaunch while looking normally at the webcam. |
| `NO FACE` flickers with glasses | Overhead glare or steep downward angle | Tilt laptop screen slightly, raise ambient front lighting, face camera more directly. |
| Need to inspect runtime logs | Startup or camera diagnostics | Check latest `.out.log` / `.err.log` inside `logs\`. |
