# Cognisense — Local Launcher & Process Management Setup

**Date:** 2026-12-09  
**Workspace:** `<project-root>`

---

## 1. Created Files & Desktop Shortcut

| Item | Location | Purpose |
| :--- | :--- | :--- |
| Launch script | `scripts/launch_cognisense.ps1` | Resolves project root, validates `.venv\Scripts\python.exe` and `demo.py`, prevents duplicate instances, launches `demo.py` persistently via `Start-Process` (`-WindowStyle Normal`, `-WorkingDirectory` set to project root), records PID, and redirects stdout/stderr to timestamped logs. |
| Stop script | `scripts/stop_cognisense.ps1` | Identifies and terminates only running `Cognisense` `.venv\Scripts\python.exe` `demo.py` processes, verifies exit, and cleans up `logs\cognisense.pid`. |
| Desktop shortcut | `<UserDesktop>\Cognisense - Launch.lnk` | Invokes `powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\launch_cognisense.ps1"` from the project root. |

*(Note: `demo.py`, `requirements.txt`, and all fatigue/vision logic were left unmodified.)*

---

## 2. How to Launch Cognisense

### Option A — Desktop Shortcut (Recommended for Interactive Use)
Double-click **`Cognisense - Launch`** on your Windows Desktop (`<UserDesktop>\Cognisense - Launch.lnk`).

### Option B — PowerShell Command
From any directory:
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\launch_cognisense.ps1"
```

What `launch_cognisense.ps1` does:
1. Resolves the project root automatically from `$PSScriptRoot`.
2. Verifies `.venv\Scripts\python.exe` and `demo.py` exist.
3. Creates `logs\` if missing.
4. Checks for an already-running Cognisense `demo.py` instance before launching.
5. Starts `python.exe -u demo.py` via `Start-Process` with `-WindowStyle Normal` (so the OpenCV GUI window is not hidden) and `-WorkingDirectory <project-root>`.
6. Writes the new process ID to `logs\cognisense.pid` and verifies the process did not crash immediately on startup.

---

## 3. How to Stop Cognisense

### Interactive Window Exit
With the OpenCV dashboard focused, press **`Q`**, **`Esc`**, or click the window's **`X`** button.

### Via PowerShell Stop Script
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\stop_cognisense.ps1"
```
- Matches **only** `python.exe` / `pythonw.exe` processes whose `ExecutablePath` equals `<project-root>\.venv\Scripts\python.exe` and whose `CommandLine` targets `demo.py`.
- Leaves unrelated Python processes and Antigravity untouched.
- Confirms no matching Cognisense process remains and removes `logs\cognisense.pid`.

---

## 4. Logs & PID Storage

All runtime artifacts are written inside `logs\`:
- **Standard output log:** `logs\cognisense_YYYYMMDD_HHMMSS.out.log` (unbuffered via `-u`: camera backend, resolution, startup duration, running banner)
- **Standard error log:** `logs\cognisense_YYYYMMDD_HHMMSS.err.log` (any OpenCV/camera warnings or tracebacks)
- **Active PID record:** `logs\cognisense.pid` (contains the launched `demo.py` PID; removed when stopped via `stop_cognisense.ps1`)

---

## 5. Duplicate Process Handling

Before starting a new process, `launch_cognisense.ps1` queries `Win32_Process` for running `python.exe` / `pythonw.exe` instances matching both:
1. `ExecutablePath == "<project-root>\.venv\Scripts\python.exe"`
2. `CommandLine` matching `demo.py`

If one or more matching processes are already running, `launch_cognisense.ps1` prints the active PID(s) (`"Cognisense is already running (PID: ...). Skipping duplicate launch."`) and exits with code `0` without spawning a second webcam instance.

---

## 6. Verification Results

Executed end-to-end launcher tests from `$env:TEMP` (outside the project root):
- **Initial launch:** Succeeded (`PID: 49804`), resolved `.venv\Scripts\python.exe` and `WorkingDirectory: <project-root>`.
- **PID & log creation:** Recorded `49804` in `logs\cognisense.pid`; created `logs\cognisense_20261209_025727.out.log` (`Camera initialized: backend=MSMF, resolution=640x480, startup=1.93s`, `CognitiveSense running ...`) and `.err.log` (empty).
- **Duplicate launch prevention:** Second invocation reported `Cognisense is already running (PID: 49804). Skipping duplicate launch.` and spawned no extra process.
- **Safe shutdown:** `stop_cognisense.ps1` terminated only `PID 49804`, removed `logs\cognisense.pid`, and reported `Cognisense webcam process exited cleanly.`; a subsequent call reported `No running Cognisense demo.py process found.`
- **Post-stop webcam & test verification:** `demo.open_camera()` opened `MSMF` at `(480, 640, 3)` (`mean=54.95`) and released cleanly; `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` passed **19/19** (`0.405s`).

> **Environment Limitation Notice:** Tool commands run inside an isolated Windows desktop session rather than your interactive user desktop (`WinSta0\Default`). Therefore, the OpenCV GUI window was **not** visually verified on your user desktop during these automated checks—please double-click **`Cognisense - Launch`** on your desktop to verify interactive window visibility directly.
