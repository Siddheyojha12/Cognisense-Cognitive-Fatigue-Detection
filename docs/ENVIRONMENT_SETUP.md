# Cognisense — Environment Setup & Stabilization

**Date:** 2026-12-09  
**Workspace:** `<project-root>`  
**Phase:** Phase 1 — Environment Stabilization

---

## 1. Environment Summary

| Component | Details |
| :--- | :--- |
| **Operating System** | Windows |
| **Base Python** | `python` (`Python 3.13.7`) |
| **Active Virtual Environment** | `.venv/` (`<project-root>\.venv`) |
| **Legacy Virtual Environment** | `venv/` (preserved untouched per Phase 1 rules; originally created at `<previous-user-home>\cogfatigue\venv`) |
| **Dependency Manifest** | `requirements.txt` |
| **Ignore Rules** | `.gitignore` |

No Python version upgrade was performed, and Python 3.13.7 installed all required dependencies from prebuilt wheels without errors.

---

## 2. Import Audit & Dependency Classification

### Imports Inspected in `demo.py` (`demo.py:1-4`)
- `import cv2` → provided by `opencv-python`
- `import numpy as np` → provided by `numpy` *(imported at top of `demo.py` though unused later; required because `demo.py` is unmodified)*
- `import time` → Python standard library
- `from collections import deque` → Python standard library

### Installed `requirements.txt` Packages (Minimal Set)
```text
numpy==2.4.6
opencv-python==4.13.0.92
```

### Packages Excluded from Legacy `venv/`
The following packages were present in the relocated `venv/` but are **not** imported anywhere in `demo.py`, so they were excluded to avoid installing unnecessary or conflicting dependencies:
- `opencv-contrib-python` (`4.13.0.92`) — unnecessary alongside `opencv-python` and risks namespace conflicts in `cv2/`.
- `scipy` (`1.17.1`), `matplotlib` (`3.10.9`), `pillow` (`12.2.0`), `sounddevice` (`0.5.5`), `absl-py` (`2.4.0`), `flatbuffers` (`25.12.19`), `contourpy`, `cycler`, `fonttools`, `kiwisolver`, `packaging`, `pycparser`, `pyparsing`, `python-dateutil`, `six`, `certifi`, `cffi` — unused by `demo.py`.

*(Note: `shape_predictor_68_face_landmarks.dat` remains in the repository root untouched, and `dlib` is not installed as `demo.py` does not use it.)*

---

## 3. Setup Commands

### Create Fresh Virtual Environment
```powershell
python -m venv .venv
```

### Activate `.venv`
- **PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Command Prompt (`cmd.exe`):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

### Install Dependencies
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run `demo.py` (From Project Root)
```powershell
cd <project-root>
.\.venv\Scripts\python.exe demo.py
```
*(Run from the repository root while `demo.py` uses the relative path `"haarcascade_frontalface_default.xml"`.)*

---

## 4. Verification Results

All checks below were executed after installing `requirements.txt` into `.venv`. Live webcam capture (`cv2.VideoCapture(0)`) was intentionally **not** opened.

| Check | Command / Method | Observed Result |
| :--- | :--- | :--- |
| **Virtualenv & pip launcher** | `.\.venv\Scripts\python.exe --version` & `.\.venv\Scripts\pip.exe --version` | **PASS** — `Python 3.13.7`; `pip 25.2 from .venv\Lib\site-packages\pip (python 3.13)` |
| **Installed packages** | `.\.venv\Scripts\python.exe -m pip list` | **PASS** — `numpy 2.4.6`, `opencv-python 4.13.0.92`, `pip 25.2` |
| **Dependency integrity** | `.\.venv\Scripts\python.exe -m pip check` | **PASS** — `No broken requirements found.` |
| **Module imports** | `import cv2, numpy as np, time; from collections import deque` in `.venv` | **PASS** — `cv2= 4.13.0`, `numpy= 2.4.6` |
| **Root face cascade** | `cv2.CascadeClassifier('haarcascade_frontalface_default.xml')` | **PASS** — `exists: True`, `empty: False` |
| **OpenCV eye cascade** | `os.path.join(cv2.data.haarcascades, 'haarcascade_eye.xml')` | **PASS** — `.venv\Lib\site-packages\cv2\data\haarcascade_eye.xml`, `exists: True`, `empty: False` |
| **OpenCV bundled face cascade** | `os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')` | **PASS** — `exists: True`, `empty: False` |
| **`demo.py` syntax & import check** | `ast.parse` + `compile(..., 'demo.py', 'exec')` + executing extracted import statements in `.venv` | **PASS** — AST/compile valid; imports `['import cv2', 'import numpy as np', 'import time', 'from collections import deque']` executed cleanly without opening webcam |

---

## 5. Preservation Notes
- `demo.py`, `haarcascade_frontalface_default.xml`, `shape_predictor_68_face_landmarks.dat`, and `venv/` remain completely unmodified.
- Once you confirm `.venv` works with your local webcam, the legacy `venv/` folder can be removed manually if no longer needed.
