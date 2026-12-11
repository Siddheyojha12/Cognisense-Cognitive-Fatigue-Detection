# Cognisense — Eye Aspect Ratio (EAR) Methodology

**Date:** 2026-12-09  
**Phase:** Phase 3 — Facial Landmark Mapping and Tracking  
**Module:** `cognisense/ear.py`

---

## 1. 6-Point Eye Region Geometry

For the 68-point iBUG landmark schema:
- **Subject Right Eye:** indices `36, 37, 38, 39, 40, 41` (appears on the left side of a non-mirrored webcam image)
- **Subject Left Eye:** indices `42, 43, 44, 45, 46, 47` (appears on the right side of a non-mirrored webcam image)

Each 6-point eye contour $p_0, p_1, p_2, p_3, p_4, p_5$ is ordered around the eye:
- $p_0, p_3$: outer and inner horizontal eye corners
- $(p_1, p_5)$ and $(p_2, p_4)$: upper and lower eyelid landmark pairs

---

## 2. EAR Formula (`compute_ear` & `extract_eye_ears`)

Following the standard Eye Aspect Ratio definition (Soukupová & Čech, 2016):

$$\text{EAR} = \frac{\|p_1 - p_5\|_2 + \|p_2 - p_4\|_2}{2 \, \|p_0 - p_3\|_2}$$

- **Edge-case handling:** If an eye array does not have shape `(6, 2)`, contains non-finite values, or has horizontal corner distance $\|p_0 - p_3\|_2 \le 10^{-6}$, `compute_ear()` returns `None` rather than dividing by zero.
- **Per-frame values:**
  - `left_ear`: EAR computed from landmarks `42..47`
  - `right_ear`: EAR computed from landmarks `36..41`
  - `avg_ear`: `(left_ear + right_ear) / 2.0` (computed only when both eyes are valid)

---

## 3. Baseline Calibration & Classification (`EyeAspectRatioMonitor`)

Because resting eye openness varies across individuals, camera angles, and face geometry, `EyeAspectRatioMonitor` avoids a fixed arbitrary threshold at startup:

1. **Calibration Phase (`CALIBRATING`):**
   - Collects `calibration_frames` (`45`) valid `avg_ear` samples from tracked frames.
   - Ignores sub-plausible blink dips (`avg_ear < min_plausible_open_ear`, default `0.12`) so momentary blinks during startup do not bias the open-eye baseline downward.
   - Until calibration completes, `Left EAR`, `Right EAR`, and `Avg EAR` are still displayed, and `eye_state` reports `"CALIBRATING"` with completion percentage.
2. **Threshold Derivation:**
   - Computes `baseline_ear = median(samples)` (median reduces sensitivity to occasional partial-blink outliers).
   - Derives `threshold = clamp(baseline_ear * threshold_ratio, min_threshold, max_threshold)` with defaults `threshold_ratio = 0.72`, `min_threshold = 0.14`, `max_threshold = 0.28`.
3. **State Classification:**
   - Face absent / invalid landmarks → `eye_state = "UNAVAILABLE"`
   - Calibrated and `avg_ear < threshold` (for `closed_consec_frames >= 1`) → `eye_state = "CLOSED"`
   - Calibrated and `avg_ear >= threshold` → `eye_state = "OPEN"`

---

## 4. Separation from Existing CFI Scoring

Per Phase 3 requirements:
- **CFI is unchanged:** `FatigueTracker` still consumes Haar Cascade `(face_detected, eyes_detected)` and computes `blink_rate`, `PERCLOS (proxy)`, and `CFI` using the existing Phase 2 logic.
- **Independent telemetry:** Left EAR, Right EAR, Average EAR, landmark tracking status, and EAR-based eye state are displayed separately in the top-right `LANDMARKS & EAR` HUD card for live visual validation before any future integration into PERCLOS or CFI.

---

## 5. Known Limitations & Validation Scope

- Automated unit tests verify exact EAR ratios, calibration logic, blink-outlier resistance, and `OPEN`/`CLOSED`/`UNAVAILABLE` transitions on **synthetic** 68-point coordinates only.
- These synthetic tests do **not** constitute clinical or real-world scientific validation; live camera calibration accuracy under varied lighting, eyeglasses, and camera pitch remains to be validated manually on your desktop.
- Heavy downward gaze or strong head pitch can reduce apparent vertical eye height in 2D projections and lower `avg_ear` even when eyes are open.
