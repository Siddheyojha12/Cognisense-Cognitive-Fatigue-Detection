# Cognisense — Time-Windowed Eye-Closure Analysis

**Date:** 2026-12-09  
**Phase:** Phase 4 — Temporal Blink Detection and Eye-Closure Analysis  
**Modules:** `cognisense/blink.py`, `demo.py`

---

## 1. Definition & Time-Weighted Calculation

`TemporalBlinkAnalyzer` computes an **experimental EAR-derived eye-closure proxy** over a sliding time window (`observation_window_sec = 60.0` seconds):

$$\text{eye\_closure\_ratio} = \frac{\sum \text{closed\_dt}}{\sum \text{valid\_dt}}$$

> **Important:** This ratio is an experimental EAR-derived eye-closure proxy computed from 2D facial landmarks. It is **not** a scientifically or clinically validated PERCLOS (P80) measurement and is not yet integrated into `CFI`.

### How Irregular Frame Intervals Are Handled
Rather than counting frames (which assumes constant FPS), each consecutive pair of valid, calibrated observations at timestamps $t_{k-1}$ and $t_k$ produces a `ClosureSegment`:
- `dt = min(max(0.0, t_k - t_{k-1}), max_frame_dt_sec)` (`max_frame_dt_sec = 0.5s`)
- `valid_dt = dt`
- `closed_dt = dt` if the hysteresis state machine is in `CLOSED` or `SUSTAINED_CLOSURE`, else `0.0`
- Segments with `timestamp < now - observation_window_sec` are pruned from the deque, so both `eye_closure_ratio` and `blinks_per_min` automatically expire stale observations.
- Until `valid_observation_sec >= min_valid_window_sec` (`1.0s`), `eye_closure_ratio` returns `None` (`"--"` in the HUD).

---

## 2. Face-Loss & Tracking-Interruption Safety

- Whenever landmarks are missing (`landmarks is None`), eye landmarks are degenerate (`avg_ear is None`), or calibration is incomplete/failed:
  - `_last_valid_time`, `_closed_start`, `_pending_closed_start`, and `_is_closed` are reset immediately.
  - Missing periods contribute **`0.0`** to both `closed_observation_sec` and `valid_observation_sec`.
  - When tracking resumes, the first valid frame re-anchors `_last_valid_time` (`dt = 0.0`), preventing the offline gap from inflating closed time or triggering a false blink.

---

## 3. Temporal Metrics Exposed in HUD (`render_ear_panel`)

The top-right `EAR & BLINK TRACKER` panel displays:
- **Track:** `TRACKING` / `NO FACE`
- **Eye state:** `OPEN`, `CLOSED`, `SUSTAINED (<ms>)`, `CALIB <%>`, `CALIB_FAILED`, or `UNAVAILABLE`
- **EAR:** Average EAR plus Left/Right EAR (`0.xxx (L0.xx R0.xx)`)
- **Blinks:** Total completed ordinary blink count and rolling `blinks_per_min` (`count (rate/min)`)
- **Avg dur:** Mean completed blink duration (`ms`)
- **Closure\*:** Experimental EAR-derived eye-closure ratio (`xx.x% (exp)`)
- **Footer:** Active hysteresis thresholds (`C:0.xx R:0.xx | *exp proxy`)

---

## 4. Limitations

- **2D EAR vs. eyelid occlusion:** Standard PERCLOS P80 tracks >=80% pupil coverage by the upper eyelid; EAR approximates vertical/horizontal palpebral ratio from 6 landmark points and can drop during strong downward gaze or head pitch.
- **`max_frame_dt_sec` cap (`0.5s`):** If frame processing pauses longer than `0.5s` between valid frames, the interval contribution is capped at `0.5s` to avoid single-stall bias.
- **Validation boundary:** Synthetic sequence tests verify time-weighting, window expiry, missing-data exclusion, and state transitions deterministically; live webcam validation under real lighting and movement remains to be verified on your desktop.
