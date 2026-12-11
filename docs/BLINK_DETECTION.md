# Cognisense — Temporal Blink Detection

**Date:** 2026-12-09  
**Phase:** Phase 4 — Temporal Blink Detection and Eye-Closure Analysis  
**Modules:** `cognisense/blink.py`, `cognisense/ear.py`, `demo.py`

---

## 1. Architecture & Separation from CFI

`TemporalBlinkAnalyzer` (`cognisense/blink.py`) consumes per-frame 68-point facial landmarks via `EyeAspectRatioMonitor` and timestamps (`time.monotonic()` in `demo.py`, explicit timestamps in tests). All temporal blink metrics are kept **separate** from the legacy Haar-based `FatigueTracker` and `CFI` formula, which remain unmodified.

---

## 2. Hysteresis State Machine

To prevent small EAR fluctuations near a single threshold from splitting one blink into multiple events or triggering false closures, `TemporalBlinkAnalyzer` uses dual Schmitt-trigger thresholds:

- **Closure threshold (`close_threshold`):** Calibrated by `EyeAspectRatioMonitor` from resting open-eye median EAR:
  $$\text{close\_threshold} = \text{clamp}(\text{baseline\_ear} \times 0.72,\; 0.14,\; 0.28)$$
- **Reopening threshold (`reopen_threshold`):** Strictly higher than `close_threshold`:
  $$\text{reopen\_threshold} = \max\bigl(\text{close\_threshold} + 0.025,\; \min(\text{baseline\_ear} \times 0.85,\; \text{baseline\_ear})\bigr)$$

### State Transitions
| State | Entry Condition | Exit Condition |
| :--- | :--- | :--- |
| `CALIBRATING` | Valid EAR observed while `calibrated == False` | Completes `45` plausible samples (`>= 0.12` EAR) or reaches `max_calibration_attempts` (`300`) |
| `CALIB_FAILED` | Calibration fails to collect `45` plausible samples within `300` attempts | Manual `reset_calibration()` |
| `UNAVAILABLE` | `landmarks is None` or `avg_ear is None` (missing face/eye landmarks) | Next valid face/landmark frame (`_closed_start` and `_last_valid_time` reset across gap) |
| `OPEN` | Initial post-calibration state or `avg_ear >= reopen_threshold` from closed state | `avg_ear < close_threshold` for `min_closed_frames` (`1`) |
| `CLOSED` | Confirmed closure with duration `< sustained_closure_ms` (`500 ms`) | Reopens (`avg_ear >= reopen_threshold`), exceeds `500 ms` (`SUSTAINED_CLOSURE`), or loses tracking (`UNAVAILABLE`) |
| `SUSTAINED_CLOSURE` | Continuous closure duration `>= 500 ms` | Reopens (`avg_ear >= reopen_threshold`) or loses tracking (`UNAVAILABLE`) |

---

## 3. Ordinary Blinks vs. Sustained Closures

When transitioning from `CLOSED` / `SUSTAINED_CLOSURE` back to `OPEN`:
- `dur_ms = (end_time - closed_start) * 1000.0`
- **Ordinary blink:** `60.0 ms <= dur_ms <= 500.0 ms` → increments `blink_count`, appends `BlinkEvent` to the 60s rolling deque, updates `last_blink_duration_ms`, and adds `dur_ms` to `avg_blink_duration_ms`.
- **Micro-spike (`dur_ms < 60.0 ms`):** Rejected as noise; does not count as a blink.
- **Sustained closure (`dur_ms > 500.0 ms`):** **Not** counted as an ordinary blink; tracked separately via `SUSTAINED_CLOSURE` state, `sustained_closure_ms`, and the time-windowed closure ratio.

---

## 4. Configurable Heuristic Defaults (`BlinkConfig` & `EARConfig`)

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `calibration_frames` | `45` | Plausible open-eye frames required for baseline median EAR |
| `max_calibration_attempts` | `300` | Max calibration frames before reporting `CALIB_FAILED` |
| `threshold_ratio` | `0.72` | Closure threshold multiplier relative to median baseline EAR |
| `reopen_ratio` | `0.85` | Reopening threshold multiplier relative to median baseline EAR |
| `min_hysteresis_gap` | `0.025` | Minimum EAR gap between `close_threshold` and `reopen_threshold` |
| `min_closed_frames` | `1` | Consecutive closed frames required to enter `CLOSED` |
| `min_blink_duration_ms` | `60.0` | Minimum completed closure duration to count as an ordinary blink |
| `max_blink_duration_ms` | `500.0` | Maximum completed closure duration to count as an ordinary blink |
| `sustained_closure_ms` | `500.0` | Closure duration threshold to classify `SUSTAINED_CLOSURE` |
| `observation_window_sec` | `60.0` | Sliding window for `blinks_per_min` and eye-closure ratio |

---

## 5. Limitations

- **Heuristic bounds:** `60–500 ms` blink bounds and `0.72` / `0.85` hysteresis ratios are initial engineering heuristics, not clinically validated thresholds.
- **Frame-rate floor:** Very fast blinks shorter than a camera's inter-frame period (e.g., `< 67 ms` at 15 FPS) or missed during detector jitter can still be undercounted.
- **Synthetic test coverage:** All 11 automated tests in `tests/test_temporal_blink.py` use synthetic landmark sequences and do not replace live webcam validation.
