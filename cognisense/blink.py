"""Temporal EAR blink detection state machine and time-windowed eye-closure ratio."""

from collections import deque
from dataclasses import dataclass
import time
import numpy as np

from cognisense.ear import EARConfig, EARSamplerSnapshot, EyeAspectRatioMonitor


@dataclass(frozen=True)
class BlinkConfig:
    """Configurable heuristic thresholds and temporal intervals for blink/closure tracking."""

    observation_window_sec: float = 60.0
    min_valid_window_sec: float = 1.0
    min_rate_window_sec: float = 2.0
    max_frame_dt_sec: float = 0.5

    # Hysteresis & debounce
    reopen_ratio: float = 0.85
    min_hysteresis_gap: float = 0.025
    min_closed_frames: int = 1

    # Ordinary blink vs sustained closure duration bounds (milliseconds)
    min_blink_duration_ms: float = 60.0
    max_blink_duration_ms: float = 500.0
    sustained_closure_ms: float = 500.0


@dataclass(frozen=True)
class BlinkEvent:
    """Completed ordinary blink event."""

    start_time: float
    end_time: float
    duration_ms: float


@dataclass(frozen=True)
class ClosureSegment:
    """Time-weighted observation interval recorded while eye tracking is valid."""

    timestamp: float
    valid_dt: float
    closed_dt: float


@dataclass(frozen=True)
class TemporalBlinkSnapshot:
    """Temporal blink metrics and experimental EAR-derived eye-closure ratio."""

    eye_state: str  # "OPEN", "CLOSED", "SUSTAINED_CLOSURE", "CALIBRATING", "CALIB_FAILED", "UNAVAILABLE"
    left_ear: float | None
    right_ear: float | None
    avg_ear: float | None
    close_threshold: float | None
    reopen_threshold: float | None
    calibrated: bool
    calibration_failed: bool
    calibration_progress: float
    blink_count: int
    blinks_per_min: float
    avg_blink_duration_ms: float | None
    last_blink_duration_ms: float | None
    sustained_closure_ms: float
    eye_closure_ratio: float | None  # Experimental EAR-derived closure proxy (not validated PERCLOS)
    valid_observation_sec: float
    closed_observation_sec: float


class TemporalBlinkAnalyzer:
    """Hysteresis-based blink state machine and time-windowed eye-closure analyzer."""

    def __init__(
        self,
        blink_config: BlinkConfig | None = None,
        ear_config: EARConfig | None = None,
        ear_monitor: EyeAspectRatioMonitor | None = None,
    ) -> None:
        self.config = blink_config or BlinkConfig()
        self.ear_monitor = ear_monitor or EyeAspectRatioMonitor(ear_config)

        self.blink_count: int = 0
        self.last_blink_duration_ms: float | None = None
        self._blink_durations: deque[float] = deque(maxlen=200)
        self._recent_blinks: deque[BlinkEvent] = deque()
        self._segments: deque[ClosureSegment] = deque()

        self._is_closed: bool = False
        self._closed_start: float | None = None
        self._pending_closed_start: float | None = None
        self._closed_streak: int = 0
        self._last_valid_time: float | None = None

    def _reset_transient_tracking(self) -> None:
        self._is_closed = False
        self._closed_start = None
        self._pending_closed_start = None
        self._closed_streak = 0
        self._last_valid_time = None

    def _prune(self, now: float) -> None:
        cutoff = now - self.config.observation_window_sec
        while self._segments and self._segments[0].timestamp < cutoff:
            self._segments.popleft()
        while self._recent_blinks and self._recent_blinks[0].end_time < cutoff:
            self._recent_blinks.popleft()

    def _compute_thresholds(
        self, ear_snapshot: EARSamplerSnapshot
    ) -> tuple[float | None, float | None]:
        close_thr = ear_snapshot.threshold
        baseline = ear_snapshot.baseline_ear
        if close_thr is None:
            return None, None
        if baseline is None:
            return close_thr, close_thr + self.config.min_hysteresis_gap

        reopen_thr = max(
            close_thr + self.config.min_hysteresis_gap,
            min(baseline * self.config.reopen_ratio, baseline),
        )
        return close_thr, reopen_thr

    def update(
        self,
        landmarks: np.ndarray | None,
        timestamp: float | None = None,
    ) -> TemporalBlinkSnapshot:
        """Update EAR monitor and temporal blink analyzer from raw 68-point landmarks."""
        ear_snapshot = self.ear_monitor.update(landmarks)
        return self.update_from_ear(ear_snapshot, timestamp=timestamp)

    def update_from_ear(
        self,
        ear_snapshot: EARSamplerSnapshot,
        timestamp: float | None = None,
    ) -> TemporalBlinkSnapshot:
        """Update blink state machine and closure ratio from an EAR snapshot."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        cfg = self.config
        self._prune(now)

        close_thr, reopen_thr = self._compute_thresholds(ear_snapshot)

        # Missing face/eye landmarks or uncalibrated/failed calibration: never count as closed
        if (
            ear_snapshot.avg_ear is None
            or not ear_snapshot.calibrated
            or close_thr is None
            or reopen_thr is None
        ):
            self._reset_transient_tracking()
            if ear_snapshot.calibration_failed:
                state = "CALIB_FAILED"
            elif ear_snapshot.eye_state == "CALIBRATING" and ear_snapshot.avg_ear is not None:
                state = "CALIBRATING"
            else:
                state = "UNAVAILABLE"
            return self._build_snapshot(
                eye_state=state,
                ear_snapshot=ear_snapshot,
                close_thr=close_thr,
                reopen_thr=reopen_thr,
                sustained_ms=0.0,
            )

        avg_ear = ear_snapshot.avg_ear

        # Time interval since previous consecutive valid observation
        dt = 0.0
        if self._last_valid_time is not None:
            raw_dt = max(0.0, now - self._last_valid_time)
            dt = min(raw_dt, cfg.max_frame_dt_sec)
        self._last_valid_time = now

        # Hysteresis blink state transitions
        if not self._is_closed:
            if avg_ear < close_thr:
                if self._pending_closed_start is None:
                    self._pending_closed_start = now
                self._closed_streak += 1
                if self._closed_streak >= max(1, cfg.min_closed_frames):
                    self._is_closed = True
                    self._closed_start = self._pending_closed_start
                    self._pending_closed_start = None
            else:
                self._pending_closed_start = None
                self._closed_streak = 0
        else:
            if avg_ear >= reopen_thr:
                if self._closed_start is not None:
                    dur_ms = (now - self._closed_start) * 1000.0
                    if cfg.min_blink_duration_ms <= dur_ms <= cfg.max_blink_duration_ms:
                        event = BlinkEvent(
                            start_time=self._closed_start,
                            end_time=now,
                            duration_ms=dur_ms,
                        )
                        self._recent_blinks.append(event)
                        self._blink_durations.append(dur_ms)
                        self.blink_count += 1
                        self.last_blink_duration_ms = dur_ms
                self._is_closed = False
                self._closed_start = None
                self._pending_closed_start = None
                self._closed_streak = 0

        # Record time-weighted valid and closed intervals
        if dt > 0.0:
            self._segments.append(
                ClosureSegment(
                    timestamp=now,
                    valid_dt=dt,
                    closed_dt=dt if self._is_closed else 0.0,
                )
            )
            self._prune(now)

        sustained_ms = 0.0
        if self._is_closed and self._closed_start is not None:
            closure_ms = max(0.0, (now - self._closed_start) * 1000.0)
            if closure_ms >= cfg.sustained_closure_ms:
                eye_state = "SUSTAINED_CLOSURE"
                sustained_ms = closure_ms
            else:
                eye_state = "CLOSED"
        else:
            eye_state = "OPEN"

        return self._build_snapshot(
            eye_state=eye_state,
            ear_snapshot=ear_snapshot,
            close_thr=close_thr,
            reopen_thr=reopen_thr,
            sustained_ms=sustained_ms,
        )

    def _build_snapshot(
        self,
        eye_state: str,
        ear_snapshot: EARSamplerSnapshot,
        close_thr: float | None,
        reopen_thr: float | None,
        sustained_ms: float,
    ) -> TemporalBlinkSnapshot:
        cfg = self.config
        valid_sec = sum(seg.valid_dt for seg in self._segments)
        closed_sec = sum(seg.closed_dt for seg in self._segments)

        eye_closure_ratio = (
            closed_sec / valid_sec
            if valid_sec >= cfg.min_valid_window_sec and valid_sec > 0.0
            else None
        )
        blinks_per_min = (
            (len(self._recent_blinks) / valid_sec) * 60.0
            if valid_sec >= cfg.min_rate_window_sec and valid_sec > 0.0
            else 0.0
        )
        avg_dur = (
            sum(self._blink_durations) / len(self._blink_durations)
            if self._blink_durations
            else None
        )

        return TemporalBlinkSnapshot(
            eye_state=eye_state,
            left_ear=ear_snapshot.left_ear,
            right_ear=ear_snapshot.right_ear,
            avg_ear=ear_snapshot.avg_ear,
            close_threshold=close_thr,
            reopen_threshold=reopen_thr,
            calibrated=ear_snapshot.calibrated,
            calibration_failed=ear_snapshot.calibration_failed,
            calibration_progress=ear_snapshot.calibration_progress,
            blink_count=self.blink_count,
            blinks_per_min=blinks_per_min,
            avg_blink_duration_ms=avg_dur,
            last_blink_duration_ms=self.last_blink_duration_ms,
            sustained_closure_ms=sustained_ms,
            eye_closure_ratio=eye_closure_ratio,
            valid_observation_sec=valid_sec,
            closed_observation_sec=closed_sec,
        )
