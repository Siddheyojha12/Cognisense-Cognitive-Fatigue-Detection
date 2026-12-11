from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time
import cv2

from cognisense.blink import (
    BlinkConfig,
    TemporalBlinkAnalyzer,
    TemporalBlinkSnapshot,
)
from cognisense.ear import EARConfig, EARSamplerSnapshot
from cognisense.landmarks import (
    FacialLandmarkTracker,
    LandmarkConfig,
    LandmarkResult,
    draw_facial_wireframe,
)


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class FatigueConfig:
    """Configurable thresholds and parameters for the prototype."""

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    min_frame_mean: float = 0.5
    init_probe_frames: int = 5
    max_consecutive_read_failures: int = 15
    idle_wait_ms: int = 15

    face_cascade_filename: str = "haarcascade_frontalface_default.xml"
    eye_cascade_filename: str = "haarcascade_eye.xml"

    face_scale_factor: float = 1.1
    face_min_neighbors: int = 5
    face_min_size: tuple[int, int] = (80, 80)

    eye_scale_factor: float = 1.1
    eye_min_neighbors: int = 10
    eye_min_size: tuple[int, int] = (20, 20)
    min_eyes_for_open: int = 2

    # Observation window and cold-start initialization settings
    observation_window_sec: float = 60.0
    min_valid_observations: int = 30
    min_tracked_seconds: float = 10.0
    blink_warmup_sec: float = 30.0
    max_frame_dt_sec: float = 1.0

    # Blink duration bounds (milliseconds)
    blink_min_ms: float = 50.0
    blink_max_ms: float = 600.0

    # Scoring parameters (Haar detection is a proxy, not true eyelid closure)
    blink_rate_reference_per_min: float = 20.0
    perclos_reference: float = 0.25
    blink_weight: float = 0.40
    perclos_weight: float = 0.60
    mild_fatigue_threshold: int = 35
    high_fatigue_threshold: int = 65

    # UI layout
    window_title: str = "Cognisense - Live Demo"
    window_width: int = 960
    window_height: int = 540
    window_pos_x: int = 40
    window_pos_y: int = 40
    sidebar_width: int = 360
    sidebar_alpha: float = 0.75


@dataclass(frozen=True)
class EyeObservation:
    """Single valid observation recorded while a face is detected."""

    timestamp: float
    eyes_detected: bool
    dt: float


@dataclass(frozen=True)
class FatigueSnapshot:
    """Computed state for a single frame."""

    face_detected: bool
    eyes_detected: bool
    eye_state: str  # "DETECTED", "NOT_DETECTED", or "UNAVAILABLE"
    valid_observations: int
    tracked_seconds: float
    is_ready: bool
    blink_count: int
    blink_rate: float
    perclos: float | None
    cfi: int | None
    status: str


class FatigueTracker:
    """Tracks valid face-detected observations, blinks, PERCLOS proxy, and CFI."""

    def __init__(self, config: FatigueConfig | None = None) -> None:
        self.config = config or FatigueConfig()
        self.blink_count: int = 0
        self.blink_times: deque[dict[str, float]] = deque(maxlen=200)
        self.observations: deque[EyeObservation] = deque()

        self._eyes_open_prev: bool | None = None
        self._closed_start: float | None = None
        self._last_face_time: float | None = None

    def _prune(self, now: float) -> None:
        cutoff = now - self.config.observation_window_sec
        while self.observations and self.observations[0].timestamp < cutoff:
            self.observations.popleft()
        while self.blink_times and self.blink_times[0]["t"] < cutoff:
            self.blink_times.popleft()

    def update(
        self,
        face_detected: bool,
        eyes_detected: bool,
        timestamp: float | None = None,
    ) -> FatigueSnapshot:
        """Update tracker state for one frame and return current metrics."""
        now = time.monotonic() if timestamp is None else timestamp
        cfg = self.config

        if not face_detected:
            # Exclude missing-face frames from eye-closure history and reset
            # blink/timing state so temporary face loss cannot look like closure.
            self._eyes_open_prev = None
            self._closed_start = None
            self._last_face_time = None
            self._prune(now)
            return self._build_snapshot(
                face_detected=False,
                eyes_detected=False,
                eye_state="UNAVAILABLE",
            )

        dt = 0.0
        if self._last_face_time is not None:
            raw_dt = max(0.0, now - self._last_face_time)
            dt = min(raw_dt, cfg.max_frame_dt_sec)
        self._last_face_time = now

        self.observations.append(
            EyeObservation(
                timestamp=now,
                eyes_detected=bool(eyes_detected),
                dt=dt,
            )
        )
        self._prune(now)

        # Blink detection only across consecutive face-detected frames
        if self._eyes_open_prev is True and not eyes_detected:
            self._closed_start = now
        elif (
            self._eyes_open_prev is False
            and eyes_detected
            and self._closed_start is not None
        ):
            dur_ms = (now - self._closed_start) * 1000.0
            if cfg.blink_min_ms < dur_ms < cfg.blink_max_ms:
                self.blink_times.append({"t": now, "dur": dur_ms})
                self.blink_count += 1
            self._closed_start = None
        elif eyes_detected:
            self._closed_start = None

        self._eyes_open_prev = bool(eyes_detected)

        eye_state = "DETECTED" if eyes_detected else "NOT_DETECTED"
        return self._build_snapshot(
            face_detected=True,
            eyes_detected=bool(eyes_detected),
            eye_state=eye_state,
        )

    def _build_snapshot(
        self,
        face_detected: bool,
        eyes_detected: bool,
        eye_state: str,
    ) -> FatigueSnapshot:
        cfg = self.config
        valid_count = len(self.observations)
        tracked_seconds = sum(obs.dt for obs in self.observations)
        is_ready = (
            valid_count >= cfg.min_valid_observations
            and tracked_seconds >= cfg.min_tracked_seconds
        )

        if tracked_seconds > 0.0:
            blink_rate = (len(self.blink_times) / tracked_seconds) * 60.0
        else:
            blink_rate = 0.0

        if not is_ready:
            status = "NO FACE DETECTED" if not face_detected else "COLLECTING DATA"
            return FatigueSnapshot(
                face_detected=face_detected,
                eyes_detected=eyes_detected,
                eye_state=eye_state,
                valid_observations=valid_count,
                tracked_seconds=tracked_seconds,
                is_ready=False,
                blink_count=self.blink_count,
                blink_rate=blink_rate,
                perclos=None,
                cfi=None,
                status=status,
            )

        # Haar eye-non-detection proxy over valid face-detected observations
        closed_obs = sum(1 for obs in self.observations if not obs.eyes_detected)
        perclos = closed_obs / valid_count

        # Avoid treating zero blinks during startup warmup as fatigue
        if len(self.blink_times) == 0 and tracked_seconds < cfg.blink_warmup_sec:
            blink_score = 0.0
        else:
            blink_score = (
                max(0.0, 1.0 - blink_rate / cfg.blink_rate_reference_per_min)
                * cfg.blink_weight
            )

        perclos_score = (
            min(perclos / cfg.perclos_reference, 1.0) * cfg.perclos_weight
        )
        cfi = int((blink_score + perclos_score) * 100)

        if not face_detected:
            status = "NO FACE DETECTED"
        elif cfi < cfg.mild_fatigue_threshold:
            status = "GOOD SLEEP"
        elif cfi < cfg.high_fatigue_threshold:
            status = "MILD FATIGUE"
        else:
            status = "POOR SLEEP"

        return FatigueSnapshot(
            face_detected=face_detected,
            eyes_detected=eyes_detected,
            eye_state=eye_state,
            valid_observations=valid_count,
            tracked_seconds=tracked_seconds,
            is_ready=True,
            blink_count=self.blink_count,
            blink_rate=blink_rate,
            perclos=perclos,
            cfi=cfi,
            status=status,
        )


def resolve_cascade_path(filename: str, base_dir: Path | None = None) -> Path:
    """Resolve a Haar cascade XML path relative to project root or OpenCV data."""
    root = BASE_DIR if base_dir is None else Path(base_dir)
    local_candidate = root / filename
    if local_candidate.is_file():
        return local_candidate

    cv_candidate = Path(cv2.data.haarcascades) / filename
    if cv_candidate.is_file():
        return cv_candidate

    raise FileNotFoundError(
        f"Haar cascade file not found: {filename} "
        f"(checked {local_candidate} and {cv_candidate})"
    )


def _load_single_cascade(path: Path, label: str) -> cv2.CascadeClassifier:
    """Load a single Haar cascade XML file and verify it is non-empty."""
    try:
        cascade = cv2.CascadeClassifier(str(path))
    except (cv2.error, SystemError) as exc:
        raise RuntimeError(f"Failed to load {label} cascade: {path}") from exc
    if cascade.empty():
        raise RuntimeError(f"Failed to load {label} cascade: {path}")
    return cascade


def load_cascades(
    config: FatigueConfig,
    base_dir: Path | None = None,
) -> tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    """Load and validate face and eye Haar cascade classifiers."""
    face_path = resolve_cascade_path(config.face_cascade_filename, base_dir)
    eye_path = resolve_cascade_path(config.eye_cascade_filename, base_dir)
    return (
        _load_single_cascade(face_path, "face"),
        _load_single_cascade(eye_path, "eye"),
    )


def cfi_color(
    cfi: int | None,
    face_detected: bool,
    config: FatigueConfig,
) -> tuple[int, int, int]:
    if not face_detected:
        return (80, 80, 220)       # red
    if cfi is None:
        return (180, 180, 180)    # neutral gray during initialization
    if cfi < config.mild_fatigue_threshold:
        return (80, 200, 120)     # green
    if cfi < config.high_fatigue_threshold:
        return (60, 200, 220)     # amber
    return (80, 80, 220)          # red


def draw_bar(frame, x: int, y: int, bw: int, bh: int, value: float, color) -> None:
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (60, 60, 60), -1)
    fill = int(bw * min(max(value, 0.0), 1.0))
    cv2.rectangle(frame, (x, y), (x + fill, y + bh), color, -1)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (120, 120, 120), 1)


def _ear_state_color(eye_state: str) -> tuple[int, int, int]:
    if eye_state == "OPEN":
        return (80, 200, 120)
    if eye_state in ("CLOSED", "SUSTAINED_CLOSURE"):
        return (80, 80, 220)
    if eye_state == "CALIBRATING":
        return (60, 200, 220)
    if eye_state == "CALIB_FAILED":
        return (80, 140, 220)
    return (140, 140, 140)


def render_ear_panel(
    frame,
    ear_snapshot: EARSamplerSnapshot | None,
    landmark_result: LandmarkResult | None,
    show_wireframe: bool,
    config: FatigueConfig,
    blink_snapshot: TemporalBlinkSnapshot | None = None,
) -> None:
    """Draw the top-right translucent landmark, EAR, and temporal blink tracking card."""
    source = blink_snapshot if blink_snapshot is not None else ear_snapshot
    if source is None and landmark_result is None:
        return

    h, w = frame.shape[:2]
    compact = h < 580
    card_w = 228 if compact else 264
    card_h = 204 if compact else 232
    if w < card_w + 260 or h < card_h + 24:
        return

    x0 = w - card_w - 10
    y0 = 10
    roi = frame[y0 : y0 + card_h, x0 : x0 + card_w]
    overlay = roi.copy()
    overlay[:] = (15, 15, 15)
    cv2.addWeighted(overlay, config.sidebar_alpha, roi, 1.0 - config.sidebar_alpha, 0, roi)
    cv2.rectangle(frame, (x0, y0), (x0 + card_w, y0 + card_h), (60, 60, 60), 1)

    pad = x0 + 10
    cv2.putText(
        frame, "EAR & BLINK TRACKER", (pad, y0 + 19),
        cv2.FONT_HERSHEY_SIMPLEX, 0.39 if compact else 0.43, (190, 190, 190), 1,
    )
    mesh_text = f"[M] Mesh: {'ON' if show_wireframe else 'OFF'}"
    cv2.putText(
        frame, mesh_text, (pad, y0 + 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.33, (130, 180, 230) if show_wireframe else (140, 140, 140), 1,
    )
    cv2.line(frame, (pad, y0 + 42), (x0 + card_w - 10, y0 + 42), (50, 50, 50), 1)

    face_tracked = bool(landmark_result and landmark_result.face_detected)
    track_label = "TRACKING" if face_tracked else "NO FACE"
    track_color = (80, 200, 120) if face_tracked else (80, 80, 220)

    if source is None:
        eye_label = "UNAVAILABLE"
        eye_color = (140, 140, 140)
        ear_txt = "--"
        blinks_txt = "--"
        rate_txt = "--"
        dur_txt = "--"
        closure_txt = "--"
        foot_txt = "Calibrating..."
    else:
        eye_color = _ear_state_color(source.eye_state)
        if source.eye_state == "CALIBRATING":
            eye_label = f"CALIB {int(source.calibration_progress * 100)}%"
        elif source.eye_state == "SUSTAINED_CLOSURE":
            ms = blink_snapshot.sustained_closure_ms if blink_snapshot else 0.0
            eye_label = f"SUSTAINED ({ms:.0f}ms)"
        else:
            eye_label = source.eye_state

        if source.avg_ear is not None and source.left_ear is not None and source.right_ear is not None:
            ear_txt = f"{source.avg_ear:.3f} (L{source.left_ear:.2f} R{source.right_ear:.2f})"
        elif source.avg_ear is not None:
            ear_txt = f"{source.avg_ear:.3f}"
        else:
            ear_txt = "--"

        if blink_snapshot is not None:
            blinks_txt = str(blink_snapshot.blink_count)
            rate_txt = f"{blink_snapshot.blinks_per_min:.1f}/min"
            dur_txt = (
                f"{blink_snapshot.avg_blink_duration_ms:.0f} ms"
                if blink_snapshot.avg_blink_duration_ms is not None
                else "--"
            )
            closure_txt = (
                f"{blink_snapshot.eye_closure_ratio * 100:.1f}% (exp)"
                if blink_snapshot.eye_closure_ratio is not None
                else "--"
            )
            if blink_snapshot.close_threshold is not None and blink_snapshot.reopen_threshold is not None:
                foot_txt = (
                    f"C:{blink_snapshot.close_threshold:.2f} "
                    f"R:{blink_snapshot.reopen_threshold:.2f} | *exp proxy"
                )
            elif blink_snapshot.calibration_failed:
                foot_txt = "Calibration failed | *exp proxy"
            else:
                foot_txt = f"Calib: {int(blink_snapshot.calibration_progress * 100)}% | *exp proxy"
        else:
            blinks_txt = "0"
            rate_txt = "0.0/min"
            dur_txt = "--"
            closure_txt = "--"
            foot_txt = (
                f"Threshold: {source.threshold:.3f}"
                if source.threshold is not None
                else f"Calib: {int(source.calibration_progress * 100)}%"
            )

    step = 18 if compact else 21
    rows = [
        ("Track:", track_label, track_color),
        ("Eye state:", eye_label, eye_color),
        ("EAR:", ear_txt, (220, 220, 220)),
        ("Blinks:", f"{blinks_txt} ({rate_txt})", (220, 220, 220)),
        ("Avg dur:", dur_txt, (220, 220, 220)),
        ("Closure*:", closure_txt, (220, 220, 220)),
    ]
    for idx, (lbl, val, col) in enumerate(rows):
        ry = y0 + 58 + idx * step
        cv2.putText(
            frame, lbl, (pad, ry),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1,
        )
        cv2.putText(
            frame, val, (pad + 64, ry),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1,
        )

    cv2.putText(
        frame, foot_txt, (pad, y0 + card_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.31 if compact else 0.33, (130, 130, 130), 1,
    )


def render_hud(
    frame,
    snapshot: FatigueSnapshot,
    session_elapsed: float,
    config: FatigueConfig,
    ear_snapshot: EARSamplerSnapshot | None = None,
    landmark_result: LandmarkResult | None = None,
    show_wireframe: bool = True,
    blink_snapshot: TemporalBlinkSnapshot | None = None,
) -> None:
    """Draw the translucent sidebar HUD onto the frame."""
    h, w = frame.shape[:2]
    compact = h < 580
    panel_w = min(240 if compact else config.sidebar_width, w)
    bar_w = max(80, panel_w - 36)

    roi_panel = frame[:, :panel_w]
    overlay = roi_panel.copy()
    overlay[:] = (15, 15, 15)
    cv2.addWeighted(
        overlay, config.sidebar_alpha, roi_panel, 1.0 - config.sidebar_alpha, 0, roi_panel
    )

    color = cfi_color(snapshot.cfi, snapshot.face_detected, config)

    if compact:
        cv2.putText(
            frame, "CognitiveSense", (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2,
        )
        cv2.putText(
            frame, "Sleep quality inference", (14, 46),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 140, 140), 1,
        )
        cfi_text = f"CFI: {snapshot.cfi}" if snapshot.cfi is not None else "CFI: --"
        cfi_bar = (snapshot.cfi / 100.0) if snapshot.cfi is not None else 0.0
        cv2.putText(
            frame, cfi_text, (14, 86),
            cv2.FONT_HERSHEY_SIMPLEX, 1.15, color, 2,
        )
        draw_bar(frame, 14, 96, bar_w, 10, cfi_bar, color)
        cv2.putText(
            frame, snapshot.status, (14, 122),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2,
        )
        if not snapshot.is_ready:
            init_progress = min(
                snapshot.valid_observations / max(config.min_valid_observations, 1),
                snapshot.tracked_seconds / max(config.min_tracked_seconds, 0.1),
                1.0,
            )
            cv2.putText(
                frame,
                f"Init: {int(init_progress * 100)}% ({snapshot.valid_observations}/{config.min_valid_observations})",
                (14, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1,
            )
        cv2.putText(
            frame, "SIGNALS", (14, 162),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 100, 100), 1,
        )
        cv2.line(frame, (14, 168), (panel_w - 14, 168), (50, 50, 50), 1)
    else:
        cv2.putText(
            frame, "CognitiveSense", (18, 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (220, 220, 220), 2,
        )
        cv2.putText(
            frame, "Sleep quality inference", (18, 66),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1,
        )

        # CFI number + bar + status
        cfi_text = f"CFI: {snapshot.cfi}" if snapshot.cfi is not None else "CFI: --"
        cfi_bar = (snapshot.cfi / 100.0) if snapshot.cfi is not None else 0.0
        cv2.putText(
            frame, cfi_text, (18, 130),
            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3,
        )
        draw_bar(frame, 18, 145, 310, 14, cfi_bar, color)
        cv2.putText(
            frame, snapshot.status, (18, 185),
            cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2,
        )

        if not snapshot.is_ready:
            init_progress = min(
                snapshot.valid_observations / max(config.min_valid_observations, 1),
                snapshot.tracked_seconds / max(config.min_tracked_seconds, 0.1),
                1.0,
            )
            cv2.putText(
                frame,
                f"Initializing: {int(init_progress * 100)}% ({snapshot.valid_observations}/{config.min_valid_observations} frames)",
                (18, 208),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1,
            )

        # Signals section
        cv2.putText(
            frame, "SIGNALS", (18, 234),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 100, 100), 1,
        )
        cv2.line(frame, (18, 242), (340, 242), (50, 50, 50), 1)

    face_status = "DETECTED" if snapshot.face_detected else "NO FACE"
    face_color = (80, 200, 120) if snapshot.face_detected else (80, 80, 220)

    if not snapshot.face_detected:
        eye_text = "N/A (NO FACE)"
        eye_fill = 0.0
        eye_color = (120, 120, 120)
    elif snapshot.eyes_detected:
        eye_text = "YES"
        eye_fill = 1.0
        eye_color = (80, 160, 255)
    else:
        eye_text = "NO"
        eye_fill = 0.0
        eye_color = (80, 160, 255)

    blink_rate_text = f"{snapshot.blink_rate:.1f}/min" if snapshot.is_ready else "--"
    blink_rate_fill = (
        min(snapshot.blink_rate / config.blink_rate_reference_per_min, 1.0)
        if snapshot.is_ready
        else 0.0
    )

    perclos_text = (
        f"{snapshot.perclos * 100:.1f}%" if snapshot.perclos is not None else "--"
    )
    perclos_fill = (
        (snapshot.perclos / config.perclos_reference)
        if snapshot.perclos is not None
        else 0.0
    )

    metrics = [
        ("Face", face_status, 1.0 if snapshot.face_detected else 0.0, face_color),
        ("Eyes open", eye_text, eye_fill, eye_color),
        ("Blink rate", blink_rate_text, blink_rate_fill, (80, 160, 255)),
        ("PERCLOS (proxy)", perclos_text, perclos_fill, (80, 160, 255)),
        ("Blinks", str(snapshot.blink_count), min(snapshot.blink_count / 50.0, 1.0), (80, 160, 255)),
    ]

    x_pad = 14 if compact else 18
    y_start = 188 if compact else 266
    y_step = 42 if compact else 50
    label_scale = 0.36 if compact else 0.40
    val_scale = 0.48 if compact else 0.58
    val_dy = 15 if compact else 18
    bar_dy = 23 if compact else 28
    metric_bar_w = bar_w if compact else 310

    for i, (label, val, bar_fill, bar_color) in enumerate(metrics):
        y = y_start + i * y_step
        cv2.putText(
            frame, label, (x_pad, y),
            cv2.FONT_HERSHEY_SIMPLEX, label_scale, (160, 160, 160), 1,
        )
        cv2.putText(
            frame, val, (x_pad, y + val_dy),
            cv2.FONT_HERSHEY_SIMPLEX, val_scale, (220, 220, 220), 1,
        )
        draw_bar(frame, x_pad, y + bar_dy, metric_bar_w, 5, bar_fill, bar_color)

    # Privacy badge
    cv2.rectangle(frame, (12, h - 42), (min(panel_w - 12, 225), h - 14), (30, 30, 30), -1)
    cv2.putText(
        frame, "LOCAL ONLY  |  NO DATA SENT", (16, h - 23),
        cv2.FONT_HERSHEY_SIMPLEX, 0.33 if compact else 0.35, (80, 200, 120), 1,
    )

    # Session timer
    t_str = time.strftime("%M:%S", time.gmtime(max(0.0, session_elapsed)))
    cv2.putText(
        frame, f"Session  {t_str}", (x_pad, h - 54),
        cv2.FONT_HERSHEY_SIMPLEX, 0.36 if compact else 0.38, (100, 100, 100), 1,
    )

    render_ear_panel(
        frame,
        ear_snapshot,
        landmark_result,
        show_wireframe,
        config,
        blink_snapshot=blink_snapshot,
    )


def is_valid_frame(frame, min_mean: float = 0.5) -> bool:
    """Return True if frame is non-empty and not completely black."""
    if frame is None:
        return False
    size = getattr(frame, "size", 0)
    shape = getattr(frame, "shape", ())
    if size <= 0 or len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
        return False
    return float(frame.mean()) >= min_mean


def _configure_capture(cap: cv2.VideoCapture, config: FatigueConfig) -> None:
    act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if (act_w, act_h) != (config.frame_width, config.frame_height):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)


def _try_open_backend(
    camera_index: int,
    backend: int | None,
    config: FatigueConfig,
) -> tuple[cv2.VideoCapture | None, object | None]:
    """Open a VideoCapture backend and verify it produces a valid non-black frame."""
    cap = (
        cv2.VideoCapture(camera_index, backend)
        if backend is not None
        else cv2.VideoCapture(camera_index)
    )
    if not cap.isOpened():
        cap.release()
        return None, None

    _configure_capture(cap, config)
    for _ in range(max(1, config.init_probe_frames)):
        ret, frame = cap.read()
        if ret and is_valid_frame(frame, config.min_frame_mean):
            return cap, frame

    cap.release()
    return None, None


def open_camera(
    config: FatigueConfig,
) -> tuple[cv2.VideoCapture | None, object | None, str]:
    """Open webcam using MSMF first on Windows, falling back to DirectShow."""
    if sys.platform == "win32":
        candidates: list[tuple[int | None, str]] = [
            (cv2.CAP_MSMF, "MSMF"),
            (cv2.CAP_DSHOW, "DSHOW"),
        ]
    else:
        candidates = [(None, "DEFAULT")]

    for backend, label in candidates:
        cap, frame = _try_open_backend(config.camera_index, backend, config)
        if cap is not None:
            try:
                backend_name = cap.getBackendName() or label
            except Exception:
                backend_name = label
            return cap, frame, backend_name

    return None, None, ""


class CameraCaptureWorker:
    """Background capture thread providing the latest valid camera frame."""

    def __init__(
        self,
        cap: cv2.VideoCapture,
        config: FatigueConfig,
        initial_frame=None,
    ) -> None:
        self._cap = cap
        self._config = config
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_frame = initial_frame
        self._latest_seq = 1 if initial_frame is not None else 0
        self._consecutive_failures = 0
        self._fatal_error: str | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="CognisenseCaptureWorker",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                ret, frame = self._cap.read()
            except Exception as exc:
                with self._lock:
                    self._fatal_error = f"Camera capture error: {exc}"
                break

            if ret and is_valid_frame(frame, self._config.min_frame_mean):
                with self._lock:
                    self._latest_frame = frame
                    self._latest_seq += 1
                    self._consecutive_failures = 0
                continue

            with self._lock:
                self._consecutive_failures += 1
                failures = self._consecutive_failures
                if failures >= self._config.max_consecutive_read_failures:
                    self._fatal_error = (
                        f"Camera failed to deliver valid frames "
                        f"({failures} consecutive invalid/black frames)."
                    )
                    break

            self._stop_event.wait(0.02)

    def get_latest_frame(self, last_seq: int) -> tuple[int, object | None, str | None]:
        """Return (seq, frame_or_none, fatal_error_or_none) without blocking."""
        with self._lock:
            if self._fatal_error is not None:
                return self._latest_seq, None, self._fatal_error
            if self._latest_seq > last_seq and self._latest_frame is not None:
                return self._latest_seq, self._latest_frame, None
            return self._latest_seq, None, None

    def stop(self) -> None:
        """Signal the capture thread to stop and always release VideoCapture."""
        self._stop_event.set()
        try:
            if self._thread.is_alive():
                self._thread.join(timeout=2.0)
        finally:
            self._cap.release()


def is_wireframe_toggle(key: int) -> bool:
    """Return True if M or m was pressed to toggle facial wireframe."""
    return (key & 0xFF) in (ord("m"), ord("M"))


def should_exit(window_title: str, key: int) -> bool:
    """Return True if Q, q, Esc was pressed or the OpenCV window was closed."""
    key_code = key & 0xFF
    if key_code in (ord("q"), ord("Q"), 27):
        return True
    try:
        if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
            return True
    except cv2.error:
        return True
    return False


def main(
    config: FatigueConfig | None = None,
    landmark_tracker: FacialLandmarkTracker | None = None,
) -> int:
    """Run the webcam fatigue detection loop."""
    cfg = config or FatigueConfig()

    try:
        face_cascade, eye_cascade = load_cascades(cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error loading cascade classifiers: {exc}", file=sys.stderr)
        return 1

    try:
        lm_tracker = landmark_tracker or FacialLandmarkTracker(LandmarkConfig())
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error loading facial landmark model: {exc}", file=sys.stderr)
        return 1

    init_start = time.monotonic()
    cap, initial_frame, backend_name = open_camera(cfg)
    if cap is None:
        print(
            f"Error: Unable to acquire valid frames from camera index {cfg.camera_index} "
            "(both Media Foundation and DirectShow failed or produced black frames).",
            file=sys.stderr,
        )
        return 1

    init_elapsed = time.monotonic() - init_start
    act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    print(
        f"Camera initialized: backend={backend_name}, "
        f"resolution={act_w}x{act_h}, startup={init_elapsed:.2f}s"
    )
    print("CognitiveSense running — press Q or Esc to quit, M to toggle wireframe")

    worker = CameraCaptureWorker(cap, cfg, initial_frame=initial_frame)
    tracker = FatigueTracker(cfg)
    blink_analyzer = TemporalBlinkAnalyzer(BlinkConfig(), EARConfig())
    session_start = time.monotonic()
    last_seq = 0
    first_display = True
    show_wireframe = True
    exit_code = 0

    try:
        cv2.namedWindow(cfg.window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(cfg.window_title, cfg.window_width, cfg.window_height)
        cv2.moveWindow(cfg.window_title, cfg.window_pos_x, cfg.window_pos_y)
        cv2.waitKey(1)

        worker.start()

        while True:
            seq, frame, cam_error = worker.get_latest_frame(last_seq)
            if cam_error is not None:
                print(f"Error: {cam_error}", file=sys.stderr)
                exit_code = 1
                break

            if frame is None:
                key = cv2.waitKey(cfg.idle_wait_ms)
                if is_wireframe_toggle(key):
                    show_wireframe = not show_wireframe
                if should_exit(cfg.window_title, key):
                    break
                continue

            last_seq = seq
            frame = frame.copy()
            now = time.monotonic()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=cfg.face_scale_factor,
                minNeighbors=cfg.face_min_neighbors,
                minSize=cfg.face_min_size,
            )

            face_detected = len(faces) > 0
            eyes_detected = False

            for (fx, fy, fw, fh) in faces[:1]:
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (60, 60, 60), 1)
                roi_gray = gray[fy : fy + fh // 2, fx : fx + fw]

                eyes = eye_cascade.detectMultiScale(
                    roi_gray,
                    scaleFactor=cfg.eye_scale_factor,
                    minNeighbors=cfg.eye_min_neighbors,
                    minSize=cfg.eye_min_size,
                )

                if len(eyes) >= cfg.min_eyes_for_open:
                    eyes_detected = True
                    for (ex, ey, ew, eh) in eyes[:2]:
                        cx = fx + ex + ew // 2
                        cy = fy + ey + eh // 2
                        cv2.circle(frame, (cx, cy), 8, (0, 255, 180), 2)
                        cv2.circle(frame, (cx, cy), 2, (0, 255, 180), -1)

            snapshot = tracker.update(
                face_detected=face_detected,
                eyes_detected=eyes_detected,
                timestamp=now,
            )

            landmark_result = lm_tracker.update(gray, fallback_face_boxes=faces)
            blink_snapshot = blink_analyzer.update(landmark_result.landmarks, timestamp=now)
            if (
                show_wireframe
                and landmark_result.face_detected
                and landmark_result.landmarks is not None
            ):
                draw_facial_wireframe(
                    frame,
                    landmark_result.landmarks,
                    eye_state=blink_snapshot.eye_state,
                )

            render_hud(
                frame,
                snapshot,
                now - session_start,
                cfg,
                landmark_result=landmark_result,
                show_wireframe=show_wireframe,
                blink_snapshot=blink_snapshot,
            )
            cv2.imshow(cfg.window_title, frame)
            if first_display:
                cv2.setWindowProperty(cfg.window_title, cv2.WND_PROP_TOPMOST, 1)
                cv2.waitKey(1)
                cv2.setWindowProperty(cfg.window_title, cv2.WND_PROP_TOPMOST, 0)
                first_display = False

            key = cv2.waitKey(1)
            if is_wireframe_toggle(key):
                show_wireframe = not show_wireframe
            if should_exit(cfg.window_title, key):
                break
    finally:
        worker.stop()
        cv2.destroyAllWindows()

    print(f"Session complete. Total blinks: {tracker.blink_count}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
