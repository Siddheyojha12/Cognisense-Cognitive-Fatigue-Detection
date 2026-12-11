"""Eye Aspect Ratio (EAR) calculation, baseline calibration, and eye-state tracking."""

from dataclasses import dataclass
import numpy as np

from cognisense.landmarks import LEFT_EYE_INDICES, RIGHT_EYE_INDICES


@dataclass(frozen=True)
class EARConfig:
    """Configurable parameters for EAR calculation and baseline calibration."""

    calibration_frames: int = 45
    max_calibration_attempts: int = 300
    min_plausible_open_ear: float = 0.12
    threshold_ratio: float = 0.72
    min_threshold: float = 0.14
    max_threshold: float = 0.28
    closed_consec_frames: int = 1


@dataclass(frozen=True)
class EARSamplerSnapshot:
    """Per-frame EAR telemetry (kept separate from the existing CFI score)."""

    left_ear: float | None
    right_ear: float | None
    avg_ear: float | None
    eye_state: str  # "OPEN", "CLOSED", "CALIBRATING", or "UNAVAILABLE"
    calibrated: bool
    calibration_progress: float
    baseline_ear: float | None
    threshold: float | None
    calibration_failed: bool = False


def compute_ear(eye_points: np.ndarray) -> float | None:
    """Compute Eye Aspect Ratio for 6 ordered eye landmarks [p0..p5]."""
    if eye_points is None:
        return None
    pts = np.asarray(eye_points, dtype=np.float32)
    if pts.shape != (6, 2) or not np.all(np.isfinite(pts)):
        return None

    horiz = float(np.linalg.norm(pts[0] - pts[3]))
    if horiz <= 1e-6:
        return None

    vert_1 = float(np.linalg.norm(pts[1] - pts[5]))
    vert_2 = float(np.linalg.norm(pts[2] - pts[4]))
    return (vert_1 + vert_2) / (2.0 * horiz)


def extract_eye_ears(
    landmarks: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """Return (left_ear, right_ear, avg_ear) from a (68, 2) landmark array.

    Uses anatomical subject left/right indices (42..47 for left eye, 36..41 for right eye).
    """
    if landmarks is None:
        return None, None, None
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (68, 2):
        return None, None, None

    right_ear = compute_ear(pts[RIGHT_EYE_INDICES])
    left_ear = compute_ear(pts[LEFT_EYE_INDICES])
    if left_ear is None or right_ear is None:
        return left_ear, right_ear, None

    avg_ear = (left_ear + right_ear) / 2.0
    return left_ear, right_ear, avg_ear


class EyeAspectRatioMonitor:
    """Calibrates resting EAR baseline and classifies eye OPEN / CLOSED state."""

    def __init__(self, config: EARConfig | None = None) -> None:
        self.config = config or EARConfig()
        self._calibration_samples: list[float] = []
        self._calibration_attempts: int = 0
        self.calibration_failed: bool = False
        self.baseline_ear: float | None = None
        self.threshold: float | None = None
        self._closed_streak: int = 0

    @property
    def is_calibrated(self) -> bool:
        return self.threshold is not None

    def reset_calibration(self) -> None:
        self._calibration_samples.clear()
        self._calibration_attempts = 0
        self.calibration_failed = False
        self.baseline_ear = None
        self.threshold = None
        self._closed_streak = 0

    def update(self, landmarks: np.ndarray | None) -> EARSamplerSnapshot:
        """Compute left/right/avg EAR and classify eye state for one frame."""
        cfg = self.config
        left_ear, right_ear, avg_ear = extract_eye_ears(landmarks)

        if avg_ear is None:
            self._closed_streak = 0
            progress = (
                1.0
                if self.is_calibrated
                else min(1.0, len(self._calibration_samples) / max(1, cfg.calibration_frames))
            )
            return EARSamplerSnapshot(
                left_ear=left_ear,
                right_ear=right_ear,
                avg_ear=None,
                eye_state="UNAVAILABLE",
                calibrated=self.is_calibrated,
                calibration_progress=progress,
                baseline_ear=self.baseline_ear,
                threshold=self.threshold,
                calibration_failed=self.calibration_failed,
            )

        if not self.is_calibrated:
            if self.calibration_failed:
                return EARSamplerSnapshot(
                    left_ear=left_ear,
                    right_ear=right_ear,
                    avg_ear=avg_ear,
                    eye_state="UNAVAILABLE",
                    calibrated=False,
                    calibration_progress=0.0,
                    baseline_ear=None,
                    threshold=None,
                    calibration_failed=True,
                )

            self._calibration_attempts += 1
            if avg_ear >= cfg.min_plausible_open_ear:
                self._calibration_samples.append(avg_ear)

            target = max(1, cfg.calibration_frames)
            progress = min(1.0, len(self._calibration_samples) / target)
            if len(self._calibration_samples) >= target:
                baseline = float(np.median(self._calibration_samples))
                raw_thr = baseline * cfg.threshold_ratio
                self.baseline_ear = baseline
                self.threshold = float(
                    min(cfg.max_threshold, max(cfg.min_threshold, raw_thr))
                )
            elif self._calibration_attempts >= max(target, cfg.max_calibration_attempts):
                self.calibration_failed = True
                return EARSamplerSnapshot(
                    left_ear=left_ear,
                    right_ear=right_ear,
                    avg_ear=avg_ear,
                    eye_state="UNAVAILABLE",
                    calibrated=False,
                    calibration_progress=progress,
                    baseline_ear=None,
                    threshold=None,
                    calibration_failed=True,
                )
            else:
                return EARSamplerSnapshot(
                    left_ear=left_ear,
                    right_ear=right_ear,
                    avg_ear=avg_ear,
                    eye_state="CALIBRATING",
                    calibrated=False,
                    calibration_progress=progress,
                    baseline_ear=None,
                    threshold=None,
                    calibration_failed=False,
                )

        assert self.threshold is not None
        if avg_ear < self.threshold:
            self._closed_streak += 1
        else:
            self._closed_streak = 0

        eye_state = (
            "CLOSED"
            if self._closed_streak >= max(1, cfg.closed_consec_frames)
            else "OPEN"
        )
        return EARSamplerSnapshot(
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            eye_state=eye_state,
            calibrated=True,
            calibration_progress=1.0,
            baseline_ear=self.baseline_ear,
            threshold=self.threshold,
        )
