"""68-point facial landmark detection, smoothing, validation, and wireframe rendering."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import dlib
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent

# Standard iBUG 68-point facial landmark index groups
JAWLINE_INDICES = list(range(0, 17))
RIGHT_EYEBROW_INDICES = list(range(17, 22))
LEFT_EYEBROW_INDICES = list(range(22, 27))
NOSE_BRIDGE_INDICES = list(range(27, 31))
NOSE_CONTOUR_INDICES = [30, 31, 32, 33, 34, 35]
RIGHT_EYE_INDICES = list(range(36, 42))  # Subject's right eye (image left)
LEFT_EYE_INDICES = list(range(42, 48))   # Subject's left eye (image right)
OUTER_LIPS_INDICES = list(range(48, 60))
INNER_LIPS_INDICES = list(range(60, 68))


@dataclass(frozen=True)
class LandmarkConfig:
    """Configuration for 68-point facial landmark tracking."""

    model_filename: str = "shape_predictor_68_face_landmarks.dat"
    detection_scale: float = 0.5
    smoothing_alpha: float = 0.55
    max_jump_ratio: float = 0.35
    min_in_bounds_ratio: float = 0.5


@dataclass(frozen=True)
class LandmarkResult:
    """Output of a single frame's landmark tracking pass."""

    face_detected: bool
    face_box: tuple[int, int, int, int] | None
    landmarks: np.ndarray | None
    source: str  # "dlib_hog", "haar_fallback", or "none"


def resolve_landmark_model_path(
    filename: str,
    base_dir: Path | None = None,
) -> Path:
    """Resolve and validate the 68-point landmark predictor model path."""
    candidate = Path(filename)
    if not candidate.is_absolute():
        root = BASE_DIR if base_dir is None else Path(base_dir)
        candidate = root / filename

    if not candidate.is_file():
        raise FileNotFoundError(f"Landmark model file not found: {candidate}")
    if candidate.stat().st_size <= 0:
        raise RuntimeError(f"Landmark model file is empty: {candidate}")
    return candidate


def load_landmark_predictor(model_path: Path):
    """Load and validate a dlib shape_predictor model."""
    resolved = resolve_landmark_model_path(str(model_path))
    try:
        return dlib.shape_predictor(str(resolved))
    except Exception as exc:
        raise RuntimeError(f"Failed to load landmark predictor from {resolved}: {exc}") from exc


def validate_landmarks(
    points: Any,
    frame_width: int,
    frame_height: int,
    min_in_bounds_ratio: float = 0.5,
) -> np.ndarray | None:
    """Validate (68, 2) landmark array and clamp coordinates inside frame bounds."""
    if frame_width <= 0 or frame_height <= 0 or points is None:
        return None

    arr = np.asarray(points, dtype=np.float32)
    if arr.shape != (68, 2) or not np.all(np.isfinite(arr)):
        return None

    margin_x = 0.1 * frame_width
    margin_y = 0.1 * frame_height
    in_bounds = (
        (arr[:, 0] >= -margin_x)
        & (arr[:, 0] <= frame_width - 1 + margin_x)
        & (arr[:, 1] >= -margin_y)
        & (arr[:, 1] <= frame_height - 1 + margin_y)
    )
    if float(np.mean(in_bounds)) < min_in_bounds_ratio:
        return None

    clamped = arr.copy()
    clamped[:, 0] = np.clip(clamped[:, 0], 0.0, float(frame_width - 1))
    clamped[:, 1] = np.clip(clamped[:, 1], 0.0, float(frame_height - 1))
    return clamped


class LandmarkSmoother:
    """Exponential moving average smoother for 68-point landmarks."""

    def __init__(self, alpha: float = 0.55, max_jump_ratio: float = 0.35) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0.0, 1.0]")
        self.alpha = alpha
        self.max_jump_ratio = max_jump_ratio
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def smooth(self, points: np.ndarray, face_width: float = 100.0) -> np.ndarray:
        """Apply EMA smoothing while resetting cleanly on large head jumps."""
        current = np.asarray(points, dtype=np.float32)
        if self._prev is None:
            self._prev = current.copy()
            return self._prev.copy()

        prev_center = np.mean(self._prev, axis=0)
        curr_center = np.mean(current, axis=0)
        shift = float(np.linalg.norm(curr_center - prev_center))
        jump_limit = max(10.0, float(face_width) * self.max_jump_ratio)

        if shift > jump_limit:
            self._prev = current.copy()
        else:
            self._prev = self.alpha * current + (1.0 - self.alpha) * self._prev

        return self._prev.copy()


class FacialLandmarkTracker:
    """Tracks one primary face and extracts smoothed 68-point facial landmarks."""

    def __init__(
        self,
        config: LandmarkConfig | None = None,
        predictor=None,
        detector=None,
        base_dir: Path | None = None,
    ) -> None:
        self.config = config or LandmarkConfig()
        if predictor is None:
            model_path = resolve_landmark_model_path(self.config.model_filename, base_dir)
            self._predictor = load_landmark_predictor(model_path)
        else:
            self._predictor = predictor

        self._detector = dlib.get_frontal_face_detector() if detector is None else detector
        self._smoother = LandmarkSmoother(
            alpha=self.config.smoothing_alpha,
            max_jump_ratio=self.config.max_jump_ratio,
        )

    def _detect_primary_face(
        self,
        gray_frame: np.ndarray,
        fallback_face_boxes=None,
    ) -> tuple[dlib.rectangle | None, str]:
        h, w = gray_frame.shape[:2]
        scale = self.config.detection_scale

        if 0.1 < scale < 1.0 and min(w, h) >= 160:
            small_w = max(1, int(round(w * scale)))
            small_h = max(1, int(round(h * scale)))
            small_gray = cv2.resize(gray_frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
            inv = 1.0 / scale
            rects = self._detector(small_gray, 0)
            if len(rects) > 0:
                best = max(rects, key=lambda r: max(0, r.width()) * max(0, r.height()))
                full_rect = dlib.rectangle(
                    int(round(best.left() * inv)),
                    int(round(best.top() * inv)),
                    int(round(best.right() * inv)),
                    int(round(best.bottom() * inv)),
                )
                return full_rect, "dlib_hog"
        else:
            rects = self._detector(gray_frame, 0)
            if len(rects) > 0:
                best = max(rects, key=lambda r: max(0, r.width()) * max(0, r.height()))
                return best, "dlib_hog"

        if fallback_face_boxes is not None and len(fallback_face_boxes) > 0:
            fx, fy, fw, fh = max(fallback_face_boxes, key=lambda b: int(b[2]) * int(b[3]))
            return dlib.rectangle(int(fx), int(fy), int(fx + fw), int(fy + fh)), "haar_fallback"

        return None, "none"

    @staticmethod
    def _extract_points(shape) -> np.ndarray:
        return np.array(
            [(shape.part(i).x, shape.part(i).y) for i in range(68)],
            dtype=np.float32,
        )

    def update(
        self,
        gray_frame: np.ndarray,
        fallback_face_boxes=None,
    ) -> LandmarkResult:
        """Detect primary face in grayscale frame and return smoothed 68 landmarks."""
        if gray_frame is None or gray_frame.size == 0 or len(gray_frame.shape) < 2:
            self._smoother.reset()
            return LandmarkResult(False, None, None, "none")

        h, w = gray_frame.shape[:2]
        rect, source = self._detect_primary_face(gray_frame, fallback_face_boxes)
        if rect is None:
            self._smoother.reset()
            return LandmarkResult(False, None, None, "none")

        shape = self._predictor(gray_frame, rect)
        raw_points = self._extract_points(shape)
        valid_points = validate_landmarks(
            raw_points,
            frame_width=w,
            frame_height=h,
            min_in_bounds_ratio=self.config.min_in_bounds_ratio,
        )
        if valid_points is None:
            self._smoother.reset()
            return LandmarkResult(False, None, None, "none")

        face_w = max(1, rect.right() - rect.left())
        smoothed = self._smoother.smooth(valid_points, face_width=float(face_w))
        clamped = validate_landmarks(smoothed, frame_width=w, frame_height=h)
        if clamped is None:
            self._smoother.reset()
            return LandmarkResult(False, None, None, "none")

        box = (
            max(0, int(rect.left())),
            max(0, int(rect.top())),
            max(1, int(rect.right() - rect.left())),
            max(1, int(rect.bottom() - rect.top())),
        )
        return LandmarkResult(
            face_detected=True,
            face_box=box,
            landmarks=clamped,
            source=source,
        )


def _draw_polyline(
    frame: np.ndarray,
    pts: np.ndarray,
    indices: list[int],
    color: tuple[int, int, int],
    closed: bool = False,
    thickness: int = 1,
) -> None:
    poly = np.round(pts[indices]).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [poly], isClosed=closed, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def draw_facial_wireframe(
    frame: np.ndarray,
    landmarks: np.ndarray,
    eye_state: str = "OPEN",
) -> None:
    """Render connected facial wireframe contours over the video frame."""
    if frame is None or landmarks is None:
        return
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (68, 2):
        return

    contour_color = (180, 150, 70)   # subtle steel/cyan wireframe
    brow_color = (200, 180, 90)
    nose_color = (190, 165, 80)
    lip_color = (165, 130, 195)

    if eye_state in ("CLOSED", "SUSTAINED_CLOSURE"):
        eye_color = (70, 90, 235)     # red/amber when eyes closed or sustained closure
    elif eye_state == "CALIBRATING":
        eye_color = (60, 200, 220)    # amber during calibration
    else:
        eye_color = (120, 240, 160)   # green/cyan when open

    # Jawline, eyebrows, nose bridge + contour, outer/inner lips
    _draw_polyline(frame, pts, JAWLINE_INDICES, contour_color, closed=False, thickness=1)
    _draw_polyline(frame, pts, RIGHT_EYEBROW_INDICES, brow_color, closed=False, thickness=1)
    _draw_polyline(frame, pts, LEFT_EYEBROW_INDICES, brow_color, closed=False, thickness=1)
    _draw_polyline(frame, pts, NOSE_BRIDGE_INDICES, nose_color, closed=False, thickness=1)
    _draw_polyline(frame, pts, NOSE_CONTOUR_INDICES, nose_color, closed=True, thickness=1)
    _draw_polyline(frame, pts, OUTER_LIPS_INDICES, lip_color, closed=True, thickness=1)
    _draw_polyline(frame, pts, INNER_LIPS_INDICES, lip_color, closed=True, thickness=1)

    # Structural nose-to-brow wireframe links
    for a, b in ((21, 27), (22, 27)):
        p1 = tuple(np.round(pts[a]).astype(int))
        p2 = tuple(np.round(pts[b]).astype(int))
        cv2.line(frame, p1, p2, (120, 110, 65), 1, cv2.LINE_AA)

    # Left and right 6-point eye contours
    _draw_polyline(frame, pts, RIGHT_EYE_INDICES, eye_color, closed=True, thickness=1)
    _draw_polyline(frame, pts, LEFT_EYE_INDICES, eye_color, closed=True, thickness=1)

    # Subtle landmark nodes on eye corners/lids
    for idx in RIGHT_EYE_INDICES + LEFT_EYE_INDICES:
        cx, cy = int(round(pts[idx, 0])), int(round(pts[idx, 1]))
        cv2.circle(frame, (cx, cy), 1, eye_color, -1, cv2.LINE_AA)
