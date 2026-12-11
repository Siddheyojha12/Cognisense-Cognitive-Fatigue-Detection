from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import dlib
import numpy as np

from cognisense.ear import (
    EARConfig,
    EyeAspectRatioMonitor,
    compute_ear,
    extract_eye_ears,
)
from cognisense.landmarks import (
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    FacialLandmarkTracker,
    LandmarkConfig,
    LandmarkResult,
    LandmarkSmoother,
    draw_facial_wireframe,
    load_landmark_predictor,
    resolve_landmark_model_path,
    validate_landmarks,
)
from demo import (
    FatigueConfig,
    FatigueTracker,
    is_wireframe_toggle,
    main,
    render_hud,
)


def make_synthetic_landmarks(
    cx: float = 320.0,
    cy: float = 240.0,
    eye_open_ratio: float = 0.30,
) -> np.ndarray:
    """Create a plausible synthetic (68, 2) facial landmark layout."""
    pts = np.zeros((68, 2), dtype=np.float32)

    # Jawline 0..16
    for i in range(17):
        t = (i - 8) / 8.0
        pts[i] = [cx + t * 80.0, cy + 75.0 - (t * t) * 45.0]

    # Right eyebrow 17..21, Left eyebrow 22..26
    for i, idx in enumerate(range(17, 22)):
        pts[idx] = [cx - 55.0 + i * 10.0, cy - 45.0 - (2 - abs(i - 2)) * 3.0]
    for i, idx in enumerate(range(22, 27)):
        pts[idx] = [cx + 15.0 + i * 10.0, cy - 45.0 - (2 - abs(i - 2)) * 3.0]

    # Nose bridge 27..30 and nose contour 31..35
    for i, idx in enumerate(range(27, 31)):
        pts[idx] = [cx, cy - 25.0 + i * 14.0]
    for i, idx in enumerate(range(31, 36)):
        pts[idx] = [cx - 16.0 + i * 8.0, cy + 25.0]

    # Standard 6-point eyes (width=30, vertical offset = eye_open_ratio * 30)
    w = 30.0
    dy = eye_open_ratio * w * 0.5
    for eye_cx, indices in ((cx - 35.0, RIGHT_EYE_INDICES), (cx + 35.0, LEFT_EYE_INDICES)):
        pts[indices[0]] = [eye_cx - w / 2, cy - 20.0]
        pts[indices[1]] = [eye_cx - w / 6, cy - 20.0 - dy]
        pts[indices[2]] = [eye_cx + w / 6, cy - 20.0 - dy]
        pts[indices[3]] = [eye_cx + w / 2, cy - 20.0]
        pts[indices[4]] = [eye_cx + w / 6, cy - 20.0 + dy]
        pts[indices[5]] = [eye_cx - w / 6, cy - 20.0 + dy]

    # Outer lips 48..59
    for i, idx in enumerate(range(48, 60)):
        ang = (2.0 * np.pi * i) / 12.0
        pts[idx] = [cx + 28.0 * np.cos(ang), cy + 50.0 + 10.0 * np.sin(ang)]

    # Inner lips 60..67
    for i, idx in enumerate(range(60, 68)):
        ang = (2.0 * np.pi * i) / 8.0
        pts[idx] = [cx + 16.0 * np.cos(ang), cy + 50.0 + 4.0 * np.sin(ang)]

    return pts


class _FakePoint:
    def __init__(self, x: float, y: float) -> None:
        self.x = int(round(x))
        self.y = int(round(y))


class _FakeShape:
    def __init__(self, pts: np.ndarray) -> None:
        self._pts = pts

    def part(self, idx: int) -> _FakePoint:
        return _FakePoint(self._pts[idx, 0], self._pts[idx, 1])


class TestLandmarksAndEAR(unittest.TestCase):
    def test_1_landmark_model_loads_real_dat_file(self) -> None:
        cfg = LandmarkConfig()
        path = resolve_landmark_model_path(cfg.model_filename)
        self.assertTrue(path.is_file())
        predictor = load_landmark_predictor(path)
        self.assertIsNotNone(predictor)

    def test_2_missing_and_invalid_model_files_raise(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_landmark_model_path("missing_landmark_model.dat")

        with tempfile.TemporaryDirectory() as tmp:
            empty_dat = Path(tmp) / "empty.dat"
            empty_dat.write_bytes(b"")
            with self.assertRaises(RuntimeError):
                resolve_landmark_model_path("empty.dat", base_dir=Path(tmp))

            corrupt_dat = Path(tmp) / "corrupt.dat"
            corrupt_dat.write_bytes(b"not a valid dlib model")
            with self.assertRaises(RuntimeError):
                load_landmark_predictor(corrupt_dat)

    def test_3_landmark_coordinate_validation(self) -> None:
        valid = make_synthetic_landmarks(320.0, 240.0)
        res = validate_landmarks(valid, frame_width=640, frame_height=480)
        self.assertIsNotNone(res)
        self.assertEqual(res.shape, (68, 2))

        # Slight edge overhang clamps cleanly
        overhang = valid.copy()
        overhang[0] = [-5.0, 500.0]
        clamped = validate_landmarks(overhang, frame_width=640, frame_height=480)
        self.assertIsNotNone(clamped)
        self.assertEqual(clamped[0, 0], 0.0)
        self.assertEqual(clamped[0, 1], 479.0)

        # Wrong shape, NaN, and wildly out-of-frame coordinates rejected
        self.assertIsNone(validate_landmarks(np.zeros((10, 2)), 640, 480))
        nan_pts = valid.copy()
        nan_pts[5, 0] = np.nan
        self.assertIsNone(validate_landmarks(nan_pts, 640, 480))
        offscreen = valid + 5000.0
        self.assertIsNone(validate_landmarks(offscreen, 640, 480))

    def test_4_ear_calculations(self) -> None:
        pts_open = make_synthetic_landmarks(eye_open_ratio=0.32)
        left_ear, right_ear, avg_ear = extract_eye_ears(pts_open)
        self.assertIsNotNone(left_ear)
        self.assertIsNotNone(right_ear)
        self.assertIsNotNone(avg_ear)
        self.assertAlmostEqual(left_ear, 0.32, places=3)
        self.assertAlmostEqual(right_ear, 0.32, places=3)
        self.assertAlmostEqual(avg_ear, 0.32, places=3)

        pts_closed = make_synthetic_landmarks(eye_open_ratio=0.08)
        left_c, right_c, avg_c = extract_eye_ears(pts_closed)
        self.assertAlmostEqual(left_c, 0.08, places=3)
        self.assertAlmostEqual(right_c, 0.08, places=3)
        self.assertAlmostEqual(avg_c, 0.08, places=3)

        # Degenerate zero-width eye returns None safely
        zero_eye = np.zeros((6, 2), dtype=np.float32)
        self.assertIsNone(compute_ear(zero_eye))

    def test_5_eye_open_and_closed_classification_with_calibration(self) -> None:
        cfg = EARConfig(
            calibration_frames=5,
            threshold_ratio=0.72,
            min_threshold=0.14,
            max_threshold=0.28,
        )
        monitor = EyeAspectRatioMonitor(cfg)
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.10)

        # First 4 valid frames remain in CALIBRATING
        for i in range(4):
            snap = monitor.update(open_pts)
            self.assertEqual(snap.eye_state, "CALIBRATING")
            self.assertFalse(snap.calibrated)

        # Blink during calibration (< min_plausible_open_ear) must not skew baseline
        snap_blink = monitor.update(make_synthetic_landmarks(eye_open_ratio=0.05))
        self.assertEqual(snap_blink.eye_state, "CALIBRATING")

        # 5th valid open-eye frame completes calibration (~0.30 * 0.72 = 0.216)
        snap_cal = monitor.update(open_pts)
        self.assertTrue(snap_cal.calibrated)
        self.assertEqual(snap_cal.eye_state, "OPEN")
        self.assertAlmostEqual(snap_cal.threshold, 0.216, places=3)

        # Closed eyes drop below calibrated threshold
        snap_closed = monitor.update(closed_pts)
        self.assertEqual(snap_closed.eye_state, "CLOSED")

        # Re-opening returns to OPEN
        snap_reopen = monitor.update(open_pts)
        self.assertEqual(snap_reopen.eye_state, "OPEN")

    def test_6_face_loss_handling(self) -> None:
        pts = make_synthetic_landmarks()
        fake_detector = MagicMock(return_value=[])
        fake_predictor = MagicMock(return_value=_FakeShape(pts))
        tracker = FacialLandmarkTracker(
            LandmarkConfig(detection_scale=1.0),
            predictor=fake_predictor,
            detector=fake_detector,
        )

        gray = np.full((480, 640), 120, dtype=np.uint8)
        res = tracker.update(gray, fallback_face_boxes=[])
        self.assertFalse(res.face_detected)
        self.assertIsNone(res.landmarks)
        self.assertEqual(res.source, "none")

        monitor = EyeAspectRatioMonitor(EARConfig(calibration_frames=3))
        ear_snap = monitor.update(res.landmarks)
        self.assertEqual(ear_snap.eye_state, "UNAVAILABLE")
        self.assertIsNone(ear_snap.avg_ear)

        # Fallback to Haar box works when dlib HOG returns empty
        res_fb = tracker.update(gray, fallback_face_boxes=[(220, 140, 200, 200)])
        self.assertTrue(res_fb.face_detected)
        self.assertEqual(res_fb.source, "haar_fallback")
        self.assertIsNotNone(res_fb.landmarks)

    def test_7_landmark_smoothing_and_jump_reset(self) -> None:
        smoother = LandmarkSmoother(alpha=0.5, max_jump_ratio=0.35)
        p1 = make_synthetic_landmarks(320.0, 240.0)
        p2 = p1 + 4.0  # Small jitter (< jump threshold)

        out1 = smoother.smooth(p1, face_width=160.0)
        out2 = smoother.smooth(p2, face_width=160.0)
        self.assertTrue(np.allclose(out1, p1))
        # EMA with alpha=0.5 should move halfway (2.0 px) instead of snapping 4.0 px
        self.assertTrue(np.allclose(out2, p1 + 2.0, atol=1e-4))

        # Large head movement (> 0.35 * 160 = 56px) resets smoother to track cleanly
        p3 = p1 + 100.0
        out3 = smoother.smooth(p3, face_width=160.0)
        self.assertTrue(np.allclose(out3, p3, atol=1e-4))

    def test_8_wireframe_and_hud_rendering_with_synthetic_landmarks(self) -> None:
        cfg = FatigueConfig()
        tracker = FatigueTracker(cfg)
        monitor = EyeAspectRatioMonitor(EARConfig(calibration_frames=2))
        pts = make_synthetic_landmarks()

        for h, w in ((480, 640), (720, 1280)):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            lm_res = LandmarkResult(
                face_detected=True,
                face_box=(220, 140, 200, 200),
                landmarks=pts,
                source="dlib_hog",
            )
            ear_snap = monitor.update(pts)
            draw_facial_wireframe(frame, pts, eye_state=ear_snap.eye_state)
            wireframe_pixels = int(np.count_nonzero(frame))
            self.assertGreater(wireframe_pixels, 0)

            snap = tracker.update(True, True, timestamp=0.0)
            render_hud(
                frame,
                snap,
                0.0,
                cfg,
                ear_snapshot=ear_snap,
                landmark_result=lm_res,
                show_wireframe=True,
            )
            self.assertGreater(int(np.count_nonzero(frame)), wireframe_pixels)

        self.assertTrue(is_wireframe_toggle(ord("m")))
        self.assertTrue(is_wireframe_toggle(ord("M")))
        self.assertFalse(is_wireframe_toggle(ord("q")))

    def test_9_compatibility_with_camera_worker_and_main_loop(self) -> None:
        pts = make_synthetic_landmarks()
        fake_tracker = MagicMock()
        fake_tracker.update.return_value = LandmarkResult(
            face_detected=True,
            face_box=(220, 140, 200, 200),
            landmarks=pts,
            source="dlib_hog",
        )

        valid_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: 640.0 if prop == 3 else 480.0
        mock_cap.read.return_value = (True, valid_frame)

        keys = iter([ord("m"), ord("m"), ord("q")])

        with patch("demo.open_camera", return_value=(mock_cap, valid_frame, "MSMF")), \
             patch("demo.cv2.namedWindow"), \
             patch("demo.cv2.resizeWindow"), \
             patch("demo.cv2.moveWindow"), \
             patch("demo.cv2.setWindowProperty"), \
             patch("demo.cv2.imshow") as mock_imshow, \
             patch("demo.cv2.destroyAllWindows") as mock_destroy, \
             patch("demo.cv2.getWindowProperty", return_value=1.0), \
             patch("demo.cv2.waitKey", side_effect=lambda _: next(keys, ord("q"))):
            rc = main(FatigueConfig(idle_wait_ms=5), landmark_tracker=fake_tracker)

        self.assertEqual(rc, 0)
        self.assertGreaterEqual(mock_imshow.call_count, 1)
        self.assertGreaterEqual(fake_tracker.update.call_count, 1)
        mock_cap.release.assert_called_once()
        mock_destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
