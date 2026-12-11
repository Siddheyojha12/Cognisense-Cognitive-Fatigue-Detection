import unittest

import numpy as np

from cognisense.blink import (
    BlinkConfig,
    TemporalBlinkAnalyzer,
)
from cognisense.ear import EARConfig
from cognisense.landmarks import LandmarkResult
from demo import FatigueConfig, FatigueTracker, render_hud
from tests.test_landmarks_and_ear import make_synthetic_landmarks


def make_calibrated_analyzer(
    *,
    cal_frames: int = 5,
    obs_window_sec: float = 60.0,
    min_closed_frames: int = 1,
    step_sec: float = 0.05,
) -> tuple[TemporalBlinkAnalyzer, float]:
    """Create a TemporalBlinkAnalyzer calibrated on synthetic open eyes (EAR ~0.30)."""
    ear_cfg = EARConfig(
        calibration_frames=cal_frames,
        max_calibration_attempts=50,
        threshold_ratio=0.72,
        min_threshold=0.14,
        max_threshold=0.28,
    )
    blink_cfg = BlinkConfig(
        observation_window_sec=obs_window_sec,
        min_valid_window_sec=0.5,
        min_rate_window_sec=1.0,
        max_frame_dt_sec=0.5,
        min_closed_frames=min_closed_frames,
        min_blink_duration_ms=60.0,
        max_blink_duration_ms=500.0,
        sustained_closure_ms=500.0,
    )
    analyzer = TemporalBlinkAnalyzer(blink_config=blink_cfg, ear_config=ear_cfg)
    open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)

    t = 0.0
    for i in range(cal_frames):
        t = i * step_sec
        snap = analyzer.update(open_pts, timestamp=t)
    assert snap.calibrated is True
    return analyzer, t


class TestTemporalBlinkAnalyzer(unittest.TestCase):
    def test_01_normal_blink(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.10)

        # Open baseline
        t += 0.05
        analyzer.update(open_pts, timestamp=t)
        # Closed for 150 ms (t+0.05 .. t+0.20)
        s_closed = analyzer.update(closed_pts, timestamp=t + 0.05)
        self.assertEqual(s_closed.eye_state, "CLOSED")
        analyzer.update(closed_pts, timestamp=t + 0.12)
        s_reopen = analyzer.update(open_pts, timestamp=t + 0.20)

        self.assertEqual(s_reopen.eye_state, "OPEN")
        self.assertEqual(s_reopen.blink_count, 1)
        self.assertIsNotNone(s_reopen.last_blink_duration_ms)
        self.assertAlmostEqual(s_reopen.last_blink_duration_ms, 150.0, places=3)
        self.assertAlmostEqual(s_reopen.avg_blink_duration_ms, 150.0, places=3)

    def test_02_multiple_consecutive_blinks(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.10)

        durations_sec = (0.12, 0.18, 0.15)
        for dur in durations_sec:
            analyzer.update(open_pts, timestamp=t)
            t += 0.50
            analyzer.update(closed_pts, timestamp=t)
            t += dur
            snap = analyzer.update(open_pts, timestamp=t)
            t += 0.50

        self.assertEqual(snap.blink_count, 3)
        self.assertAlmostEqual(snap.last_blink_duration_ms, 150.0, places=2)
        self.assertAlmostEqual(snap.avg_blink_duration_ms, 150.0, places=2)
        expected_bpm = (3.0 / snap.valid_observation_sec) * 60.0
        self.assertAlmostEqual(snap.blinks_per_min, expected_bpm, places=2)

    def test_03_sustained_eye_closure_not_counted_as_blink(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.09)

        analyzer.update(open_pts, timestamp=t)
        # Close eyes for 900 ms in steps (< max_frame_dt_sec)
        for step in (0.1, 0.3, 0.5, 0.7, 0.9):
            snap = analyzer.update(closed_pts, timestamp=t + step)

        self.assertEqual(snap.eye_state, "SUSTAINED_CLOSURE")
        self.assertAlmostEqual(snap.sustained_closure_ms, 800.0, places=3)

        # Reopen after sustained closure -> must NOT increment ordinary blink_count
        snap_open = analyzer.update(open_pts, timestamp=t + 1.0)
        self.assertEqual(snap_open.eye_state, "OPEN")
        self.assertEqual(snap_open.blink_count, 0)
        self.assertIsNone(snap_open.last_blink_duration_ms)
        self.assertIsNotNone(snap_open.eye_closure_ratio)
        self.assertGreater(snap_open.eye_closure_ratio, 0.5)

    def test_04_ear_threshold_fluctuations_hysteresis_and_spike_rejection(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        # Close threshold is ~0.216, reopen threshold is ~0.255
        band_pts = make_synthetic_landmarks(eye_open_ratio=0.23)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.12)

        # 1) Fluctuations inside hysteresis band while OPEN must not trigger closure
        analyzer.update(open_pts, timestamp=t)
        for i in range(1, 5):
            snap = analyzer.update(band_pts, timestamp=t + i * 0.05)
            self.assertEqual(snap.eye_state, "OPEN")
        self.assertEqual(snap.blink_count, 0)

        # 2) Micro-spike (< min_blink_duration_ms = 60 ms) must not count as blink
        t2 = t + 0.30
        analyzer.update(closed_pts, timestamp=t2)
        snap_spike = analyzer.update(open_pts, timestamp=t2 + 0.03)  # 30 ms
        self.assertEqual(snap_spike.blink_count, 0)

        # 3) Fluctuation inside hysteresis band while CLOSED must NOT double-count blink
        t3 = t2 + 0.20
        analyzer.update(closed_pts, timestamp=t3)
        s_mid = analyzer.update(band_pts, timestamp=t3 + 0.07)
        self.assertEqual(s_mid.eye_state, "CLOSED")
        s_low = analyzer.update(closed_pts, timestamp=t3 + 0.12)
        self.assertEqual(s_low.eye_state, "CLOSED")
        s_done = analyzer.update(open_pts, timestamp=t3 + 0.18)
        self.assertEqual(s_done.eye_state, "OPEN")
        self.assertEqual(s_done.blink_count, 1)

    def test_05_missing_face_data_excluded_from_closure(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)

        # 1.0s of valid open eyes
        for i in range(10):
            t += 0.1
            snap_valid = analyzer.update(open_pts, timestamp=t)
        valid_before = snap_valid.valid_observation_sec
        self.assertAlmostEqual(snap_valid.eye_closure_ratio, 0.0, places=4)

        # 5.0s of missing face (landmarks=None)
        for i in range(25):
            t += 0.2
            snap_missing = analyzer.update(None, timestamp=t)
            self.assertEqual(snap_missing.eye_state, "UNAVAILABLE")

        self.assertEqual(snap_missing.closed_observation_sec, 0.0)
        self.assertAlmostEqual(snap_missing.valid_observation_sec, valid_before, places=4)
        self.assertAlmostEqual(snap_missing.eye_closure_ratio, 0.0, places=4)

    def test_06_missing_eye_landmarks_handled_safely(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        bad_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        bad_pts[42:48] = 0.0  # Collapse left eye width to 0

        snap = analyzer.update(bad_pts, timestamp=t + 0.1)
        self.assertEqual(snap.eye_state, "UNAVAILABLE")
        self.assertIsNone(snap.avg_ear)
        self.assertEqual(snap.blink_count, 0)
        self.assertEqual(snap.closed_observation_sec, 0.0)

        nan_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        nan_pts[37, 1] = np.nan
        snap_nan = analyzer.update(nan_pts, timestamp=t + 0.2)
        self.assertEqual(snap_nan.eye_state, "UNAVAILABLE")
        self.assertEqual(snap_nan.blink_count, 0)

    def test_07_irregular_frame_intervals_time_weighted(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.10)

        # Irregular open steps: 0.10 + 0.30 + 0.20 = 0.60s open
        for dt in (0.10, 0.30, 0.20):
            t += dt
            analyzer.update(open_pts, timestamp=t)
        # Irregular closed steps: 0.15 + 0.25 = 0.40s closed
        for dt in (0.15, 0.25):
            t += dt
            snap = analyzer.update(closed_pts, timestamp=t)

        # Total valid = 1.00s, closed = 0.40s -> exact 0.40 ratio
        self.assertAlmostEqual(snap.valid_observation_sec, 1.00, places=4)
        self.assertAlmostEqual(snap.closed_observation_sec, 0.40, places=4)
        self.assertAlmostEqual(snap.eye_closure_ratio, 0.40, places=4)

    def test_08_temporary_tracking_loss_resets_pending_blink_and_excludes_gap(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.10)

        # 1.0s open
        for _ in range(10):
            t += 0.1
            analyzer.update(open_pts, timestamp=t)

        # Eye closes right before tracking is lost
        t += 0.1
        analyzer.update(closed_pts, timestamp=t)

        # Tracking lost for 2.0s
        t += 2.0
        snap_lost = analyzer.update(None, timestamp=t)
        self.assertEqual(snap_lost.eye_state, "UNAVAILABLE")

        # Face returns open: gap must NOT count as a blink or add 2.0s to valid/closed time
        t += 0.1
        snap_resume = analyzer.update(open_pts, timestamp=t)
        self.assertEqual(snap_resume.eye_state, "OPEN")
        self.assertEqual(snap_resume.blink_count, 0)
        self.assertAlmostEqual(snap_resume.valid_observation_sec, 1.1, places=4)
        self.assertAlmostEqual(snap_resume.closed_observation_sec, 0.1, places=4)

    def test_09_observation_window_expiry(self) -> None:
        analyzer, t = make_calibrated_analyzer(obs_window_sec=5.0)
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.10)

        # Early blink + closed segments around t
        analyzer.update(open_pts, timestamp=t)
        t += 0.1
        analyzer.update(closed_pts, timestamp=t)
        t += 0.15
        snap1 = analyzer.update(open_pts, timestamp=t)
        self.assertEqual(snap1.blink_count, 1)
        self.assertGreater(snap1.closed_observation_sec, 0.0)

        # Advance 6.0s (> 5.0s window) with pure open-eye frames
        for _ in range(30):
            t += 0.2
            snap_later = analyzer.update(open_pts, timestamp=t)

        # Total blink_count persists, while rolling window blinks_per_min & closure expire to 0
        self.assertEqual(snap_later.blink_count, 1)
        self.assertAlmostEqual(snap_later.blinks_per_min, 0.0, places=4)
        self.assertAlmostEqual(snap_later.closed_observation_sec, 0.0, places=4)
        self.assertAlmostEqual(snap_later.eye_closure_ratio, 0.0, places=4)

    def test_10_calibration_failure(self) -> None:
        ear_cfg = EARConfig(
            calibration_frames=5,
            max_calibration_attempts=8,
            min_plausible_open_ear=0.12,
        )
        analyzer = TemporalBlinkAnalyzer(ear_config=ear_cfg)
        squinted_pts = make_synthetic_landmarks(eye_open_ratio=0.05)

        t = 0.0
        for _ in range(8):
            snap = analyzer.update(squinted_pts, timestamp=t)
            t += 0.1

        self.assertFalse(snap.calibrated)
        self.assertTrue(snap.calibration_failed)
        self.assertEqual(snap.eye_state, "CALIB_FAILED")
        self.assertEqual(snap.blink_count, 0)
        self.assertIsNone(snap.eye_closure_ratio)

    def test_11_hud_renders_with_temporal_blink_snapshot(self) -> None:
        analyzer, t = make_calibrated_analyzer()
        open_pts = make_synthetic_landmarks(eye_open_ratio=0.30)
        closed_pts = make_synthetic_landmarks(eye_open_ratio=0.10)
        analyzer.update(open_pts, timestamp=t)
        analyzer.update(closed_pts, timestamp=t + 0.1)
        blink_snap = analyzer.update(open_pts, timestamp=t + 0.25)

        cfg = FatigueConfig()
        tracker = FatigueTracker(cfg)
        fatigue_snap = tracker.update(True, True, timestamp=t + 0.25)
        lm_res = LandmarkResult(True, (220, 140, 200, 200), open_pts, "dlib_hog")

        for h, w in ((480, 640), (720, 1280)):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            render_hud(
                frame,
                fatigue_snap,
                1.0,
                cfg,
                landmark_result=lm_res,
                show_wireframe=True,
                blink_snapshot=blink_snap,
            )
            self.assertTrue(np.any(frame > 0))


if __name__ == "__main__":
    unittest.main()
