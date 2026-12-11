import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from demo import (
    CameraCaptureWorker,
    FatigueConfig,
    FatigueTracker,
    is_valid_frame,
    load_cascades,
    main,
    open_camera,
    render_hud,
    resolve_cascade_path,
    should_exit,
)


def feed_frames(
    tracker: FatigueTracker,
    count: int,
    *,
    start_t: float,
    step_sec: float,
    face_detected: bool,
    eyes_detected: bool,
):
    """Helper to feed synthetic observations at deterministic timestamps."""
    snapshot = None
    for i in range(count):
        t = start_t + i * step_sec
        snapshot = tracker.update(
            face_detected=face_detected,
            eyes_detected=eyes_detected,
            timestamp=t,
        )
    return snapshot


class TestFatigueTracker(unittest.TestCase):
    def test_1_no_face_detected_excluded_from_perclos(self) -> None:
        tracker = FatigueTracker()
        snap = feed_frames(
            tracker,
            50,
            start_t=0.0,
            step_sec=0.5,
            face_detected=False,
            eyes_detected=False,
        )
        self.assertIsNotNone(snap)
        self.assertFalse(snap.face_detected)
        self.assertEqual(snap.eye_state, "UNAVAILABLE")
        self.assertEqual(snap.valid_observations, 0)
        self.assertFalse(snap.is_ready)
        self.assertIsNone(snap.perclos)
        self.assertIsNone(snap.cfi)
        self.assertEqual(snap.blink_count, 0)
        self.assertEqual(snap.status, "NO FACE DETECTED")

    def test_2_face_detected_eyes_detected(self) -> None:
        cfg = FatigueConfig(
            min_valid_observations=20,
            min_tracked_seconds=5.0,
            blink_warmup_sec=15.0,
        )
        tracker = FatigueTracker(cfg)
        snap = feed_frames(
            tracker,
            30,
            start_t=0.0,
            step_sec=0.25,  # 7.25s tracked
            face_detected=True,
            eyes_detected=True,
        )
        self.assertTrue(snap.face_detected)
        self.assertTrue(snap.eyes_detected)
        self.assertEqual(snap.eye_state, "DETECTED")
        self.assertEqual(snap.valid_observations, 30)
        self.assertTrue(snap.is_ready)
        self.assertAlmostEqual(snap.perclos, 0.0)
        self.assertEqual(snap.cfi, 0)
        self.assertEqual(snap.status, "GOOD SLEEP")

    def test_3_face_detected_eyes_not_detected(self) -> None:
        cfg = FatigueConfig(
            min_valid_observations=20,
            min_tracked_seconds=5.0,
            blink_warmup_sec=15.0,
        )
        tracker = FatigueTracker(cfg)
        snap = feed_frames(
            tracker,
            30,
            start_t=0.0,
            step_sec=0.25,
            face_detected=True,
            eyes_detected=False,
        )
        self.assertTrue(snap.face_detected)
        self.assertFalse(snap.eyes_detected)
        self.assertEqual(snap.eye_state, "NOT_DETECTED")
        self.assertTrue(snap.is_ready)
        self.assertAlmostEqual(snap.perclos, 1.0)
        self.assertIsNotNone(snap.cfi)
        self.assertGreaterEqual(snap.cfi, 60)

    def test_4_insufficient_observations_does_not_score(self) -> None:
        cfg = FatigueConfig(
            min_valid_observations=30,
            min_tracked_seconds=10.0,
        )
        tracker = FatigueTracker(cfg)

        # Too few frames (even if all eyes closed)
        snap_few_frames = feed_frames(
            tracker,
            10,
            start_t=0.0,
            step_sec=0.5,
            face_detected=True,
            eyes_detected=False,
        )
        self.assertFalse(snap_few_frames.is_ready)
        self.assertIsNone(snap_few_frames.perclos)
        self.assertIsNone(snap_few_frames.cfi)
        self.assertEqual(snap_few_frames.status, "COLLECTING DATA")

        # Enough frames (35) but insufficient tracked seconds (3.4s < 10.0s)
        tracker2 = FatigueTracker(cfg)
        snap_short_time = feed_frames(
            tracker2,
            35,
            start_t=0.0,
            step_sec=0.1,
            face_detected=True,
            eyes_detected=False,
        )
        self.assertFalse(snap_short_time.is_ready)
        self.assertIsNone(snap_short_time.perclos)
        self.assertIsNone(snap_short_time.cfi)
        self.assertEqual(snap_short_time.status, "COLLECTING DATA")

    def test_5_startup_with_zero_blinks_not_treated_as_fatigue(self) -> None:
        cfg = FatigueConfig(
            min_valid_observations=20,
            min_tracked_seconds=10.0,
            blink_warmup_sec=30.0,
        )
        tracker = FatigueTracker(cfg)

        # At 2s (where old prototype flagged MILD FATIGUE): still collecting data
        snap_early = feed_frames(
            tracker,
            21,
            start_t=0.0,
            step_sec=0.1,  # 2.0s
            face_detected=True,
            eyes_detected=True,
        )
        self.assertFalse(snap_early.is_ready)
        self.assertIsNone(snap_early.cfi)
        self.assertEqual(snap_early.status, "COLLECTING DATA")

        # At 12s with 0 blinks and open eyes: ready, still NOT flagged as fatigued
        snap_post_init = feed_frames(
            tracker,
            100,
            start_t=2.1,
            step_sec=0.1,  # reaches 12.0s
            face_detected=True,
            eyes_detected=True,
        )
        self.assertTrue(snap_post_init.is_ready)
        self.assertEqual(snap_post_init.blink_count, 0)
        self.assertAlmostEqual(snap_post_init.perclos, 0.0)
        self.assertEqual(snap_post_init.cfi, 0)
        self.assertEqual(snap_post_init.status, "GOOD SLEEP")

    def test_6_temporary_face_loss_does_not_inflate_perclos_or_blinks(self) -> None:
        cfg = FatigueConfig(
            min_valid_observations=20,
            min_tracked_seconds=5.0,
            blink_warmup_sec=15.0,
        )
        tracker = FatigueTracker(cfg)

        # Establish normal open-eye baseline (0.0 .. 6.0s)
        snap = feed_frames(
            tracker,
            61,
            start_t=0.0,
            step_sec=0.1,
            face_detected=True,
            eyes_detected=True,
        )
        self.assertTrue(snap.is_ready)
        self.assertAlmostEqual(snap.perclos, 0.0)
        self.assertEqual(snap.blink_count, 0)

        # Simulate brief face-detector drop after one closed-eye frame
        tracker.update(face_detected=True, eyes_detected=False, timestamp=6.1)
        snap_lost = feed_frames(
            tracker,
            20,
            start_t=6.2,
            step_sec=0.1,  # 2 seconds without face
            face_detected=False,
            eyes_detected=False,
        )
        self.assertFalse(snap_lost.face_detected)
        self.assertEqual(snap_lost.eye_state, "UNAVAILABLE")
        self.assertEqual(snap_lost.status, "NO FACE DETECTED")
        # Only the 1 real closed frame (out of 62 valid frames) counts, NOT the 20 missing-face frames
        self.assertEqual(snap_lost.valid_observations, 62)
        self.assertAlmostEqual(snap_lost.perclos, 1.0 / 62.0)

        # Face returns with open eyes: gap must NOT count as a blink
        snap_return = tracker.update(
            face_detected=True, eyes_detected=True, timestamp=8.2
        )
        self.assertTrue(snap_return.face_detected)
        self.assertEqual(snap_return.blink_count, 0)
        self.assertEqual(snap_return.valid_observations, 63)

    def test_7_normal_observations_over_configured_window(self) -> None:
        cfg = FatigueConfig(
            observation_window_sec=60.0,
            min_valid_observations=30,
            min_tracked_seconds=10.0,
            blink_warmup_sec=30.0,
        )
        tracker = FatigueTracker(cfg)

        # Simulate 70 seconds at 10 Hz (dt=0.1s) with 15 blinks/min (every 4.0s, 200ms closed)
        snap = None
        for step in range(701):
            t = round(step * 0.1, 2)
            # Closed for 2 frames (t % 4.0 in {2.0, 2.1}) -> ~200ms blink duration
            phase = round(t % 4.0, 2)
            eyes_open = phase not in (2.0, 2.1)
            snap = tracker.update(
                face_detected=True,
                eyes_detected=eyes_open,
                timestamp=t,
            )

        self.assertIsNotNone(snap)
        self.assertTrue(snap.is_ready)
        # Window is 60s at 10Hz -> ~601 observations kept, older 10s pruned
        self.assertLessEqual(snap.valid_observations, 601)
        self.assertGreaterEqual(snap.valid_observations, 595)
        self.assertAlmostEqual(snap.tracked_seconds, 60.0, delta=0.5)
        # 17 total blinks in 70s, ~15 blinks inside the active 60s window
        self.assertEqual(snap.blink_count, 17)
        self.assertAlmostEqual(snap.blink_rate, 15.0, delta=1.5)
        self.assertLess(snap.perclos, 0.10)
        self.assertLess(snap.cfi, cfg.mild_fatigue_threshold)
        self.assertEqual(snap.status, "GOOD SLEEP")


class TestPathsErrorsAndHUD(unittest.TestCase):
    def test_resolve_cascade_path_independent_of_cwd(self) -> None:
        cfg = FatigueConfig()
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                face_path = resolve_cascade_path(cfg.face_cascade_filename)
                eye_path = resolve_cascade_path(cfg.eye_cascade_filename)
                self.assertTrue(face_path.is_file())
                self.assertTrue(eye_path.is_file())
                face_c, eye_c = load_cascades(cfg)
                self.assertFalse(face_c.empty())
                self.assertFalse(eye_c.empty())
            finally:
                os.chdir(original_cwd)

    def test_missing_cascade_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_cascade_path("nonexistent_cascade_xyz.xml")

    def test_empty_or_invalid_cascade_raises_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_xml = Path(tmp) / "bad.xml"
            bad_xml.write_text("not xml", encoding="utf-8")
            cfg_bad = FatigueConfig(face_cascade_filename="bad.xml")
            with self.assertRaises(RuntimeError):
                load_cascades(cfg_bad, base_dir=Path(tmp))

            empty_xml = Path(tmp) / "empty.xml"
            empty_xml.write_text(
                "<?xml version='1.0'?><opencv_storage></opencv_storage>",
                encoding="utf-8",
            )
            cfg_empty = FatigueConfig(face_cascade_filename="empty.xml")
            with self.assertRaises(RuntimeError):
                load_cascades(cfg_empty, base_dir=Path(tmp))

    def test_is_valid_frame_rejects_none_empty_and_black(self) -> None:
        self.assertFalse(is_valid_frame(None))
        self.assertFalse(is_valid_frame(np.zeros((0, 0, 3), dtype=np.uint8)))
        self.assertFalse(is_valid_frame(np.zeros((480, 640, 3), dtype=np.uint8)))
        self.assertFalse(is_valid_frame(np.full((480, 640, 3), 0.1, dtype=np.float32)))
        self.assertTrue(is_valid_frame(np.full((480, 640, 3), 30, dtype=np.uint8)))

    def test_camera_open_failure_releases_and_exits_nonzero(self) -> None:
        msmf_cap = MagicMock()
        msmf_cap.isOpened.return_value = False
        dshow_cap = MagicMock()
        dshow_cap.isOpened.return_value = False

        with patch("demo.sys.platform", "win32"), patch(
            "demo.cv2.VideoCapture", side_effect=[msmf_cap, dshow_cap]
        ):
            exit_code = main(FatigueConfig())

        self.assertEqual(exit_code, 1)
        msmf_cap.release.assert_called_once()
        dshow_cap.release.assert_called_once()

    def test_msmf_primary_succeeds_and_skips_redundant_cap_set(self) -> None:
        msmf_cap = MagicMock()
        msmf_cap.isOpened.return_value = True
        msmf_cap.get.side_effect = lambda prop: 640.0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480.0
        msmf_cap.getBackendName.return_value = "MSMF"
        valid_frame = np.full((480, 640, 3), 50, dtype=np.uint8)
        msmf_cap.read.return_value = (True, valid_frame)

        with patch("demo.sys.platform", "win32"), patch(
            "demo.cv2.VideoCapture", return_value=msmf_cap
        ) as mock_vc:
            cap, frame, backend = open_camera(FatigueConfig())

        self.assertIs(cap, msmf_cap)
        self.assertIs(frame, valid_frame)
        self.assertEqual(backend, "MSMF")
        mock_vc.assert_called_once_with(0, cv2.CAP_MSMF)
        msmf_cap.set.assert_not_called()
        msmf_cap.release.assert_not_called()

    def test_msmf_black_frames_rejected_and_falls_back_to_dshow(self) -> None:
        msmf_cap = MagicMock()
        msmf_cap.isOpened.return_value = True
        msmf_cap.get.side_effect = lambda prop: 640.0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480.0
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        msmf_cap.read.return_value = (True, black_frame)

        dshow_cap = MagicMock()
        dshow_cap.isOpened.return_value = True
        dshow_cap.get.side_effect = lambda prop: 640.0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480.0
        dshow_cap.getBackendName.return_value = "DSHOW"
        valid_frame = np.full((480, 640, 3), 42, dtype=np.uint8)
        dshow_cap.read.return_value = (True, valid_frame)

        cfg = FatigueConfig(init_probe_frames=2)
        with patch("demo.sys.platform", "win32"), patch(
            "demo.cv2.VideoCapture", side_effect=[msmf_cap, dshow_cap]
        ) as mock_vc:
            cap, frame, backend = open_camera(cfg)

        self.assertIs(cap, dshow_cap)
        self.assertIs(frame, valid_frame)
        self.assertEqual(backend, "DSHOW")
        msmf_cap.release.assert_called_once()
        self.assertEqual(mock_vc.call_args_list[0].args, (0, cv2.CAP_MSMF))
        self.assertEqual(mock_vc.call_args_list[1].args, (0, cv2.CAP_DSHOW))

    def test_both_backends_black_frames_rejected_and_released(self) -> None:
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        msmf_cap = MagicMock()
        msmf_cap.isOpened.return_value = True
        msmf_cap.get.return_value = 640.0
        msmf_cap.read.return_value = (True, black_frame)

        dshow_cap = MagicMock()
        dshow_cap.isOpened.return_value = True
        dshow_cap.get.return_value = 640.0
        dshow_cap.read.return_value = (True, black_frame)

        cfg = FatigueConfig(init_probe_frames=2)
        with patch("demo.sys.platform", "win32"), patch(
            "demo.cv2.VideoCapture", side_effect=[msmf_cap, dshow_cap]
        ):
            cap, frame, backend = open_camera(cfg)

        self.assertIsNone(cap)
        self.assertIsNone(frame)
        self.assertEqual(backend, "")
        msmf_cap.release.assert_called_once()
        dshow_cap.release.assert_called_once()

    def test_worker_skips_stale_frames_and_reports_repeated_failures(self) -> None:
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, black_frame)

        initial = np.full((480, 640, 3), 25, dtype=np.uint8)
        cfg = FatigueConfig(max_consecutive_read_failures=3)
        worker = CameraCaptureWorker(mock_cap, cfg, initial_frame=initial)

        # Initial frame is available once at seq=1, then stale reads return None
        seq, frame, err = worker.get_latest_frame(0)
        self.assertEqual(seq, 1)
        self.assertIs(frame, initial)
        self.assertIsNone(err)

        seq2, stale_frame, err2 = worker.get_latest_frame(seq)
        self.assertEqual(seq2, 1)
        self.assertIsNone(stale_frame)
        self.assertIsNone(err2)

        worker.start()
        deadline = time.monotonic() + 2.0
        fatal_err = None
        while time.monotonic() < deadline:
            _, _, fatal_err = worker.get_latest_frame(seq)
            if fatal_err is not None:
                break
            time.sleep(0.01)

        worker.stop()
        self.assertIsNotNone(fatal_err)
        self.assertIn("consecutive", fatal_err)
        mock_cap.release.assert_called_once()

    def test_should_exit_on_keys_and_window_close(self) -> None:
        with patch("demo.cv2.getWindowProperty", return_value=1.0):
            self.assertFalse(should_exit("Cognisense - Live Demo", -1))
            self.assertTrue(should_exit("Cognisense - Live Demo", ord("q")))
            self.assertTrue(should_exit("Cognisense - Live Demo", ord("Q")))
            self.assertTrue(should_exit("Cognisense - Live Demo", 27))

        with patch("demo.cv2.getWindowProperty", return_value=0.0):
            self.assertTrue(should_exit("Cognisense - Live Demo", -1))

        with patch("demo.cv2.getWindowProperty", side_effect=cv2.error("closed")):
            self.assertTrue(should_exit("Cognisense - Live Demo", -1))

    def test_main_pumps_waitkey_while_capture_blocks_and_cleans_up_on_exception(self) -> None:
        valid_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: 640.0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480.0
        mock_cap.getBackendName.return_value = "MSMF"

        def slow_read():
            time.sleep(0.08)
            return (True, valid_frame)

        mock_cap.read.side_effect = slow_read

        wait_keys = [-1, -1, ord("q")]
        wait_iter = iter(wait_keys)

        with patch("demo.open_camera", return_value=(mock_cap, valid_frame, "MSMF")), \
             patch("demo.cv2.namedWindow"), \
             patch("demo.cv2.resizeWindow"), \
             patch("demo.cv2.moveWindow"), \
             patch("demo.cv2.setWindowProperty"), \
             patch("demo.cv2.imshow") as mock_imshow, \
             patch("demo.cv2.destroyAllWindows") as mock_destroy, \
             patch("demo.cv2.getWindowProperty", return_value=1.0), \
             patch("demo.cv2.waitKey", side_effect=lambda _: next(wait_iter, ord("q"))) as mock_wait:
            exit_code = main(FatigueConfig(idle_wait_ms=5))

        self.assertEqual(exit_code, 0)
        self.assertGreaterEqual(mock_imshow.call_count, 1)
        self.assertGreaterEqual(mock_wait.call_count, 3)
        mock_cap.release.assert_called_once()
        mock_destroy.assert_called_once()

        # Verify cleanup still executes on unhandled exception inside loop
        mock_cap2 = MagicMock()
        mock_cap2.get.side_effect = lambda prop: 640.0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480.0
        mock_cap2.read.return_value = (True, valid_frame)

        with patch("demo.open_camera", return_value=(mock_cap2, valid_frame, "MSMF")), \
             patch("demo.cv2.namedWindow"), \
             patch("demo.cv2.resizeWindow"), \
             patch("demo.cv2.moveWindow"), \
             patch("demo.cv2.waitKey", return_value=-1), \
             patch("demo.cv2.imshow", side_effect=RuntimeError("boom")), \
             patch("demo.cv2.destroyAllWindows") as mock_destroy2:
            with self.assertRaises(RuntimeError):
                main(FatigueConfig())

        mock_cap2.release.assert_called_once()
        mock_destroy2.assert_called_once()

    def test_render_hud_smoke_on_480p_and_720p_frames(self) -> None:
        cfg = FatigueConfig()
        tracker = FatigueTracker(cfg)

        for height, width in ((480, 640), (720, 1280)):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            snap_init = tracker.update(True, True, timestamp=0.0)
            render_hud(frame, snap_init, 0.0, cfg)

            snap_no_face = tracker.update(False, False, timestamp=0.5)
            render_hud(frame, snap_no_face, 0.5, cfg)

            self.assertEqual(frame.shape, (height, width, 3))
            self.assertTrue(np.any(frame > 0))


if __name__ == "__main__":
    unittest.main()
