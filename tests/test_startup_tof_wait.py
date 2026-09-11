"""全套启动等待的离线回归：假时钟/设备快照/GUI，绝不连接机器人。"""
import contextlib
from dataclasses import replace
import io as text_io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from config import Config
from contracts import Sample
from startup_check import check_devices
from startup_preview import StartupPreview
from test_startup_check import Replay
from tof_diagnostics import build_tof_diagnostics


class ToFReplay(Replay):
    def __init__(self, *, ready_at=8, transform=None, stale_raw=False, repeat_range=False):
        self.config = replace(Config(), startup_timeout_s=.26, tof_mounts={})
        self.ready_config = replace(self.config, tof_mounts={2: {
            "direction": "FRONT", "scale_to_m": .001, "min_m": .02, "max_m": 10.}})
        self.ready_at, self.stale_raw, self.repeat_range = ready_at, stale_raw, repeat_range
        self.registration_time = None
        super().__init__(transform)
        self.io.effective_config = self.config
        self.io.awaiting_tof_measurement = True
        self.io.poll_tof_registration = self.poll
        self.io.latest_tof_diagnostics = self.diagnostics

    def poll(self):
        self.calls.append("poll")
        if self.ready_at is not None and self.index >= self.ready_at:
            if self.registration_time is None:
                self.registration_time = self.now
            self.io.effective_config = self.ready_config
            self.io.awaiting_tof_measurement = False

    def telemetry(self):
        data = super().telemetry()
        if self.io.awaiting_tof_measurement:
            return replace(data, ranges={})
        stamp = self.registration_time if self.repeat_range else self.now
        return replace(data, ranges={2: Sample(1.2, stamp, True)})

    def diagnostics(self):
        self.calls.append("diagnostics")
        raw = [0, 0, 65534 if self.io.awaiting_tof_measurement else 1200, 0]
        stamp = 10. if self.stale_raw else self.now
        return build_tof_diagnostics(self.config, {"distance": (raw, stamp, self.index+1)}, self.now)

    def sleep(self, seconds):
        if self.index > 40:
            raise AssertionError("非ToF问题没有按时退出")
        super().sleep(seconds)


class StartupToFWaitTests(unittest.TestCase):
    def run_check(self, replay, **kwargs):
        with contextlib.redirect_stdout(text_io.StringIO()):
            return check_devices(replay.io, replay.media, replay.config,
                                 clock=replay.clock, sleep=replay.sleep, **kwargs)

    def test_fresh_65534_waits_past_timeout_then_three_real_measurements_pass(self):
        replay = ToFReplay()
        result = self.run_check(replay, wait_for_tof=True)
        self.assertGreater(result["elapsed_s"], replay.config.startup_timeout_s)
        self.assertEqual(result["status"], "PASSED")
        self.assertEqual(result["front_tof"][0]["channel"], 2)
        self.assertEqual(result["front_tof"][0]["distance_m"], 1.2)
        self.assertEqual(result["different_valid_front_tof_samples"], {2: 3})
        self.assertEqual(result["different_camera_frames"], 3)
        self.assertEqual(result["different_stopped_velocity_samples"], 3)
        self.assertEqual(replay.index, 10)
        self.assertEqual(replay.config.tof_mounts, {})
        self.assertTrue(set(replay.calls) <= {"stop", "poll", "diagnostics", "frame", "telemetry"})
        self.assertEqual(replay.calls.count("stop"), replay.calls.count("frame"))
        json.dumps(result, allow_nan=False)

    def test_default_strict_call_does_not_wait_or_poll_registration(self):
        replay = ToFReplay()
        with self.assertRaisesRegex(RuntimeError, "TIMEOUT.*FRONT_TOF_NOT_REGISTERED"):
            self.run_check(replay)
        self.assertNotIn("poll", replay.calls)

    def test_repeated_valid_range_timestamp_never_proves_three_measurements(self):
        replay = ToFReplay(repeat_range=True)
        with self.assertRaisesRegex(RuntimeError, "TIMEOUT.*WAIT_NEW_FRONT_TOF_SAMPLES.*2: 1"):
            self.run_check(replay, wait_for_tof=True)

    def test_invalid_measurement_resets_stability_before_recovery(self):
        replay = ToFReplay()
        get_telemetry = replay.io.latest_telemetry
        get_diagnostics = replay.io.latest_tof_diagnostics
        def telemetry():
            data = get_telemetry()
            return (replace(data, ranges={2: Sample(None, 0., False)})
                    if replay.index == 9 else data)
        def diagnostics():
            return (build_tof_diagnostics(replay.config,
                    {"distance": ([0, 0, 65534, 0], replay.now, replay.index+1)}, replay.now)
                    if replay.index == 9 else get_diagnostics())
        replay.io.latest_telemetry = telemetry
        replay.io.latest_tof_diagnostics = diagnostics
        result = self.run_check(replay, wait_for_tof=True)
        self.assertEqual(replay.index, 12)
        self.assertEqual(result["different_valid_front_tof_samples"], {2: 3})

    def test_real_near_obstacle_remains_immediate_failure_in_wait_mode(self):
        replay = ToFReplay(ready_at=0)
        get_telemetry = replay.io.latest_telemetry
        replay.io.latest_telemetry = lambda: replace(get_telemetry(),
            ranges={2: Sample(.1, replay.now, True)})
        with self.assertRaisesRegex(RuntimeError, "DEVICE_CHECK_FRONT_TOO_CLOSE"):
            self.run_check(replay, wait_for_tof=True)
        self.assertEqual(replay.sleeps, [])

    def test_stale_raw_feedback_cannot_extend_wait_forever(self):
        replay = ToFReplay(ready_at=None, stale_raw=True)
        with self.assertRaisesRegex(RuntimeError, "DEVICE_CHECK_TIMEOUT"):
            self.run_check(replay, wait_for_tof=True)
        self.assertLess(replay.now, 10.8)

    def test_malformed_and_ambiguous_raw_feedback_cannot_extend_wait(self):
        for values in ([True, 0, 0, 0], [1000, 0, 1200, 0], [1, 2], [float("nan"), 0, 0, 0]):
            replay = ToFReplay(ready_at=None)
            replay.io.latest_tof_diagnostics = lambda values=values: build_tof_diagnostics(
                replay.config, {"distance": (values, replay.now, replay.index+1)}, replay.now)
            with self.subTest(values=values), self.assertRaisesRegex(RuntimeError, "DEVICE_CHECK_TIMEOUT"):
                self.run_check(replay, wait_for_tof=True)
            self.assertLessEqual(replay.now-10., .261)

    def test_camera_velocity_and_order_errors_are_not_hidden_by_fresh_tof_callbacks(self):
        cases = [
            (lambda r, f, t: (None, t), "CAMERA_FRAME"),
            (lambda r, f, t: (replace(f, frame_id=1), t), "CAMERA_FRAME_ORDER"),
            (lambda r, f, t: (f, replace(t, velocity=Sample((.1, 0., 0.), r.now, True))), "CHASSIS_NOT_STOPPED"),
            (lambda r, f, t: (f, replace(t, pose=Sample((0., float("inf"), 0.), r.now, True))), "CHASSIS_POSE_BAD_VALUE"),
        ]
        for transform, reason in cases:
            replay = ToFReplay(ready_at=None, transform=transform)
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, "TIMEOUT.*" + reason):
                self.run_check(replay, wait_for_tof=True)
            self.assertLess(replay.now, 10.4)

    def test_poll_registration_error_still_stops_and_fails(self):
        replay = ToFReplay()
        replay.io.poll_tof_registration = lambda: (_ for _ in ()).throw(RuntimeError("AUTO_TOF_AMBIGUOUS_CHANNELS"))
        with self.assertRaisesRegex(RuntimeError, "READ_FAILED.*AUTO_TOF_AMBIGUOUS_CHANNELS"):
            self.run_check(replay, wait_for_tof=True)
        self.assertEqual(replay.calls, ["stop"])

    def test_preview_is_closed_on_pass_cancel_and_fault(self):
        for outcome in ("pass", "cancel", "fault"):
            replay = ToFReplay(ready_at=0)
            with patch("startup_preview.StartupPreview") as cls:
                if outcome == "cancel":
                    cls.return_value.show.side_effect = KeyboardInterrupt("test")
                elif outcome == "fault":
                    replay.media.fault = "STREAM_FAILED"
                if outcome == "pass":
                    result = self.run_check(replay, wait_for_tof=True, preview=True)
                    self.assertEqual(result["status"], "PASSED")
                    self.assertEqual(cls.return_value.show.call_count, 3)
                else:
                    with self.assertRaises(KeyboardInterrupt if outcome == "cancel" else RuntimeError):
                        self.run_check(replay, wait_for_tof=True, preview=True)
                cls.return_value.close.assert_called_once_with()
                self.assertEqual(replay.calls[0], "stop")

    def test_preview_copies_shared_image_and_q_or_escape_interrupts(self):
        for key in (ord("q"), 27):
            calls, displayed = [], []
            def draw(image, text, *args):
                image[0, 0] = 127
                calls.append(text)
            cv = SimpleNamespace(FONT_HERSHEY_SIMPLEX=0, putText=draw,
                imshow=lambda name, image: displayed.append(image), waitKey=lambda delay: key,
                destroyWindow=lambda name: calls.append("closed"))
            replay = ToFReplay()
            original = replay.frame.image.copy()
            viewer = StartupPreview(cv)
            with contextlib.redirect_stdout(text_io.StringIO()), self.assertRaises(KeyboardInterrupt):
                viewer.show(replay.frame, replay.diagnostics(), "WAIT_TOF_MEASUREMENT", replay.now)
            viewer.close()
            np.testing.assert_array_equal(replay.frame.image, original)
            self.assertFalse(replay.frame.image.flags.writeable)
            self.assertFalse(np.shares_memory(displayed[0], replay.frame.image))
            self.assertTrue(any("AUTO START" in text for text in calls))
            self.assertTrue(any("65534" in text for text in calls))
            self.assertEqual(calls[-1], "closed")


if __name__ == "__main__":
    unittest.main()
