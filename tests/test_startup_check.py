"""启动设备检查的离线测试：合成快照、假时钟，不连接硬件、不真实等待。"""
import contextlib
from dataclasses import replace
import io as text_io
import json
from types import SimpleNamespace
import unittest

import numpy as np

from config import Config
from contracts import Frame, GimbalPose, Sample, Telemetry
from startup_check import check_devices


class Replay:
    def __init__(self, transform=None):
        self.now, self.index = 10.0, 0
        self.calls, self.sleeps = [], []
        self.transform = transform
        self.io = SimpleNamespace(fault=None, stop_all=self.stop, latest_telemetry=self.telemetry)
        self.media = SimpleNamespace(fault=None, latest=self.latest)
        self.refresh()

    def clock(self):
        return self.now

    def refresh(self):
        image = np.zeros((12, 20, 3), dtype=np.uint8)
        image.setflags(write=False)
        frame = Frame(self.index+1, self.now, image)
        telemetry = Telemetry({0: Sample(1.2, self.now, True)},
            Sample((.4, .2, 0.), self.now, True), Sample((0., 0., 0.), self.now, True),
            Sample(GimbalPose(0., -15.), self.now, True))
        if self.transform:
            frame, telemetry = self.transform(self, frame, telemetry)
        self.frame, self.data = frame, telemetry

    def stop(self):
        self.calls.append("stop")

    def latest(self, maximum_age):
        self.calls.append("frame")
        return self.frame

    def telemetry(self):
        self.calls.append("telemetry")
        return self.data

    def sleep(self, seconds):
        if seconds <= 0:
            raise AssertionError("假等待必须推进时间")
        self.sleeps.append(seconds)
        self.now += seconds
        self.index += 1
        self.refresh()


class StartupCheckTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config(), startup_timeout_s=.26,
            tof_mounts={0: {"direction": "FRONT", "scale_to_m": .001, "min_m": .02, "max_m": 5.}})

    def run_check(self, replay, config=None):
        with contextlib.redirect_stdout(text_io.StringIO()):
            return check_devices(replay.io, replay.media, config or self.config,
                                 clock=replay.clock, sleep=replay.sleep)

    def test_passes_from_actual_supplied_snapshots_and_only_stops(self):
        replay = Replay()
        original_image = replay.frame.image.copy()
        result = self.run_check(replay)
        self.assertEqual(result["status"], "PASSED")
        self.assertEqual(result["camera"]["frame_id"], 3)
        self.assertEqual((result["camera"]["width"], result["camera"]["height"]), (20, 12))
        self.assertEqual(result["front_tof"][0]["channel"], 0)
        self.assertEqual(result["front_tof"][0]["distance_m"], 1.2)
        self.assertEqual(result["chassis_pose"], [.4, .2, 0.])
        self.assertEqual(result["different_camera_frames"], 3)
        self.assertEqual(result["different_stopped_velocity_samples"], 3)
        self.assertEqual(replay.calls, ["stop", "frame", "telemetry"] * 3)
        np.testing.assert_array_equal(replay.frame.image, original_image)
        json.dumps(result, allow_nan=False)

    def test_reusing_same_frame_never_counts_as_three_frames(self):
        replay = Replay(lambda r, f, t: (replace(f, frame_id=1, received_at=10.), t))
        with self.assertRaisesRegex(RuntimeError, "TIMEOUT.*WAIT_NEW_CAMERA_FRAMES=1/3"):
            self.run_check(replay)

    def test_reusing_velocity_callback_never_counts_as_three_stopped_samples(self):
        replay = Replay(lambda r, f, t: (f, replace(t, velocity=replace(t.velocity, received_at=10.))))
        with self.assertRaisesRegex(RuntimeError, "TIMEOUT.*WAIT_NEW_STOPPED_VELOCITY_SAMPLES=1/3"):
            self.run_check(replay)

    def test_frame_id_and_timestamp_both_have_to_advance(self):
        transforms = [lambda r, f, t: (replace(f, frame_id=1), t),
                      lambda r, f, t: (replace(f, received_at=10.), t)]
        for transform in transforms:
            with self.subTest(transform=transform), self.assertRaisesRegex(RuntimeError, "TIMEOUT.*ORDER_INVALID"):
                self.run_check(Replay(transform))

    def test_stale_nonfinite_and_malformed_snapshots_do_not_pass(self):
        cases = [
            (lambda r, f, t: (None, t), "CAMERA_FRAME"),
            (lambda r, f, t: (replace(f, received_at=r.now-1.), t), "CAMERA_FRAME"),
            (lambda r, f, t: (replace(f, image=np.zeros((12, 20), np.uint8)), t), "CAMERA_NOT_BGR_UINT8"),
            (lambda r, f, t: (replace(f, image=np.zeros((12, 20, 3), np.float32)), t), "CAMERA_NOT_BGR_UINT8"),
            (lambda r, f, t: (f, {}), "TELEMETRY_BAD_STRUCTURE"),
            (lambda r, f, t: (f, replace(t, pose=Sample((0., 0.), r.now, True))), "CHASSIS_POSE_BAD_VALUE"),
            (lambda r, f, t: (f, replace(t, pose=Sample((0., float("nan"), 0.), r.now, True))), "CHASSIS_POSE_BAD_VALUE"),
            (lambda r, f, t: (f, replace(t, velocity=Sample((0., 0., True), r.now, True))), "CHASSIS_VELOCITY_BAD_VALUE"),
            (lambda r, f, t: (f, replace(t, velocity=Sample((0., 0., 0.), r.now-1., True))), "CHASSIS_VELOCITY_STALE"),
            (lambda r, f, t: (f, replace(t, gimbal=Sample(GimbalPose(float("inf"), 0.), r.now, True))), "GIMBAL_BAD_VALUE"),
            (lambda r, f, t: (f, replace(t, gimbal=Sample((0., 0.), r.now, True))), "GIMBAL_BAD_VALUE"),
            (lambda r, f, t: (f, replace(t, gimbal=Sample(GimbalPose(0., 0.), r.now-1., True))), "GIMBAL_STALE"),
        ]
        for transform, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, "TIMEOUT.*" + reason):
                self.run_check(Replay(transform))

    def test_moving_feedback_must_be_followed_by_three_stopped_callbacks(self):
        def transform(replay, frame, telemetry):
            if replay.index < 2:
                telemetry = replace(telemetry, velocity=Sample((.1, 0., 0.), replay.now, True))
            return frame, telemetry

        replay = Replay(transform)
        result = self.run_check(replay)
        self.assertEqual(result["camera"]["frame_id"], 5)
        self.assertEqual(result["different_stopped_velocity_samples"], 3)

    def test_stopped_sample_requirement_can_be_stricter_than_three(self):
        result = self.run_check(Replay(), replace(self.config, stop_stable_samples=5))
        self.assertEqual(result["camera"]["frame_id"], 5)
        self.assertEqual(result["different_stopped_velocity_samples"], 5)

    def test_missing_stale_invalid_and_out_of_bounds_front_distance_do_not_pass(self):
        cases = [({}, "FRONT_TOF_0_INVALID"),
                 ({0: Sample(1., 10., False)}, "FRONT_TOF_0_INVALID"),
                 ({0: Sample(1., 9., True)}, "FRONT_TOF_0_STALE"),
                 ({0: Sample(float("nan"), 10., True)}, "FRONT_TOF_0_OUT_OF_RANGE"),
                 ({0: Sample(10., 10., True)}, "FRONT_TOF_0_OUT_OF_RANGE"),
                 (None, "FRONT_TOF_BAD_STRUCTURE")]
        for ranges, reason in cases:
            replay = Replay(lambda r, f, t: (f, replace(t, ranges=ranges)))
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, "TIMEOUT.*" + reason):
                self.run_check(replay)
        with self.assertRaisesRegex(RuntimeError, "TIMEOUT.*FRONT_TOF_NOT_REGISTERED"):
            self.run_check(Replay(), replace(self.config, tof_mounts={}))

    def test_extremely_close_front_distance_fails_immediately(self):
        replay = Replay(lambda r, f, t: (f, replace(t, ranges={0: Sample(.1, r.now, True)})))
        with self.assertRaisesRegex(RuntimeError, "FRONT_TOO_CLOSE.*channel=0"):
            self.run_check(replay)
        self.assertEqual(replay.sleeps, [])
        self.assertEqual(replay.calls[0], "stop")

    def test_io_or_media_fault_fails_immediately(self):
        for source in ("io", "media"):
            replay = Replay()
            getattr(replay, source).fault = "SYNTHETIC_FAILURE"
            with self.subTest(source=source), self.assertRaisesRegex(RuntimeError, "FAULT.*SYNTHETIC_FAILURE"):
                self.run_check(replay)
            self.assertEqual(replay.sleeps, [])
            self.assertEqual(replay.calls, ["stop"])


if __name__ == "__main__":
    unittest.main()
