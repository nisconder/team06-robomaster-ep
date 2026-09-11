"""静止预览的硬件出口验收：全部使用 FakeEP，不导入 SDK、不连接实车。"""
import dataclasses
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from contracts import Motion, ZERO
from robot_io import FakeRobotIO, RobotIO, RobotIOError
from test_io_media import Clock, FakeEP


class PreviewIOTests(unittest.TestCase):
    def config(self, **changes):
        defaults = dict(hardware_profile="custom", axes_verified=False, line_source="local", marker_source="local")
        defaults.update(changes)
        return dataclasses.replace(Config(), **defaults)

    def make_io(self, config=None):
        clock = Clock()
        ep = FakeEP(clock)
        io = RobotIO(robot_factory=lambda: ep, clock=clock)
        self.addCleanup(io.close)
        cfg = config or self.config()
        io.connect_preview(cfg)
        return io, ep, cfg

    def assert_only_zero_sdk_commands(self, ep):
        commands = [kwargs for _, name, kwargs in ep.calls if name == "drive_speed"]
        self.assertTrue(commands)
        for command in commands:
            for axis, value in command.items():
                if axis != "timeout":
                    self.assertEqual(value, 0, command)

    def test_unverified_preview_connects_without_changing_config_or_feedback(self):
        io, ep, cfg = self.make_io()
        self.assertFalse(cfg.axes_verified)
        self.assertTrue(io.capabilities.has_gimbal)
        # 真正走 SDK 回调适配；不能为预览伪造速度为 0 或云台已回中。
        self.assertEqual(io.latest_telemetry().velocity.value[:2], (0.1, 0.2))
        self.assertEqual(io.latest_telemetry().gimbal.value.pan_right_deg, 20)
        io.apply(ZERO, 0.3)
        self.assert_only_zero_sdk_commands(ep)

    def test_every_axis_rejects_even_smallest_nonzero_before_clipping(self):
        for axis in range(5):
            with self.subTest(axis=axis):
                io, ep, _ = self.make_io()
                axes = [0.0] * 5
                axes[axis] = 5e-324
                with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
                    io.apply(Motion(*axes), 0.3)
                self.assert_only_zero_sdk_commands(ep)
                io.close()

    def test_invalid_numeric_commands_never_reach_sdk(self):
        for value in (float("nan"), float("inf"), float("-inf"), True, False):
            with self.subTest(value=value):
                io, ep, _ = self.make_io()
                with self.assertRaisesRegex(RobotIOError, "BAD_MOTION"):
                    io.apply(Motion(0, 0, 0, 0, value), 0.3)
                self.assert_only_zero_sdk_commands(ep)
                io.close()

    def test_normal_connect_still_rejects_unverified_before_factory(self):
        calls = []
        io = RobotIO(robot_factory=lambda: calls.append("created"))
        with self.assertRaisesRegex(RobotIOError, "AXES_NOT_VERIFIED"):
            io.connect(self.config())
        self.assertEqual(calls, [])

    def test_repeated_normal_connect_cannot_upgrade_active_preview(self):
        io, ep, _ = self.make_io()
        with self.assertRaisesRegex(RobotIOError, "ALREADY_CONNECTED"):
            io.connect(self.config(axes_verified=True))
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            io.apply(Motion(0.05, 0, 0), 0.3)
        self.assert_only_zero_sdk_commands(ep)

    def test_reentrant_connect_from_factory_cannot_upgrade_connecting_preview(self):
        clock = Clock()
        ep = FakeEP(clock)
        attempts = []
        def factory():
            with self.assertRaisesRegex(RobotIOError, "ALREADY_CONNECTED"):
                io.connect(self.config(axes_verified=True))
            attempts.append("rejected")
            return ep
        io = RobotIO(robot_factory=factory, clock=clock)
        self.addCleanup(io.close)
        io.connect_preview(self.config())
        self.assertEqual(attempts, ["rejected"])
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            io.apply(Motion(0, 0, 0, 2, 0), 0.3)
        self.assert_only_zero_sdk_commands(ep)

    def test_close_and_failed_normal_reconnect_do_not_grant_motion(self):
        io, ep, cfg = self.make_io()
        io.close()
        with self.assertRaisesRegex(RobotIOError, "AXES_NOT_VERIFIED"):
            io.connect(cfg)
        with self.assertRaisesRegex(RobotIOError, "NOT_CONNECTED"):
            io.apply(Motion(0.05, 0, 0), 0.3)
        io.connect_preview(cfg)
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            io.apply(Motion(0, 0.05, 0), 0.3)
        self.assert_only_zero_sdk_commands(ep)

    def test_explicit_verified_fresh_connection_retains_normal_control(self):
        io, ep, _ = self.make_io()
        io.close()
        io.connect(self.config(axes_verified=True))
        io.apply(Motion(0.05, 0, 0), 0.3)
        self.assertEqual(ep.calls[-2][2]["x"], 0.05)

    def test_failed_preview_connection_closes_and_allows_only_fresh_preview(self):
        clock = Clock()
        ep = FakeEP(clock)
        good_initialize = ep.initialize
        ep.initialize = lambda **kwargs: False
        io = RobotIO(robot_factory=lambda: ep, clock=clock)
        self.addCleanup(io.close)
        with self.assertRaisesRegex(RobotIOError, "CONNECT_FAILED"):
            io.connect_preview(self.config())
        self.assertEqual(ep.calls[-1][1], "close")
        ep.initialize = good_initialize
        io.connect_preview(self.config())
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            io.apply(Motion(0, 0, 1), 0.3)
        self.assert_only_zero_sdk_commands(ep)

    def test_fake_preview_is_stationary_and_does_not_fabricate_feedback(self):
        cfg = self.config()
        io = FakeRobotIO(cfg)
        io.connect_preview()
        io.apply(ZERO, 0.3)
        self.assertFalse(io.latest_telemetry().velocity.valid)
        self.assertFalse(cfg.axes_verified)
        with self.assertRaisesRegex(RobotIOError, "ALREADY_CONNECTED"):
            io.connect(self.config(axes_verified=True))
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            io.apply(Motion(0.01, 0, 0), 0.3)
        self.assertTrue(all(command == ZERO for _, command, _ in io.commands))


if __name__ == "__main__":
    unittest.main()
