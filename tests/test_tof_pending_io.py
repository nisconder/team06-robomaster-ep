"""启动等待真实 ToF 测量：仅 FakeEP；禁止创建任何网络 socket。"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from contracts import Motion, ZERO
from robot_io import RobotIO, RobotIOError
from test_stock_hardware import Clock, ScriptedEP, reading


class PendingToFTests(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket", side_effect=AssertionError("OFFLINE_TEST_NO_NETWORK"))
        guard.start()
        self.addCleanup(guard.stop)

    def fixture(self, readings=None, **changes):
        config = replace(Config(), hardware_profile="stock_ep", axes_verified=False,
                         tof_auto_front=True, tof_mounts={}, line_source="local",
                         marker_source="local", capability_timeout_s=.06,
                         telemetry_max_age_s=.5, range_max_age_s=.5)
        config = replace(config, **changes)
        clock = Clock()
        ep = ScriptedEP(clock, [reading(0, 65534)] * 3 if readings is None else readings)
        io = RobotIO(robot_factory=lambda: ep, clock=clock)
        self.addCleanup(io.close)
        return io, ep, clock, config

    def pending(self, **changes):
        io, ep, clock, config = self.fixture(**changes)
        capabilities = io.connect_for_task(config)
        self.assertTrue(io.awaiting_tof_measurement)
        self.assertEqual(capabilities.tof_channels, ())
        clock.step = 0
        return io, ep, clock, config

    def feed(self, io, ep, clock, payload, *, elapsed=.02, refresh=True):
        clock.now += elapsed
        if refresh:
            ep.gimbal.callbacks["sub_angle"]((0, 0, 0, 0))
            ep.chassis.callbacks["sub_position"]((0, 0, 0))
            ep.chassis.callbacks["sub_attitude"]((0, 0, 0))
            ep.chassis.callbacks["sub_velocity"]((0, 0, 0, 0, 0, 0))
        ep.sensor.callbacks["sub_distance"](payload)
        return io.poll_tof_registration()

    def assert_only_zero_commands(self, ep):
        drives = [kwargs for _, method, kwargs in ep.calls if method == "drive_speed"]
        self.assertTrue(drives)
        self.assertTrue(all(value == 0 for kwargs in drives
                            for name, value in kwargs.items() if name != "timeout"))

    def test_65534_preserves_connection_without_inventing_distance_or_fault(self):
        io, ep, clock, config = self.pending()
        self.assertIsNone(io.fault)
        self.assertTrue(io._connected)
        self.assertIs(io._ep, ep)
        self.assertEqual(io.effective_config.tof_mounts, {})
        self.assertEqual(dict(io.latest_telemetry().ranges), {})
        self.assertEqual(config.tof_mounts, {})
        report = io.connection_diagnostics
        self.assertEqual(report["reason"], "CONNECTED_WAITING_TOF")
        self.assertEqual(report["status"], "NO_VALUE_IN_RANGE")
        self.assertEqual(report["callback_count"], 3)
        self.assertEqual(report["raw"], [65534, 0, 0, 0])
        self.assertIsNone(report["slots"][0]["distance_m"])
        with self.assertRaises(AttributeError):
            io.awaiting_tof_measurement = False
        io.apply(ZERO, .3)
        self.assert_only_zero_commands(ep)

    def test_every_axis_nonzero_is_rejected_before_clipping_and_zero_remains_usable(self):
        io, ep, clock, config = self.pending()
        for axis in range(5):
            values = [0.] * 5
            values[axis] = 1e-12
            with self.subTest(axis=axis), self.assertRaisesRegex(RobotIOError, "TOF_MEASUREMENT_PENDING"):
                io.apply(Motion(*values), .3)
            self.assertIsNone(io.fault)
            self.assertTrue(io.awaiting_tof_measurement)
            io.apply(ZERO, .3)
        with self.assertRaisesRegex(RobotIOError, "BAD_MOTION"):
            io.apply(Motion(float("nan"), 0, 0), .3)
        self.assertIsNone(io.fault)
        self.assert_only_zero_commands(ep)

    def test_only_three_new_unique_fresh_samples_register_actual_channel(self):
        io, ep, clock, config = self.pending()
        for _ in range(8):
            self.assertFalse(io.poll_tof_registration())
        self.assertFalse(self.feed(io, ep, clock, reading(2, 900)))
        self.assertFalse(self.feed(io, ep, clock, reading(2, 1000)))
        self.assertEqual(io.capabilities.tof_channels, ())
        self.assertEqual(io.effective_config.tof_mounts, {})
        self.assertTrue(self.feed(io, ep, clock, reading(2, 1100)))
        self.assertFalse(io.awaiting_tof_measurement)
        self.assertEqual(io.capabilities.tof_channels, (2,))
        self.assertEqual(io.effective_config.tof_mounts[2]["direction"], "FRONT")
        self.assertEqual(io.latest_telemetry().ranges[2].value, 1.1)
        self.assertEqual(config.tof_mounts, {})
        self.assertEqual(io.connection_diagnostics["reason"], "CONNECTED")
        self.assertEqual(sum(method == "initialize" for _, method, _ in ep.calls), 1)
        io.apply(Motion(.01, 0, 0), .3)
        self.assertEqual(ep.calls[-2][2]["x"], .01)

    def test_configured_sample_count_above_three_is_preserved(self):
        io, ep, clock, config = self.pending(tof_auto_stable_samples=4)
        for _ in range(3):
            self.assertFalse(self.feed(io, ep, clock, reading(3)))
        self.assertTrue(self.feed(io, ep, clock, reading(3)))
        self.assertEqual(io.capabilities.tof_channels, (3,))

    def test_invalid_and_changed_unconfirmed_candidate_reset_consecutive_count(self):
        io, ep, clock, config = self.pending()
        for payload in (reading(0), reading(0), (0, 0, 0, 0), reading(1), reading(2), reading(2)):
            self.assertFalse(self.feed(io, ep, clock, payload))
        self.assertTrue(self.feed(io, ep, clock, reading(2)))
        self.assertEqual(io.capabilities.tof_channels, (2,))

    def test_same_timestamp_or_long_gap_does_not_count_as_three(self):
        io, ep, clock, config = self.pending()
        for _ in range(3):
            self.assertFalse(self.feed(io, ep, clock, reading(1), elapsed=0))
        self.assertFalse(self.feed(io, ep, clock, reading(1), elapsed=config.range_max_age_s+.1))
        self.assertFalse(self.feed(io, ep, clock, reading(1)))
        self.assertTrue(self.feed(io, ep, clock, reading(1)))

    def test_stale_queued_distances_cannot_complete_registration(self):
        io, ep, clock, config = self.pending()
        callback = ep.sensor.callbacks["sub_distance"]
        for _ in range(3):
            clock.now += .02
            callback(reading(1))
        clock.now += config.range_max_age_s+.1
        self.assertFalse(io.poll_tof_registration())
        self.assertEqual(io.capabilities.tof_channels, ())
        self.assertEqual(io.effective_config.tof_mounts, {})
        self.assertTrue(io.awaiting_tof_measurement)

    def test_65534_all_zero_and_empty_polls_never_register(self):
        io, ep, clock, config = self.pending()
        for payload in [reading(0, 65534)]*4 + [(0, 0, 0, 0)]*4:
            self.assertFalse(self.feed(io, ep, clock, payload))
            self.assertEqual(io.capabilities.tof_channels, ())
        self.assertIsNone(io.fault)
        self.assertEqual(io.effective_config.tof_mounts, {})
        self.assert_only_zero_commands(ep)

    def test_ambiguous_channels_and_change_after_confirmation_are_explicit_faults(self):
        for sequence, reason in (([(900, 0, 1000, 0)], "AUTO_TOF_AMBIGUOUS_CHANNELS:0,2"),
                                 ([reading(0)]*3 + [reading(1)], "AUTO_TOF_CHANNEL_CHANGED")):
            with self.subTest(reason=reason):
                io, ep, clock, config = self.pending()
                for payload in sequence:
                    clock.now += .02
                    ep.sensor.callbacks["sub_distance"](payload)
                with self.assertRaisesRegex(RobotIOError, reason):
                    io.poll_tof_registration()
                self.assertEqual(io.fault, reason)
                self.assertEqual(io.capabilities.tof_channels, ())
                self.assertTrue(io.awaiting_tof_measurement)
                self.assert_only_zero_commands(ep)

    def test_missing_or_stale_other_feedback_cannot_enter_pending(self):
        for missing in ("gimbal", "chassis", "vision"):
            with self.subTest(missing=missing):
                io, ep, clock, config = self.fixture(marker_source="sdk")
                getattr(ep, missing).no_data = True
                with self.assertRaises(RobotIOError):
                    io.connect_for_task(config)
                self.assertFalse(io.awaiting_tof_measurement)
                self.assertFalse(io._connected)
                self.assertEqual(ep.calls[-1][1], "close")
        io, ep, clock, config = self.fixture(marker_source="sdk", vision_max_age_s=.001)
        with self.assertRaises(RobotIOError):
            io.connect_for_task(config)
        self.assertFalse(io.awaiting_tof_measurement)

    def test_stale_requested_sdk_vision_is_explicit_fault_not_indefinite_tof_wait(self):
        for source in ("line", "marker"):
            with self.subTest(source=source):
                io, ep, clock, config = self.pending(**{source + "_source": "sdk"})
                clock.now += config.vision_max_age_s + .01
                reason = "STALE_SDK_" + source.upper()
                with self.assertRaisesRegex(RobotIOError, reason):
                    self.feed(io, ep, clock, reading(0, 65534))
                self.assertTrue(io.awaiting_tof_measurement)
                self.assertEqual(io.capabilities.tof_channels, ())
                self.assertEqual(io.fault, reason)
                self.assertEqual(io.connection_diagnostics["reason"], reason)
                self.assert_only_zero_commands(ep)

    def test_registered_range_becomes_invalid_on_multiple_channels(self):
        io, ep, clock, config = self.pending()
        for _ in range(3):
            self.feed(io, ep, clock, reading(2))
        self.assertFalse(io.awaiting_tof_measurement)
        self.feed(io, ep, clock, (900, 0, 1800, 0))
        self.assertFalse(io.latest_telemetry().ranges[2].valid)
        self.assertIsNone(io.latest_telemetry().ranges[2].value)
        self.assert_only_zero_commands(ep)

    def test_registered_range_becomes_invalid_on_confirmed_channel_change(self):
        io, ep, clock, config = self.pending()
        for _ in range(3):
            self.feed(io, ep, clock, reading(2))
        self.assertFalse(io.awaiting_tof_measurement)
        self.feed(io, ep, clock, reading(1))
        self.assertFalse(io.latest_telemetry().ranges[2].valid)
        self.assertIsNone(io.latest_telemetry().ranges[2].value)
        self.assertEqual(set(io.effective_config.tof_mounts), {2})
        self.assert_only_zero_commands(ep)

    def test_missing_stale_malformed_or_all_zero_distances_remain_strict_errors(self):
        for readings in ([], [(0, 0, 0, 0)]*3, [(65534,)]*3):
            with self.subTest(readings=readings):
                io, ep, clock, config = self.fixture(readings)
                with self.assertRaises(RobotIOError):
                    io.connect_for_task(config)
                self.assertFalse(io.awaiting_tof_measurement)
                self.assertFalse(io._connected)
        io, ep, clock, config = self.fixture(range_max_age_s=.001)
        with self.assertRaises(RobotIOError):
            io.connect_for_task(config)
        self.assertFalse(io.awaiting_tof_measurement)

    def test_original_strict_connect_preview_and_explicit_mounts_are_unchanged(self):
        io, ep, clock, config = self.fixture()
        with self.assertRaisesRegex(RobotIOError, "TOF_NO_VALID_MEASUREMENT"):
            io.connect(config)
        self.assertFalse(io.awaiting_tof_measurement)
        preview, ep, clock, config = self.fixture()
        preview.connect_preview(config)
        self.assertFalse(preview.awaiting_tof_measurement)
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            preview.apply(Motion(.001, 0, 0), .3)
        mounts = {0: {"direction": "FRONT", "scale_to_m": .001, "min_m": .05, "max_m": 10}}
        explicit, ep, clock, config = self.fixture(tof_mounts=mounts)
        with self.assertRaisesRegex(RobotIOError, "CAPABILITY_NOT_VERIFIED"):
            explicit.connect_for_task(config)
        self.assertFalse(explicit.awaiting_tof_measurement)

    def test_ready_task_connection_does_not_enter_pending(self):
        io, ep, clock, config = self.fixture([reading(3)]*3)
        self.assertEqual(io.connect_for_task(config).tof_channels, (3,))
        self.assertFalse(io.awaiting_tof_measurement)
        self.assertTrue(io.poll_tof_registration())

    def test_close_and_reconnect_clear_pending_state_and_discard_old_callbacks(self):
        io, first, clock, config = self.pending()
        late_callback = first.sensor.callbacks["sub_distance"]
        self.feed(io, first, clock, reading(1))
        io.close()
        self.assertFalse(io.awaiting_tof_measurement)
        self.assertIsNone(io._auto_front_state)
        self.assertIsNone(io._auto_front_config)
        self.assertIsNone(io._auto_front_channel)
        with self.assertRaisesRegex(RobotIOError, "NOT_CONNECTED"):
            io.poll_tof_registration()
        clock.step = .005
        second = ScriptedEP(clock, [reading(0, 65534)]*3)
        io._factory = lambda: second
        io.connect_for_task(config)
        clock.step = 0
        for _ in range(3):
            late_callback(reading(1))
        self.assertFalse(io.poll_tof_registration())
        self.assertEqual(io.latest_tof_diagnostics()["callback_count"], 3)
        self.assertFalse(self.feed(io, second, clock, reading(2)))
        self.assertFalse(self.feed(io, second, clock, reading(2)))
        self.assertTrue(self.feed(io, second, clock, reading(2)))
        self.assertEqual(io.capabilities.tof_channels, (2,))


if __name__ == "__main__":
    unittest.main()
