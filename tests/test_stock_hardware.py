"""原装 EP 自动登记真实前向 ToF：只注入 FakeEP，不连接实车。"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from contracts import Motion, ZERO
from robot_io import FakeRobotIO, RobotIO, RobotIOError
from test_io_media import FakeEP


class Clock:
    def __init__(self):
        self.now = 100.0
        self.step = .005

    def __call__(self):
        self.now += self.step
        return self.now


def reading(channel, value=1800):
    payload = [0, 0, 0, 0]
    payload[channel] = value
    return tuple(payload)


class ScriptedEP(FakeEP):
    def __init__(self, clock, readings, *, identical_timestamps=False, before_read=None):
        super().__init__(clock)
        self.readings = readings
        self.clock = clock
        self.identical_timestamps = identical_timestamps
        self.before_read = before_read
        self.sensor.sub_distance = self.subscribe_distances

    def subscribe_distances(self, callback, **kwargs):
        self.calls.append(("sensor", "sub_distance", kwargs))
        self.sensor.callbacks["sub_distance"] = callback
        step = self.clock.step
        if self.identical_timestamps:
            self.clock.step = 0
        try:
            for index, payload in enumerate(self.readings):
                if self.before_read:
                    self.before_read(index)
                callback(payload)
        finally:
            self.clock.step = step
        return True


class StockHardwareTests(unittest.TestCase):
    def config(self, **changes):
        base = dict(hardware_profile="stock_ep", axes_verified=False, conn_type="ap",
                    tof_auto_front=True, tof_auto_min_m=.05, tof_auto_max_m=10.,
                    tof_auto_stable_samples=3, tof_mounts={},
                    line_source="local", marker_source="local", capability_timeout_s=.06)
        base.update(changes)
        return replace(Config(), **base)

    def make_io(self, readings, config=None, **ep_kwargs):
        clock = Clock()
        ep = ScriptedEP(clock, readings, **ep_kwargs)
        io = RobotIO(robot_factory=lambda: ep, clock=clock)
        self.addCleanup(io.close)
        return io, ep, clock, config or self.config()

    def assert_stopped_and_closed(self, io, ep):
        self.assertFalse(io._connected)
        self.assertIsNone(io._ep)
        self.assertEqual(ep.calls[-1], ("robot", "close", {}))
        drives = [entry for entry in ep.calls if entry[1] == "drive_speed"]
        self.assertTrue(drives)
        for _, _, kwargs in drives:
            self.assertTrue(all(value == 0 for key, value in kwargs.items() if key != "timeout"))

    def test_stock_profile_uses_ap_and_three_real_samples_without_faking_axes_or_distance(self):
        io, ep, clock, cfg = self.make_io([reading(2, 1700), reading(2, 1800), reading(2, 1900)])
        cap = io.connect(cfg)
        self.assertEqual(cap.tof_channels, (2,))
        self.assertFalse(cfg.axes_verified)
        self.assertEqual(cfg.tof_mounts, {})
        effective = io.effective_config
        self.assertFalse(effective.axes_verified)
        self.assertEqual(effective.tof_mounts, {2: {"direction": "FRONT", "scale_to_m": .001,
                                                  "min_m": .05, "max_m": 10.}})
        self.assertAlmostEqual(io.latest_telemetry().ranges[2].value, 1.9)
        self.assertIn(("robot", "initialize", {"conn_type": "ap"}), ep.calls)
        io.apply(Motion(.05, 0, 0), .3)
        self.assertEqual(ep.calls[-2][2]["x"], .05)

    def test_front_identity_is_profile_based_and_accepts_any_single_real_channel(self):
        for channel in range(4):
            with self.subTest(channel=channel):
                io, ep, clock, cfg = self.make_io([reading(channel)] * 3)
                self.assertEqual(io.connect(cfg).tof_channels, (channel,))
                self.assertEqual(io.effective_config.tof_mounts[channel]["direction"], "FRONT")
                io.close()

    def test_effective_config_is_readonly_and_mutating_its_snapshot_cannot_change_io(self):
        io, _, _, cfg = self.make_io([reading(1)] * 3)
        io.connect(cfg)
        snapshot = io.effective_config
        snapshot.tof_mounts[1]["direction"] = "BACK"
        self.assertEqual(io.effective_config.tof_mounts[1]["direction"], "FRONT")
        with self.assertRaises(AttributeError):
            io.effective_config = cfg
        fake = FakeRobotIO(cfg)
        self.assertIs(fake.effective_config, cfg)

    def test_multiple_valid_channels_fail_explicitly_and_never_choose_nearest(self):
        io, ep, _, cfg = self.make_io([(800, 0, 1800, 0)] * 3)
        with self.assertRaisesRegex(RobotIOError, "AUTO_TOF_AMBIGUOUS_CHANNELS:0,2"):
            io.connect(cfg)
        self.assert_stopped_and_closed(io, ep)
        self.assertEqual(cfg.tof_mounts, {})

    def test_no_valid_callback_or_invalid_payload_does_not_become_a_front_sensor(self):
        cases = [([], "AUTO_TOF_NO_VALID_CHANNEL"), ([None] * 3, "AUTO_TOF_NO_VALID_CHANNEL"),
                 ([(0, 0, 0, 0)] * 3, "AUTO_TOF_NO_VALID_CHANNEL"),
                 ([(float("nan"), True, "1500", 65535)] * 3, "TOF_NO_VALID_MEASUREMENT"),
                 ([(float("inf"), -500, 49, 10001)] * 3, "TOF_NO_VALID_MEASUREMENT"),
                 ([(1800,)] * 3, "AUTO_TOF_NO_VALID_CHANNEL")]
        for readings, reason in cases:
            with self.subTest(readings=readings):
                io, ep, _, cfg = self.make_io(readings)
                with self.assertRaisesRegex(RobotIOError, reason):
                    io.connect(cfg)
                self.assert_stopped_and_closed(io, ep)

    def test_one_callback_repeatedly_polled_never_counts_as_three(self):
        io, ep, _, cfg = self.make_io([reading(0)])
        with self.assertRaisesRegex(RobotIOError, "AUTO_TOF_NOT_STABLE"):
            io.connect(cfg)
        self.assert_stopped_and_closed(io, ep)

    def test_same_timestamp_callbacks_do_not_confirm_stability(self):
        io, ep, _, cfg = self.make_io([reading(0)] * 3, identical_timestamps=True)
        with self.assertRaisesRegex(RobotIOError, "AUTO_TOF_NOT_STABLE"):
            io.connect(cfg)
        self.assert_stopped_and_closed(io, ep)

    def test_invalid_or_changed_channel_resets_three_sample_confirmation(self):
        for readings in ([reading(0), reading(0), (0, 0, 0, 0), reading(0)],
                         [reading(0), reading(1), reading(1)]):
            with self.subTest(readings=readings):
                io, ep, _, cfg = self.make_io(readings)
                with self.assertRaisesRegex(RobotIOError, "AUTO_TOF_NOT_STABLE"):
                    io.connect(cfg)
                self.assert_stopped_and_closed(io, ep)
        io, _, _, cfg = self.make_io([reading(0), reading(1), reading(1), reading(1)])
        self.assertEqual(io.connect(cfg).tof_channels, (1,))

    def test_stale_earlier_samples_do_not_confirm_current_sensor(self):
        io, ep, clock, cfg = self.make_io([reading(0)] * 4)
        ep.before_read = lambda index: setattr(clock, "now", clock.now + .5) if index == 3 else None
        with self.assertRaisesRegex(RobotIOError, "AUTO_TOF_NOT_STABLE"):
            io.connect(cfg)
        self.assert_stopped_and_closed(io, ep)

    def test_explicit_mounts_bypass_auto_discovery_and_keep_registered_directions(self):
        mounts = {1: {"direction": "FRONT", "scale_to_m": .001, "min_m": .1, "max_m": 4.},
                  3: {"direction": "LEFT", "scale_to_m": .001, "min_m": .1, "max_m": 4.}}
        cfg = self.config(tof_mounts=mounts)
        io, ep, _, _ = self.make_io([(0, 1900, 0, 800)], cfg)
        self.assertEqual(io.connect(cfg).tof_channels, (1, 3))
        self.assertEqual(io.effective_config.tof_mounts, mounts)
        self.assertEqual(io.latest_telemetry().ranges[3].value, .8)

    def test_custom_profile_still_requires_verified_axes_before_sdk_creation(self):
        calls = []
        io = RobotIO(robot_factory=lambda: calls.append(1))
        with self.assertRaisesRegex(RobotIOError, "AXES_NOT_VERIFIED"):
            io.connect(self.config(hardware_profile="custom"))
        self.assertEqual(calls, [])

    def test_stock_preview_observes_tof_without_requiring_target_and_forbids_motion(self):
        io, ep, _, cfg = self.make_io([])
        self.assertEqual(io.connect_preview(cfg).tof_channels, ())
        self.assertTrue(any(method == "sub_distance" for _, method, _ in ep.calls))
        io.apply(ZERO, .3)
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            io.apply(Motion(0, 0, 0, .000001, 0), .3)

    def test_auto_range_loses_validity_on_stale_invalid_changed_or_ambiguous_data(self):
        io, ep, clock, cfg = self.make_io([reading(2)] * 3)
        io.connect(cfg)
        callback = ep.sensor.callbacks["sub_distance"]
        for payload in (reading(2, True), reading(2, float("nan")), reading(2, "1800"),
                        reading(1), (0, 1800, 1800, 0)):
            with self.subTest(payload=payload):
                callback(payload)
                self.assertFalse(io.latest_telemetry().ranges[2].valid)
        callback(reading(2, 1800))
        self.assertEqual(io.latest_telemetry().ranges[2].value, 1.8)
        clock.now += cfg.range_max_age_s + .01
        self.assertFalse(io.latest_telemetry().ranges[2].valid)

    def test_reconnect_discards_late_old_callbacks_and_confirms_a_new_channel(self):
        io, first, clock, cfg = self.make_io([reading(2)] * 3)
        io.connect(cfg)
        late_callback = first.sensor.callbacks["sub_distance"]
        io.close()
        second = ScriptedEP(clock, [reading(1)] * 3)
        def new_factory():
            for _ in range(3):
                late_callback(reading(2))
            return second
        io._factory = new_factory
        io.connect(cfg)
        self.assertEqual(io.capabilities.tof_channels, (1,))
        self.assertEqual(io._raw["distance"][2], 3)
        self.assertEqual(set(io.effective_config.tof_mounts), {1})


if __name__ == "__main__":
    unittest.main()
