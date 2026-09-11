"""组员实测入口的离线回归；全部使用假硬件，绝不连接机器人。"""
from dataclasses import replace
import contextlib
import io as text_io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from config import Config
from contracts import EvidenceReceipt, Frame, GimbalPose, Sample, Telemetry, ZERO
from robot_io import FakeRobotIO
from member_test import MemberSession, member_preflight
import member_test


class Clock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now


class MemoryMedia:
    fault = None

    def __init__(self):
        self.requests = {}
        self.events = []
        self.status = "SAVED"

    def submit(self, request):
        self.requests[request.request_id] = request

    def poll(self, request_id):
        return EvidenceReceipt(request_id, self.status,
                               "synthetic.png" if self.status == "SAVED" else None,
                               "synthetic disk failure" if self.status == "FAILED" else None)

    def log_event(self, event):
        self.events.append(event)


class MemberSessionTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.seq = 0
        self.config = replace(Config(), axes_verified=True, marker_source="local",
            tof_mounts={0: {"direction": "FRONT", "scale_to_m": .001,
                            "min_m": .02, "max_m": 4.0}})
        self.io = FakeRobotIO(self.config, clock=self.clock)
        self.io.connect()
        self.media = MemoryMedia()
        self.session = MemberSession(self.config, self.io, self.media,
                                     drive=True, clock=self.clock)

    def data(self, *, red=False, x=150, pose=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0),
             front=1.5, frame_age=0.0, telemetry_age=0.0, dt=.1):
        self.clock.now += dt
        self.seq += 1
        image = np.zeros((240, 320, 3), np.uint8)
        if red:
            cv2.circle(image, (x, 80), 14, (0, 0, 255), -1)
        image.setflags(write=False)
        frame = Frame(self.seq, self.clock.now-frame_age, image)
        stamp = self.clock.now-telemetry_age
        telemetry = Telemetry({0: Sample(front, stamp, front is not None)},
            Sample(pose, stamp, True), Sample(velocity, stamp, True),
            Sample(GimbalPose(0.0, -15.0), stamp, True))
        self.io.set_telemetry(telemetry)
        return frame, telemetry

    def step(self, **kwargs):
        frame, telemetry = self.data(**kwargs)
        return self.session.step(frame, telemetry, now=self.clock.now)

    def arm(self):
        self.step()
        self.session.toggle_arm()
        for _ in range(6):
            motion = self.step()
            if motion.forward_mps > 0:
                return motion
        self.fail("有效反馈、显式 drive 与 Space 后应允许低速直行")

    def red_then_release(self):
        self.arm()
        for _ in range(5):
            self.assertEqual(self.step(red=True), ZERO)
        self.assertTrue(self.session.waiting)
        for _ in range(12):
            motion = self.step()
            self.assertEqual(motion, ZERO)
            if not self.session.waiting:
                return
        self.fail("真实处理的新帧持续无红、已停稳，应结束等待")

    def test_preview_cannot_be_armed_or_send_nonzero_motion(self):
        self.session = MemberSession(self.config, self.io, self.media,
                                     drive=False, clock=self.clock)
        self.session.toggle_arm()
        for _ in range(4):
            self.assertEqual(self.step(), ZERO)
            self.assertEqual(self.step(red=True), ZERO)
        for _ in range(6):
            self.assertEqual(self.step(), ZERO)
        self.assertTrue(all(motion == ZERO for _, motion, _ in self.io.commands))

    def test_drive_does_not_move_until_explicitly_armed(self):
        for _ in range(8):
            self.assertEqual(self.step(), ZERO)
        self.arm()
        self.assertGreater(self.session.last_motion.forward_mps, 0.0)

    def test_pressing_space_requires_a_new_frame_after_unlock(self):
        frame, telemetry = self.data()
        self.assertEqual(self.session.step(frame, telemetry), ZERO)
        self.session.toggle_arm()
        self.assertEqual(self.session.step(frame, telemetry), ZERO)
        self.assertGreater(self.step().forward_mps, 0)

    def test_manual_disarm_stops_and_does_not_auto_resume(self):
        self.arm()
        self.session.toggle_arm()
        for _ in range(5):
            self.assertEqual(self.step(), ZERO)
        self.assertFalse(self.session.armed)

    def test_first_red_frame_stops_before_any_more_drive_command(self):
        self.arm()
        previous = len(self.io.commands)
        self.assertEqual(self.step(red=True), ZERO)
        self.assertTrue(self.session.waiting)
        self.assertTrue(all(motion == ZERO for _, motion, _ in self.io.commands[previous:]))

    def test_release_cycle_zero_then_next_frame_can_drive(self):
        self.red_then_release()
        self.assertGreater(self.step().forward_mps, 0)
        self.assertNotIn("green_go", [request.kind for request in self.media.requests.values()])
        self.assertIn("red_stop", [request.kind for request in self.media.requests.values()])

    def test_new_red_before_resume_preempts_again(self):
        self.red_then_release()
        previous = len(self.io.commands)
        self.assertEqual(self.step(red=True, x=240), ZERO)
        self.assertTrue(self.session.waiting)
        self.assertTrue(all(motion == ZERO for _, motion, _ in self.io.commands[previous:]))

    def test_release_needs_a_new_camera_frame_before_driving(self):
        self.red_then_release()
        obs = self.session.last_obs
        self.clock.now += .02
        telemetry = replace(obs.telemetry,
            velocity=Sample((0., 0., 0.), self.clock.now, True))
        self.io.set_telemetry(telemetry)
        self.assertEqual(self.session.step(obs.frame, telemetry, now=self.clock.now), ZERO)
        self.assertGreater(self.step().forward_mps, 0)

    def test_missing_camera_frame_stops(self):
        self.arm()
        _, telemetry = self.data()
        self.assertEqual(self.session.step(None, telemetry, now=self.clock.now), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_stale_camera_frame_stops(self):
        self.arm()
        self.assertEqual(self.step(frame_age=1.0), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_stale_feedback_stops(self):
        self.arm()
        self.assertEqual(self.step(telemetry_age=1.0), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_front_distance_below_limit_stops(self):
        self.arm()
        self.assertEqual(self.step(front=.2), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_missing_front_distance_stops(self):
        self.arm()
        self.assertEqual(self.step(front=None), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_invalid_distance_values_cannot_be_used_as_clearance(self):
        for value in (True, float("nan"), 5.0):
            with self.subTest(value=value):
                self.setUp()
                self.arm()
                self.assertEqual(self.step(front=value), ZERO)
                self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_out_of_order_camera_frame_stops(self):
        self.arm()
        frame, telemetry = self.data()
        frame = replace(frame, frame_id=1)
        self.assertEqual(self.session.step(frame, telemetry), ZERO)
        self.assertTrue(self.session.done)

    def test_slow_detector_cannot_issue_motion_from_a_frame_that_expired(self):
        self.arm()
        original = self.session.traffic.detect

        def slow_detect(frame):
            found = original(frame)
            self.clock.now += 1.0
            return found

        with patch.object(self.session.traffic, "detect", side_effect=slow_detect):
            self.assertEqual(self.step(), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_feedback_is_rechecked_before_nonzero_command(self):
        self.arm()
        frame, telemetry = self.data()
        stale = replace(telemetry, velocity=Sample((0., 0., 0.), self.clock.now-1.0, True))
        self.io.set_telemetry(stale)
        self.assertEqual(self.session.step(frame, telemetry, now=self.clock.now), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_distance_limit_ends_test_and_remains_stopped(self):
        self.arm()
        self.assertEqual(self.step(pose=(.7, 0.0, 0.0)), ZERO)
        self.assertTrue(self.session.done)
        self.session.toggle_arm()
        self.assertEqual(self.step(), ZERO)

    def test_yaw_drift_ends_test(self):
        self.arm()
        self.assertEqual(self.step(pose=(0., 0., 45.)), ZERO)
        self.assertTrue(self.session.done)

    def test_wall_clock_limit_ends_test_including_red_wait(self):
        self.arm()
        self.assertEqual(self.step(red=True), ZERO)
        self.assertEqual(self.step(red=True, dt=121.), ZERO)
        self.assertTrue(self.session.done)

    def test_io_fault_stops(self):
        self.arm()
        self.io.fault = "SYNTHETIC_FAULT"
        self.assertEqual(self.step(), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_media_fault_stops(self):
        self.arm()
        self.media.fault = "SYNTHETIC_CAPTURE_FAULT"
        self.assertEqual(self.step(), ZERO)
        self.assertEqual(self.io.commands[-1][1], ZERO)

    def test_pending_red_snapshot_does_not_release(self):
        self.media.status = "PENDING"
        self.arm()
        for _ in range(5):
            self.assertEqual(self.step(red=True), ZERO)
        self.assertTrue(self.media.requests)
        for _ in range(8):
            self.assertEqual(self.step(), ZERO)
        self.assertTrue(self.session.waiting)
        self.assertNotIn("green_go", [request.kind for request in self.media.requests.values()])

    def test_same_light_inserted_twice_produces_distinct_save_requests(self):
        self.red_then_release()
        first_ids = set(self.media.requests)
        self.assertEqual(len(first_ids), 1)
        for _ in range(5):
            self.assertEqual(self.step(red=True), ZERO)
        self.assertEqual(len(self.media.requests), 2)
        self.assertEqual(len(set(self.media.requests)-first_ids), 1)
        self.assertEqual({request.kind for request in self.media.requests.values()}, {"red_stop"})


class MemberEntryTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config(), axes_verified=True, marker_source="local")

    def test_preview_does_not_require_axis_calibration_or_front_sensor(self):
        # 零动作预览不需要为底盘轴、标签/岔路/终点编造标定信息。
        member_preflight(replace(self.config, axes_verified=False), drive=False)

    def test_drive_requires_real_front_sensor_registration(self):
        with self.assertRaises(ValueError):
            member_preflight(replace(self.config, tof_auto_front=False), drive=True)

    def test_non_ap_connections_are_rejected_without_silent_rewrite(self):
        config = replace(self.config, conn_type="sta")
        for drive in (False, True):
            with self.subTest(drive=drive), \
                    patch.object(member_test, "RobotIO", side_effect=AssertionError("禁止连接实车")) as factory:
                with self.assertRaisesRegex(ValueError, "ap|AP|直连"):
                    member_test.run_test(config, drive=drive)
            factory.assert_not_called()
            self.assertEqual(config.conn_type, "sta")

    def test_unverified_drive_axes_are_rejected_before_connect(self):
        config = replace(self.config, hardware_profile="custom", axes_verified=False,
            tof_mounts={0: {"direction": "FRONT", "scale_to_m": .001,
                            "min_m": .02, "max_m": 4.0}})
        with patch.object(member_test, "RobotIO", side_effect=AssertionError("禁止连接实车")) as factory:
            with self.assertRaisesRegex(ValueError, "axes_verified"):
                member_test.run_test(config, drive=True)
            factory.assert_not_called()

    def test_other_rules_and_sdk_subscriptions_are_rejected(self):
        for changes in ({"external_light_release": "green"}, {"traffic_mode": "road"},
                        {"marker_source": "sdk"}, {"line_source": "sdk"},
                        {"fixed_light_template_dir": "unverified_lamp_assets"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                member_preflight(replace(self.config, **changes))

    def test_nonfinite_zero_and_excessive_speed_are_rejected(self):
        for name, value in (("speed", .11), ("speed", float("nan")), ("speed", True),
                            ("distance", 0), ("duration", float("inf"))):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                member_preflight(self.config, **{name: value})

    def test_config_generation_is_offline_and_does_not_invent_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"member.json"
            with patch.object(member_test, "RobotIO") as factory:
                with contextlib.redirect_stdout(text_io.StringIO()):
                    self.assertEqual(member_test.main(["--write-config", str(path)]), 0)
                factory.assert_not_called()
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(data["axes_verified"], False)
            self.assertEqual(data["tof_mounts"], {})
            self.assertEqual(data["external_light_release"], "red_removed")
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                member_test.write_member_config(path)
            self.assertEqual(path.read_bytes(), before)

    def test_cli_rejects_conflicting_modes_and_invalid_arguments(self):
        for args in (["--preview", "--drive"],
                     ["--drive", "--speed", "nan"]):
            with self.subTest(args=args), patch.object(member_test, "RobotIO") as factory:
                with contextlib.redirect_stderr(text_io.StringIO()), self.assertRaises(SystemExit):
                    member_test.main(args)
                factory.assert_not_called()

    def run_fake_gui(self, fail_at=None):
        events = []
        config = self.config

        class RunIO(FakeRobotIO):
            def connect_preview(self, actual_config):
                events.append("connect_preview")
                if fail_at == "connect":
                    raise RuntimeError("synthetic connect failure")
                return super().connect(actual_config)

            def connect(self, actual_config):
                raise AssertionError("预览不应调用可运动的connect")

            def latest_telemetry(self):
                stamp = time.monotonic()
                return Telemetry({}, Sample((0., 0., 0.), stamp, True),
                    Sample((0., 0., 0.), stamp, True),
                    Sample(GimbalPose(0., -15.), stamp, True))

            def stop_all(self):
                events.append("stop")
                super().stop_all()

            def close(self):
                events.append("io_close")
                super().close()

        class RunMedia(MemoryMedia):
            def start(self, camera, run_id):
                events.append("media_start")
                if fail_at == "media_start":
                    raise RuntimeError("synthetic stream failure")

            def latest(self, max_age_s):
                return Frame(1, time.monotonic(), np.zeros((240, 320, 3), np.uint8))

            def close(self):
                events.append("media_close")

        fake_io, media = RunIO(config), RunMedia()
        show_effect = RuntimeError("synthetic GUI failure") if fail_at == "show" else None
        key_effect = KeyboardInterrupt() if fail_at == "keyboard" else None
        with patch.object(member_test, "RobotIO", return_value=fake_io), \
             patch.object(member_test, "MediaService", return_value=media), \
             patch.object(member_test, "_show", side_effect=show_effect), \
             patch.object(cv2, "waitKey", return_value=-1 if fail_at == "window" else ord("q"), side_effect=key_effect), \
             patch.object(cv2, "getWindowProperty", return_value=0 if fail_at == "window" else 1), \
             patch.object(cv2, "destroyAllWindows", side_effect=lambda: events.append("windows_close")), \
             contextlib.redirect_stdout(text_io.StringIO()):
            if fail_at in {"connect", "media_start", "show"}:
                with self.assertRaises(RuntimeError):
                    member_test.run_test(config)
            else:
                self.assertEqual(member_test.run_test(config), "USER_STOP")
        self.assertIn("stop", events)
        self.assertIn("connect_preview", events)
        self.assertLess(events.index("stop"), events.index("media_close"))
        self.assertLess(events.index("media_close"), events.index("io_close"))
        self.assertLess(events.index("io_close"), events.index("windows_close"))
        self.assertTrue(all(motion == ZERO for _, motion, _ in fake_io.commands))

    def test_q_closes_preview_with_stop_before_media_and_robot_cleanup(self):
        self.run_fake_gui()

    def test_keyboard_interrupt_cleans_up(self):
        self.run_fake_gui("keyboard")

    def test_closing_window_finishes_and_cleans_up(self):
        self.run_fake_gui("window")

    def test_connect_stream_and_gui_exceptions_all_clean_up(self):
        for failure in ("connect", "media_start", "show"):
            with self.subTest(failure=failure):
                self.run_fake_gui(failure)


class MemberDefaultPreviewTests(unittest.TestCase):
    def setUp(self):
        original_cwd = Path.cwd()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(os.chdir, original_cwd)
        root = Path(temporary.name).resolve()
        self.code_dir = root / "最新代码"
        self.caller_dir = root / "调用目录"
        self.code_dir.mkdir()
        self.caller_dir.mkdir()
        os.chdir(self.caller_dir)
        file_patch = patch.object(member_test, "__file__", str(self.code_dir / "member_test.py"))
        file_patch.start()
        self.addCleanup(file_patch.stop)

    def invoke_preview(self, argv):
        calls = []

        def run(config, **options):
            calls.append((config, options, Path.cwd()))
            return "USER_STOP"

        with patch.object(member_test, "run_test", side_effect=run) as run_test, \
                patch.object(member_test, "RobotIO", side_effect=AssertionError("禁止连接实车")) as factory, \
                contextlib.redirect_stdout(text_io.StringIO()):
            self.assertEqual(member_test.main(argv), 0)
        run_test.assert_called_once()
        factory.assert_not_called()
        self.assertIs(calls[0][1]["drive"], False)
        return calls[0]

    def test_no_arguments_create_default_config_and_preview_in_same_run(self):
        config, options, cwd = self.invoke_preview([])
        path = self.code_dir / "member_test.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertIs(data["axes_verified"], False)
        self.assertIs(config.axes_verified, False)
        self.assertEqual(data["tof_mounts"], {})
        self.assertEqual(config.marker_source, "local")
        self.assertEqual(config.external_light_release, "red_removed")
        self.assertEqual(cwd, self.code_dir)
        self.assertFalse((self.caller_dir / "member_test.json").exists())

    def test_no_arguments_keep_existing_config_bytes_and_values(self):
        path = self.code_dir / "member_test.json"
        member_test.write_member_config(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(team_id="12", output_dir="自己的记录", red_absent_min_s=.4)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        original = path.read_bytes()
        config, options, cwd = self.invoke_preview([])
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(config.team_id, "12")
        self.assertEqual(config.output_dir, "自己的记录")
        self.assertEqual(config.red_absent_min_s, .4)
        self.assertIs(config.axes_verified, False)
        self.assertEqual(cwd, self.code_dir)

    def test_explicit_preview_without_config_also_uses_default_file(self):
        config, options, cwd = self.invoke_preview(["--preview"])
        self.assertTrue((self.code_dir / "member_test.json").is_file())
        self.assertIs(config.axes_verified, False)
        self.assertEqual(cwd, self.code_dir)

    def test_no_mode_with_explicit_config_keeps_callers_path_and_values(self):
        path = self.caller_dir / "现场.json"
        member_test.write_member_config(path)
        original = path.read_bytes()
        config, options, cwd = self.invoke_preview(["--config", "现场.json"])
        self.assertEqual(path.read_bytes(), original)
        self.assertIs(config.axes_verified, False)
        self.assertEqual(cwd, self.caller_dir)
        self.assertFalse((self.code_dir / "member_test.json").exists())

    def test_explicit_drive_without_config_fails_before_creating_or_connecting(self):
        with patch.object(member_test, "run_test") as run_test, \
                patch.object(member_test, "RobotIO") as factory, \
                contextlib.redirect_stderr(text_io.StringIO()), self.assertRaises(SystemExit):
            member_test.main(["--drive"])
        run_test.assert_not_called()
        factory.assert_not_called()
        self.assertFalse((self.code_dir / "member_test.json").exists())
        self.assertFalse((self.caller_dir / "member_test.json").exists())


if __name__ == "__main__":
    unittest.main()
