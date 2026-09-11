"""真机入口启动顺序回归：全部依赖是假对象，不调用SDK或真实等待。"""
import contextlib
from dataclasses import replace
import io as text_io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from config import Config
import main as app


class StartupHarness:
    def __init__(self, fail_at=None, error=None):
        self.config = Config()
        self.effective = replace(self.config, control_hz=40,
            tof_mounts={2: {"direction": "FRONT", "scale_to_m": .001, "min_m": .02, "max_m": 5.}})
        self.events, self.logged = [], []
        self.fail_at = fail_at
        self.error = error or RuntimeError("SYNTHETIC_STARTUP_FAILURE")
        self.run_id = None
        self.camera = object()
        self.devices = {"status": "PASSED", "camera": {"frame_id": 3},
                        "front_tof": [{"channel": 2, "distance_m": 1.2}]}
        harness = self

        class IO:
            camera = harness.camera

            def connect(self, config):
                if config is not harness.config:
                    raise AssertionError("连接时应使用调用方原配置")
                harness.event("connect")
                return SimpleNamespace(has_gimbal=True)

            @property
            def effective_config(self):
                harness.event("effective_config")
                return harness.effective

            def stop_all(self):
                harness.event("stop")

            def close(self):
                harness.event("io_close")

        class Media:
            def start(self, camera, run_id):
                if camera is not harness.camera:
                    raise AssertionError("只能使用已连接IO的相机")
                harness.event("media_start")
                harness.run_id = run_id

            def log_event(self, event):
                harness.event("verified_event")
                harness.logged.append(event)

            def close(self):
                harness.event("media_close")

        class Controller:
            state = "RUNNING"

            def build_observation(self):
                harness.event("build_observation")
                return "SYNTHETIC_OBSERVATION"

            def tick(self, observation):
                if observation != "SYNTHETIC_OBSERVATION":
                    raise AssertionError("任务应使用其观测")
                harness.event("tick")
                self.state = "FINISHED"

            def report(self):
                harness.event("report")
                return {"state": self.state, "run_id": harness.run_id}

            def error(self, reason):
                harness.event("controller_error:" + reason)
                self.state = "ERROR"

        self.io, self.media, self.controller = IO(), Media(), Controller()

    def event(self, name):
        self.events.append(name)
        if name == self.fail_at:
            raise self.error

    def create_io(self):
        self.event("io_create")
        return self.io

    def create_media(self, config):
        self.event("media_create")
        return self.media

    def check(self, io, media, config, *, wait_for_tof=False, preview=False):
        if io is not self.io or media is not self.media or config is not self.effective:
            raise AssertionError("设备检查须接收连接后实际生效的配置及同一IO/媒体")
        self.event("check_devices")
        if not wait_for_tof or not preview:
            raise AssertionError("全套入口须启用测量等待和相机预览")
        return self.devices

    def create_controller(self, config, io, media, *, run_id):
        if config is not self.effective or io is not self.io or media is not self.media:
            raise AssertionError("总控须使用检查过的实际配置及同一IO/媒体")
        if run_id != self.run_id or not run_id:
            raise AssertionError("媒体与总控须共用同一次运行ID")
        self.event("controller")
        return self.controller

    def run(self):
        with patch.object(app, "preflight", side_effect=lambda c: self.event("preflight")), \
                patch.object(app, "RobotIO", side_effect=self.create_io), \
                patch.object(app, "connect_checked", side_effect=lambda io, config, **kw: io.connect(config)), \
                patch.object(app, "MediaService", side_effect=self.create_media), \
                patch.object(app, "check_devices", side_effect=self.check), \
                patch.object(app, "Controller", side_effect=self.create_controller), \
                patch.object(app.time, "sleep", side_effect=lambda seconds: self.event("sleep")), \
                contextlib.redirect_stdout(text_io.StringIO()):
            return app.run_robot(self.config)


class RunRobotStartupTests(unittest.TestCase):
    def assert_no_task_and_closed(self, harness):
        self.assertNotIn("controller", harness.events)
        self.assertNotIn("build_observation", harness.events)
        self.assertNotIn("tick", harness.events)
        self.assertEqual(harness.events[-3:], ["stop", "media_close", "io_close"])

    def test_check_failure_never_creates_controller_and_closes_in_order(self):
        harness = StartupHarness("check_devices")
        with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_STARTUP_FAILURE"):
            harness.run()
        self.assert_no_task_and_closed(harness)
        self.assertEqual(harness.events, ["preflight", "io_create", "media_create", "connect",
            "effective_config", "media_start", "check_devices", "stop", "media_close", "io_close"])
        self.assertEqual(harness.logged, [])

    def test_success_checks_effective_config_before_task_construction(self):
        harness = StartupHarness()
        result = harness.run()
        self.assertEqual(result, {"state": "FINISHED", "run_id": harness.run_id})
        self.assertEqual(harness.events, ["preflight", "io_create", "media_create", "connect",
            "effective_config", "media_start", "check_devices", "effective_config", "verified_event", "controller",
            "build_observation", "tick", "sleep", "report", "stop", "media_close", "io_close"])
        self.assertEqual(harness.logged, [{"event": "startup_devices_verified", "devices": harness.devices}])
        self.assertEqual(harness.effective.tof_mounts[2]["direction"], "FRONT")

    def test_connection_or_media_start_failure_cannot_enter_task(self):
        for stage in ("connect", "media_start"):
            harness = StartupHarness(stage)
            with self.subTest(stage=stage), self.assertRaisesRegex(RuntimeError, "SYNTHETIC_STARTUP_FAILURE"):
                harness.run()
            self.assert_no_task_and_closed(harness)
            self.assertNotIn("check_devices", harness.events)

    def test_failed_startup_record_still_cannot_construct_task(self):
        harness = StartupHarness("verified_event")
        with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_STARTUP_FAILURE"):
            harness.run()
        self.assertIn("check_devices", harness.events)
        self.assert_no_task_and_closed(harness)

    def test_keyboard_interrupt_during_check_stops_and_closes_without_task(self):
        harness = StartupHarness("check_devices", KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            harness.run()
        self.assert_no_task_and_closed(harness)


if __name__ == "__main__":
    unittest.main()
