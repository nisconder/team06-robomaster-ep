"""全套入口等待接线验证：仅假对象，禁止网络或窗口。"""
import unittest
from unittest.mock import patch

from contracts import Capabilities
import test_connection_startup as connection_cases
import test_run_robot_startup as startup_cases


class TaskConnectionEntryTests(unittest.TestCase):
    setUp = connection_cases.ConnectionStartupTests.setUp
    run_checked = connection_cases.ConnectionStartupTests.run_checked
    report = connection_cases.ConnectionStartupTests.report

    def test_task_connection_pending_is_saved_as_waiting_not_passed(self):
        robot = connection_cases.FakeIO([])
        robot.awaiting_tof_measurement = True
        report = connection_cases.diagnostic("CONNECTED_WAITING_TOF", raw=[65534, 0, 0, 0])
        report["status"] = "NO_VALUE_IN_RANGE"
        def connect_for_task(config):
            robot.calls.append(config)
            robot.connection_diagnostics = report
            return Capabilities(True, (), False, False)
        robot.connect_for_task = connect_for_task
        result = self.run_checked(robot, wait_for_measurement=True)
        self.assertEqual(result.tof_channels, ())
        self.assertEqual(self.report()["status"], "WAITING_TOF")
        self.assertEqual(self.report()["attempts"][0]["status"], "WAITING_TOF")
        self.assertEqual(len(robot.calls), 1)
        self.assertEqual(self.sleeps, [])
        self.assertIn("开启相机", self.output.getvalue())
        self.assertNotIn("白纸板", self.output.getvalue())

    def test_ready_task_connection_can_use_the_same_entry(self):
        robot = connection_cases.FakeIO([])
        robot.awaiting_tof_measurement = False
        def connect_for_task(config):
            robot.connection_diagnostics = connection_cases.diagnostic()
            return Capabilities(True, (2,), False, False)
        robot.connect_for_task = connect_for_task
        result = self.run_checked(robot, wait_for_measurement=True)
        self.assertEqual(result.tof_channels, (2,))
        self.assertEqual(self.report()["status"], "PASSED")

    def test_strict_caller_does_not_accidentally_enable_wait_mode(self):
        robot = connection_cases.FakeIO([(Capabilities(True, (2,), False, False), connection_cases.diagnostic())])
        with patch.object(robot, "connect_for_task", create=True,
                          side_effect=AssertionError("严格调用不得启用等待")):
            self.run_checked(robot)
        self.assertEqual(len(robot.calls), 1)


class TaskWaitMainTests(unittest.TestCase):
    def test_controller_receives_channel_confirmed_after_camera_start(self):
        harness = startup_cases.StartupHarness()
        final_config = harness.effective
        harness.effective = harness.config  # 连接完成时仍无确认的ToF通道。
        def wait_check(io, media, config, *, wait_for_tof, preview):
            self.assertTrue(wait_for_tof and preview)
            self.assertIs(config, harness.config)
            self.assertIn("media_start", harness.events)
            self.assertNotIn("controller", harness.events)
            self.assertFalse(config.tof_mounts)
            harness.event("check_devices")
            harness.effective = final_config  # 等待期内真实注册结果的显式模拟。
            return harness.devices
        harness.check = wait_check
        result = harness.run()
        self.assertEqual(result["state"], "FINISHED")
        self.assertFalse(harness.config.tof_mounts)
        self.assertEqual(harness.effective.tof_mounts[2]["direction"], "FRONT")


if __name__ == "__main__":
    unittest.main()
