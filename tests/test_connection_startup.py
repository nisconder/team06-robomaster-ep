"""连接重试及离线诊断回归：只用传入 FakeIO，不连接硬件。"""
from dataclasses import replace
import io as text_io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from connection_startup import connect_checked
from contracts import Capabilities
from robot_io import RobotIOError


CAPABILITIES = Capabilities(True, (2,), False, False)


def diagnostic(reason=None, *, raw=None, dispatcher=True):
    return {"status": "FAILED" if reason else "PASSED", "reason": reason,
            "callback_count": 3, "raw": raw if raw is not None else [0, 0, 1800, 0],
            "raw_type": "list", "raw_length": 4, "age_s": .01,
            "feedback": {"distance": {"seq": 3, "valid": reason is None}},
            "sdk_status": {"dispatcher_alive": dispatcher}}


class FakeIO:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.stop_calls = 0
        self.connection_diagnostics = {}

    def connect(self, config):
        self.calls.append(config)
        outcome, self.connection_diagnostics = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def stop_all(self):
        self.stop_calls += 1


class ConnectionStartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.config = replace(Config(), hardware_profile="stock_ep", tof_mounts={},
                              tof_auto_front=True, tof_frequency_hz=20)
        self.sleeps = []
        self.output = text_io.StringIO()

    def run_checked(self, robot, **kwargs):
        with redirect_stdout(self.output), patch("socket.socket", side_effect=AssertionError("禁止联网")):
            return connect_checked(robot, kwargs.pop("config", self.config),
                                   report_dir=kwargs.pop("report_dir", self.directory),
                                   sleep=kwargs.pop("sleep", self.sleeps.append), **kwargs)

    def report(self):
        report = json.loads((self.directory / "latest.json").read_text(encoding="utf-8"))
        archive = [path for path in self.directory.glob("*.json") if path.name != "latest.json"]
        self.assertEqual(len(archive), 1)
        self.assertEqual(json.loads(archive[0].read_text(encoding="utf-8")), report)
        self.assertIn(str(archive[0].resolve()), self.output.getvalue())
        return report

    def test_first_success_returns_actual_capabilities_and_saves_diagnostics(self):
        raw = [0, 0, 1764, 65535]
        robot = FakeIO([(CAPABILITIES, diagnostic(raw=raw))])
        self.assertIs(self.run_checked(robot), CAPABILITIES)
        self.assertIs(robot.calls[0], self.config)
        self.assertEqual((robot.stop_calls, self.sleeps), (0, []))
        report = self.report()
        self.assertEqual(report["status"], "PASSED")
        self.assertEqual(len(report["attempts"]), 1)
        self.assertEqual(report["attempts"][0]["diagnostics"]["raw"], raw)

    def test_retry_only_changes_frequency_and_preserves_both_actual_attempts(self):
        first_raw = [65535, 65535, 0, 0]
        robot = FakeIO([(RobotIOError("AUTO_TOF_NO_VALID_CHANNEL"), diagnostic("AUTO_TOF_NO_VALID_CHANNEL", raw=first_raw)),
                        (CAPABILITIES, diagnostic(raw=[0, 0, 1800, 0]))])
        self.assertIs(self.run_checked(robot), CAPABILITIES)
        self.assertEqual([cfg.tof_frequency_hz for cfg in robot.calls], [20, 10])
        self.assertEqual(robot.calls[1], replace(self.config, tof_frequency_hz=10))
        self.assertEqual(self.config.tof_frequency_hz, 20)
        self.assertEqual(self.config.tof_mounts, {})
        self.assertEqual((robot.stop_calls, self.sleeps), (1, [.25]))
        report = self.report()
        self.assertEqual([item["status"] for item in report["attempts"]], ["FAILED", "PASSED"])
        self.assertEqual(report["attempts"][0]["diagnostics"]["raw"], first_raw)

    def test_two_failed_attempts_raise_original_second_error_and_include_summary(self):
        first, second = RobotIOError("AUTO_TOF_NOT_STABLE"), RobotIOError("AUTO_TOF_NO_VALID_CHANNEL")
        robot = FakeIO([(first, diagnostic(str(first))), (second, diagnostic(str(second), raw=[0, 0, 0, 0]))])
        with patch("connection_startup.concise_tof_summary", return_value="实际原始距离=[0,0,0,0]"):
            with self.assertRaises(RobotIOError) as caught:
                self.run_checked(robot)
        self.assertIs(caught.exception, second)
        self.assertEqual(len(robot.calls), 2)
        self.assertEqual(self.report()["status"], "FAILED")
        self.assertIn("AUTO_TOF_NO_VALID_CHANNEL；实际原始距离=[0,0,0,0]", self.output.getvalue())

    def test_noneligible_errors_profiles_mounts_and_dead_dispatcher_never_retry(self):
        cases = [(self.config, "AUTO_TOF_AMBIGUOUS_CHANNELS:0,1", True),
                 (self.config, "TOF_NO_VALID_MEASUREMENT", True),
                 (self.config, "CONNECT_FAILED", True),
                 (self.config, "AUTO_TOF_NO_VALID_CHANNEL", False),
                 (replace(self.config, hardware_profile="custom"), "AUTO_TOF_NO_VALID_CHANNEL", True),
                 (replace(self.config, tof_auto_front=False), "AUTO_TOF_NOT_STABLE", True),
                 (replace(self.config, tof_mounts={0: {"direction": "FRONT"}}), "AUTO_TOF_NO_VALID_CHANNEL", True)]
        for cfg, reason, alive in cases:
            with self.subTest(reason=reason, alive=alive, profile=cfg.hardware_profile, mounts=cfg.tof_mounts):
                exc = RobotIOError(reason)
                robot = FakeIO([(exc, diagnostic(reason, dispatcher=alive))])
                with self.assertRaises(RobotIOError) as caught:
                    self.run_checked(robot, config=cfg)
                self.assertIs(caught.exception, exc)
                self.assertEqual((len(robot.calls), robot.stop_calls), (1, 0))
        self.assertEqual(self.sleeps, [])

    def test_unknown_or_missing_dispatcher_status_does_not_forbid_one_retry(self):
        for status in ({"dispatcher_alive": None}, {}):
            with self.subTest(status=status):
                report = diagnostic("AUTO_TOF_NOT_STABLE")
                report["sdk_status"] = status
                robot = FakeIO([(RobotIOError("AUTO_TOF_NOT_STABLE"), report),
                                (CAPABILITIES, diagnostic())])
                self.assertIs(self.run_checked(robot), CAPABILITIES)
                self.assertEqual(len(robot.calls), 2)

    def test_unexpected_exceptions_and_user_interrupts_propagate_without_retry(self):
        for exc in (RuntimeError("unexpected"), KeyboardInterrupt(), SystemExit(2)):
            with self.subTest(exception=type(exc).__name__):
                robot = FakeIO([(exc, {})])
                with self.assertRaises(type(exc)) as caught:
                    self.run_checked(robot)
                self.assertIs(caught.exception, exc)
                self.assertEqual((len(robot.calls), robot.stop_calls), (1, 0))
        self.assertEqual(self.sleeps, [])

    def test_report_write_error_does_not_mask_success_or_original_failure(self):
        blocked = self.directory / "existing-file"
        blocked.write_text("keep", encoding="utf-8")
        robot = FakeIO([(CAPABILITIES, diagnostic())])
        self.assertIs(self.run_checked(robot, report_dir=blocked), CAPABILITIES)
        exc = RobotIOError("CONNECT_FAILED")
        robot = FakeIO([(exc, diagnostic(str(exc)))])
        with self.assertRaises(RobotIOError) as caught:
            self.run_checked(robot, report_dir=blocked)
        self.assertIs(caught.exception, exc)
        self.assertEqual(blocked.read_text(encoding="utf-8"), "keep")
        self.assertIn("启动诊断保存失败", self.output.getvalue())

    def test_first_failure_is_saved_and_stop_requested_before_retry_delay(self):
        first_report = diagnostic("AUTO_TOF_NOT_STABLE", raw=[900, 0, 0, 0])
        robot = FakeIO([(RobotIOError("AUTO_TOF_NOT_STABLE"), first_report),
                        (CAPABILITIES, diagnostic())])
        def inspect_between_attempts(delay):
            self.assertEqual(delay, .25)
            self.assertEqual(robot.stop_calls, 1)
            saved = json.loads((self.directory / "latest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["attempts"]), 1)
            first_report["raw"][0] = 12345
        self.run_checked(robot, sleep=inspect_between_attempts)
        self.assertEqual(self.report()["attempts"][0]["diagnostics"]["raw"], [900, 0, 0, 0])

    def test_default_report_location_uses_output_directory(self):
        cfg = replace(self.config, output_dir=str(self.directory / "runs"))
        robot = FakeIO([(CAPABILITIES, diagnostic())])
        with redirect_stdout(self.output):
            self.assertIs(connect_checked(robot, cfg, sleep=self.sleeps.append), CAPABILITIES)
        self.assertTrue((self.directory / "runs" / "startup_diagnostics" / "latest.json").is_file())


if __name__ == "__main__":
    unittest.main()
