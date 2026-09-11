"""总入口直接运行的离线回归；所有测试均禁止连接实车。"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import main as app


class ClickEntryTests(unittest.TestCase):
    def setUp(self):
        original_cwd = Path.cwd()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(os.chdir, original_cwd)
        # Windows 临时目录可能含 HUANGS~1；统一实路径后再验证工作目录。
        root = Path(temporary.name).resolve()
        self.code_dir = root / "最新代码"
        self.caller_dir = root / "启动目录"
        self.code_dir.mkdir()
        self.caller_dir.mkdir()
        os.chdir(self.caller_dir)
        file_patch = patch.object(app, "__file__", str(self.code_dir / "main.py"))
        file_patch.start()
        self.addCleanup(file_patch.stop)

    def invoke(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return app.main(argv)

    def write_config(self, path, **values):
        path.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
        return path.read_bytes()

    def test_first_run_creates_config_and_dispatches_hardware_check(self):
        with patch.object(app, "run_robot", return_value={"state": "FINISHED"}) as run_robot:
            self.assertEqual(self.invoke([]), 0)
        run_robot.assert_called_once()
        path = self.code_dir / "course.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(config["team_id"], "06")
        self.assertFalse(config["axes_verified"])
        self.assertFalse(config["course_calibrated"])
        self.assertFalse(config["finish_rule_confirmed"])
        self.assertFalse((self.caller_dir / "course.json").exists())

    def test_existing_config_is_preserved_and_dispatch_uses_code_directory(self):
        path = self.code_dir / "course.json"
        original = self.write_config(path, team_id="06", output_dir="现场记录")
        seen = []

        def run(config):
            seen.append((config, Path.cwd()))
            return {"state": "FINISHED"}

        with patch.object(app, "run_robot", side_effect=run) as run_robot:
            self.assertEqual(self.invoke([]), 0)
        run_robot.assert_called_once()
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(seen[0][0].output_dir, "现场记录")
        self.assertEqual(seen[0][1], self.code_dir)

    def test_uncalibrated_config_fails_before_robot_is_created(self):
        path = self.code_dir / "course.json"
        original = self.write_config(path, team_id="06", hardware_profile="custom", axes_verified=False)
        with patch.object(app, "RobotIO", side_effect=AssertionError("测试禁止创建实车IO")) as robot_io:
            with self.assertRaisesRegex(ValueError, "实车配置尚未完整"):
                self.invoke([])
        robot_io.assert_not_called()
        self.assertEqual(path.read_bytes(), original)

    def test_relative_config_without_mode_resolves_from_callers_directory(self):
        path = self.caller_dir / "现场.json"
        original = self.write_config(path, team_id="12")
        seen = []

        def run(config):
            seen.append((config.team_id, Path.cwd()))
            return {"state": "ERROR", "reason": "FAKE_TEST_FAILURE"}

        with patch.object(app, "run_robot", side_effect=run):
            self.assertEqual(self.invoke(["--config", "现场.json"]), 1)
        self.assertEqual(seen, [("12", self.code_dir)])
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse((self.code_dir / "course.json").exists())

    def test_explicit_check_does_not_run_robot_or_change_cwd(self):
        self.write_config(self.caller_dir / "check.json", team_id="06")
        with patch.object(app, "preflight") as preflight, \
                patch.object(app, "run_robot") as run_robot:
            self.assertEqual(self.invoke(["--config", "check.json", "--check"]), 0)
        preflight.assert_called_once()
        run_robot.assert_not_called()
        self.assertEqual(Path.cwd(), self.caller_dir)
        self.assertFalse((self.code_dir / "course.json").exists())

    def test_explicit_demo_does_not_run_robot_or_change_cwd(self):
        with patch("demo.run_demo", return_value={"state": "FINISHED"}) as run_demo, \
                patch.object(app, "run_robot") as run_robot:
            self.assertEqual(self.invoke(["--demo"]), 0)
        run_demo.assert_called_once()
        run_robot.assert_not_called()
        self.assertEqual(Path.cwd(), self.caller_dir)
        self.assertFalse((self.code_dir / "course.json").exists())

    def test_explicit_robot_retains_callers_config_and_working_directory(self):
        self.write_config(self.caller_dir / "drive.json", team_id="08")
        seen = []

        def run(config):
            seen.append((config.team_id, Path.cwd()))
            return {"state": "FINISHED"}

        with patch.object(app, "run_robot", side_effect=run):
            self.assertEqual(self.invoke(["--config", "drive.json", "--robot"]), 0)
        self.assertEqual(seen, [("08", self.caller_dir)])
        self.assertFalse((self.code_dir / "course.json").exists())

    def test_explicit_write_config_retains_output_location_without_running(self):
        with patch.object(app, "run_robot") as run_robot:
            self.assertEqual(self.invoke(["--write-config", "example.json"]), 0)
        run_robot.assert_not_called()
        self.assertTrue((self.caller_dir / "example.json").exists())
        self.assertFalse((self.code_dir / "example.json").exists())


if __name__ == "__main__":
    unittest.main()
