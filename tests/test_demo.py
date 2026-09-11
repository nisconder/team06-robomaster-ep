"""全程集成回归，唯一RobotIO为FakeRobotIO，不导入/连接SDK。"""
import dataclasses
import tempfile
import unittest
from pathlib import Path

from config import Config
from demo import run_demo


class DemoIntegrationTests(unittest.TestCase):
    def test_all_tasks_with_saved_images_and_confirmed_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            config = dataclasses.replace(Config(), output_dir=directory)
            report = run_demo(config)
            self.assertTrue(report["simulation"])
            self.assertEqual(report["state"], "FINISHED", report)
            self.assertEqual(report["completed_marker_ids"], [1, 2, 3, 4, 5])
            self.assertEqual(len(report["completed_fork_ids"]), 2)
            self.assertEqual(set(report["saved_kinds"]), {"marker", "red_stop", "green_go",
                "obstacle_pass", "broken_line_recovered", "branch_pass"})
            self.assertEqual(report["evidence_count"], 11)
            self.assertEqual(len(list(Path(directory).rglob("*.png"))), 11)
            self.assertTrue(all(value == 0 for value in report["final_motion"].values()))
            self.assertEqual(config.marker_source, "local")
            self.assertEqual(config.marker_verifier, "s1_grid")


if __name__ == "__main__":
    unittest.main()
