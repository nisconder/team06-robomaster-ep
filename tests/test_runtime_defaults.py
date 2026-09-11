"""修复默认配置全局阻断：只用合成画面与模拟测距，不连接设备。"""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from config import Config, load_config, preflight
from contracts import Frame, Sample, Telemetry
from branch_task import BranchTask
from ground_vision import GroundVision
from obstacle_task import ObstacleTask


def floor(fork=False, block=None):
    image = np.full((240, 320, 3), 200, np.uint8)
    cv2.line(image, (160, 239), (160, 172), (255, 0, 0), 12)
    if fork:
        cv2.line(image, (160, 172), (72, 110), (255, 0, 0), 12)
        cv2.line(image, (160, 172), (248, 110), (255, 0, 0), 12)
    else:
        cv2.line(image, (160, 172), (160, 100), (255, 0, 0), 12)
    if block:
        cv2.rectangle(image, block[:2], block[2:], (20, 20, 20), -1)
    image.setflags(write=False)
    return Frame(1, 10., image)


class RuntimeDefaultsTests(unittest.TestCase):
    def test_default_passes_software_check_without_marking_calibration_true(self):
        config = Config()
        preflight(config)
        for name in ("axes_verified", "course_calibrated", "branch_layout_calibrated",
                     "branch_congestion_calibrated", "obstacle_image_calibrated", "finish_rule_confirmed"):
            self.assertFalse(getattr(config, name))
        self.assertEqual(config.tof_mounts, {})

    def test_old_generated_empty_template_config_migrates_without_rewriting_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"course.json"
            path.write_text(json.dumps({"marker_source": "sdk", "marker_verifier": "template",
                                        "marker_template_dir": "", "tof_mounts": {}}))
            before = path.read_bytes()
            config = load_config(path)
            preflight(config)
            self.assertEqual((config.marker_source, config.marker_verifier), ("local", "s1_grid"))
            self.assertEqual(path.read_bytes(), before)

    def test_explicit_image_template_path_is_not_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"custom.json"
            path.write_text(json.dumps({"marker_source": "sdk", "marker_verifier": "template",
                                        "marker_template_dir": "my_photos"}))
            config = load_config(path)
            self.assertEqual((config.marker_source, config.marker_verifier), ("sdk", "template"))

    def test_ground_without_blue_reference_is_unknown(self):
        vision = GroundVision(Config())
        for seq, color in enumerate(((0, 0, 0), (200, 200, 200), (0, 0, 255)), 1):
            frame = Frame(seq, float(seq), np.full((240, 320, 3), color, np.uint8))
            self.assertIsNone(vision.clear(frame, (.05, .65, .30, .98)))

    def test_ground_learns_from_current_frame_and_preserves_it(self):
        frame = floor()
        before = frame.image.tobytes()
        vision = GroundVision(Config())
        self.assertIs(vision.clear(frame, (.05, .65, .30, .98)), True)
        self.assertEqual(frame.image.tobytes(), before)
        changed = replace(floor(block=(16, 155, 95, 235)), frame_id=2, received_at=10.05)
        self.assertIs(vision.clear(changed, (.05, .65, .30, .98)), False)

    def test_obstacle_retains_real_tof_and_can_use_uncalibrated_ground(self):
        config = replace(Config(), tof_mounts={2: {"direction": "FRONT", "scale_to_m": .001,
                                                   "min_m": .05, "max_m": 10.}})
        invalid = Sample(None, 0, False)
        tel = Telemetry({2: Sample(.28, 10., True)}, invalid, invalid, invalid)
        with patch("obstacle_task.time.monotonic", return_value=10.):
            found = ObstacleTask(config).detect(floor(), tel)
        self.assertEqual(found.front_m, .28)
        self.assertIs(found.ahead, True)
        self.assertIs(found.left_clear, True)
        self.assertIs(found.right_clear, True)

    def test_fork_geometry_detects_without_a_preknown_layout_flag(self):
        frame = floor(fork=True)
        task = BranchTask(Config())
        found = task.detect(frame, (), None)
        self.assertTrue(found.visible)
        self.assertEqual([path.side for path in found.paths], ["LEFT", "RIGHT"])


if __name__ == "__main__":
    unittest.main()
