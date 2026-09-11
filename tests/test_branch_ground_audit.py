"""真实像素算法的直线→宽Y岔路回归；不连接机器人，不伪造地面分类。"""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from branch_task import BranchTask
from config import Config
from contracts import Frame


def scene(seq, stamp, *, fork=False, block_right=False, cover_reference=False):
    image = np.full((240, 320, 3), 200, np.uint8)
    cv2.line(image, (160, 239), (160, 172), (255, 0, 0), 12)
    if fork:
        cv2.line(image, (160, 172), (72, 110), (255, 0, 0), 12)
        cv2.line(image, (160, 172), (248, 110), (255, 0, 0), 12)
    else:
        cv2.line(image, (160, 172), (160, 100), (255, 0, 0), 12)
    if block_right:
        cv2.rectangle(image, (220, 120), (280, 165), (20, 20, 20), -1)
    if cover_reference:
        cv2.rectangle(image, (25, 211), (294, 238), (0, 0, 0), -1)
    image.setflags(write=False)
    return Frame(seq, stamp, image)


def choose(task, detection):
    obs = SimpleNamespace(branch=detection, lights=(), now=detection.meta.received_at)
    ctx = SimpleNamespace(completed_fork_ids=frozenset())
    return task.choose(obs, ctx)


class BranchGroundAuditTests(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        # 所有测试只运行像素算法；意外建立网络连接立即失败。
        socket_guard = patch("socket.socket", side_effect=AssertionError("禁止连接硬件"))
        socket_guard.start()
        self.addCleanup(socket_guard.stop)

    def warmup(self, task):
        for seq in range(1, 4):
            self.assertFalse(task.detect(scene(seq, 10+seq*.05), (), None).visible)

    def test_straight_frames_prepare_wide_fork_and_choose_unblocked_side(self):
        task = BranchTask(self.config)
        self.warmup(task)
        frame = scene(4, 10.2, fork=True, block_right=True)
        before = frame.image.tobytes()
        detection = task.detect(frame, (), None)
        self.assertTrue(detection.visible)
        self.assertEqual([p.congested for p in detection.paths], [False, True])
        self.assertEqual(choose(task, detection), detection.paths[0].path_id)
        self.assertEqual(frame.image.tobytes(), before)
        self.assertFalse(frame.image.flags.writeable)

    def test_untrained_wide_fork_remains_unknown(self):
        task = BranchTask(self.config)
        detection = task.detect(scene(1, 10., fork=True, block_right=True), (), None)
        self.assertTrue(detection.visible)
        self.assertEqual([p.congested for p in detection.paths], [None, None])
        self.assertIsNone(choose(task, detection))

    def test_occluded_ground_reference_cannot_reuse_model_as_clear(self):
        task = BranchTask(self.config)
        self.warmup(task)
        detection = task.detect(scene(4, 10.2, fork=True, block_right=True,
                                      cover_reference=True), (), None)
        self.assertTrue(detection.visible)
        self.assertEqual([p.congested for p in detection.paths], [None, None])
        self.assertIsNone(choose(task, detection))

    def test_expired_ground_model_does_not_certify_a_later_fork(self):
        task = BranchTask(self.config)
        self.warmup(task)
        detection = task.detect(scene(4, 10.15+self.config.obstacle_timeout_s+.01,
                                      fork=True, block_right=True), (), None)
        self.assertTrue(detection.visible)
        self.assertEqual([p.congested for p in detection.paths], [None, None])
        self.assertIsNone(choose(task, detection))

    def test_two_clear_paths_are_still_ambiguous(self):
        task = BranchTask(self.config)
        self.warmup(task)
        detection = task.detect(scene(4, 10.2, fork=True), (), None)
        self.assertTrue(detection.visible)
        self.assertEqual([p.congested for p in detection.paths], [False, False])
        self.assertIsNone(choose(task, detection))

    def test_each_task_keeps_its_own_ground_learning(self):
        warmed, other = BranchTask(self.config), BranchTask(self.config)
        self.warmup(warmed)
        frame = scene(4, 10.2, fork=True, block_right=True)
        learned = warmed.detect(frame, (), None)
        unlearned = other.detect(frame, (), None)
        self.assertIsNotNone(choose(warmed, learned))
        self.assertEqual([p.congested for p in unlearned.paths], [None, None])
        self.assertIsNone(choose(other, unlearned))

    def test_explicit_congestion_hsv_keeps_its_existing_path(self):
        config = replace(self.config, branch_congestion_hsv=(((0, 0, 0), (179, 255, 50)),))
        task = BranchTask(config)
        with patch.object(task.ground, "clear", side_effect=AssertionError("显式HSV不使用地面模型")):
            self.warmup(task)
            detection = task.detect(scene(4, 10.2, fork=True, block_right=True), (), None)
        self.assertTrue(detection.visible)
        self.assertEqual([p.congested for p in detection.paths], [False, True])
        self.assertEqual(choose(task, detection), detection.paths[0].path_id)


if __name__ == "__main__":
    unittest.main()
