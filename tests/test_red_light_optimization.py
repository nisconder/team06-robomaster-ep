"""第6项组员优化：多灯位置含糊时不能把旁边绿灯认作等待中的红灯。"""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from config import Config
from contracts import (BranchObs, EvidenceReceipt, Frame, GimbalPose, LineObs,
                       Meta, Observation, ObstacleObs, RunContext, Sample, Telemetry, ZERO)
from traffic_light import TrafficLight


class RedLightOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config(), traffic_mode="external", external_light_release="green")
        self.task = TrafficLight(self.config)
        self.ctx = RunContext("task6-test", 1, "06", frozenset(), frozenset(), {}, self.config)

    def scene(self, seq, lamps):
        image = np.zeros((240, 320, 3), np.uint8)
        for color, x in lamps:
            cv2.circle(image, (x, 80), 12,
                       (0, 0, 255) if color == "RED" else (0, 255, 0), -1)
        now = 1 + seq*.05
        image.setflags(write=False)
        frame = Frame(seq, now, image)
        detected = self.task.detect(frame)
        meta = Meta("local", now, seq, seq, None)
        telemetry = Telemetry({}, Sample((0., 0., 0.), now, True),
                              Sample((0., 0., 0.), now, True),
                              Sample(GimbalPose(0., -15.), now, True))
        return Observation(frame, LineObs(meta, True, 0., None), (), detected,
                           ObstacleObs(meta, False, 1.5, True, True),
                           BranchObs(meta, "", False, ()), telemetry, now)

    def test_green_between_two_previous_lights_does_not_inherit_either_id(self):
        old = self.scene(1, (("RED", 130), ("GREEN", 190)))
        current = self.scene(2, (("GREEN", 160),))
        self.assertEqual(len(current.lights), 1)
        self.assertNotIn(current.lights[0].track_id, {x.track_id for x in old.lights})

    def test_two_new_candidates_cannot_greedily_take_one_old_red_id(self):
        old = self.scene(1, (("RED", 160),))
        current = self.scene(2, (("GREEN", 145), ("RED", 175)))
        self.assertEqual(len(current.lights), 2)
        self.assertNotIn(old.lights[0].track_id, {x.track_id for x in current.lights})
        self.assertIsNotNone(self.task.current_stop_light(current))

    def test_small_motion_and_real_color_change_keep_id(self):
        old = self.scene(1, (("RED", 130), ("GREEN", 230)))
        current = self.scene(2, (("GREEN", 133), ("GREEN", 232)))
        self.assertEqual([x.track_id for x in old.lights], [x.track_id for x in current.lights])

    def test_new_left_green_cannot_steal_id_from_nearby_original_red(self):
        old = self.scene(1, (("RED", 160),))
        current = self.scene(2, (("GREEN", 130), ("RED", 165)))
        red = next(x for x in current.lights if x.color == "RED")
        green = next(x for x in current.lights if x.color == "GREEN")
        self.assertEqual(red.track_id, old.lights[0].track_id)
        self.assertNotEqual(green.track_id, old.lights[0].track_id)

    def test_other_external_red_blocks_release_until_fresh_green_sequence(self):
        for seq in range(1, 4):
            obs = self.scene(seq, (("RED", 130),))
            if seq == 1:
                self.task.start(obs, self.ctx, {"light_id": obs.lights[0].track_id})
            step = self.task.tick(obs, self.ctx, .05)
        req = step.evidence
        self.ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "SAVED", "test.png", None)
        for seq in range(4, 8):
            obs = self.scene(seq, (("GREEN", 130), ("RED", 230)))
            step = self.task.tick(obs, self.ctx, .05)
            self.assertEqual(step.reason, "OTHER_STOP_LIGHT")
            self.assertEqual(step.motion, ZERO)
        for seq in range(8, 11):
            step = self.task.tick(self.scene(seq, (("GREEN", 130),)), self.ctx, .05)
            self.assertEqual(step.reason, "OTHER_STOP_LIGHT")
        for seq in range(11, 14):
            step = self.task.tick(self.scene(seq, (("GREEN", 130), ("GREEN", 230))), self.ctx, .05)
            self.assertEqual(step.status, "SUCCEEDED" if seq == 13 else "RUNNING")

    def test_ambiguous_green_cannot_complete_real_wait_state(self):
        for seq in range(1, 4):
            obs = self.scene(seq, (("RED", 130), ("GREEN", 190)))
            if seq == 1:
                target = self.task.current_stop_light(obs)
                self.task.start(obs, self.ctx, {"light_id": target})
            step = self.task.tick(obs, self.ctx, .05)
        self.assertIsNotNone(step.evidence)
        req = step.evidence
        self.ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "SAVED", "test.png", None)
        for seq in range(4, 9):
            step = self.task.tick(self.scene(seq, (("GREEN", 160),)), self.ctx, .05)
            self.assertEqual(step.status, "RUNNING")
            self.assertEqual(step.reason, "TARGET_LOST")
            self.assertEqual(step.motion, ZERO)


if __name__ == "__main__":
    unittest.main()
