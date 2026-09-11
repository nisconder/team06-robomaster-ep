"""成员红灯优化回归：已见红灯的局部残片不能被当作撤灯。

真实运行本地 detect，输入为只读合成 BGR 帧；不代表实车遮挡识别准确率。
"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from config import Config
from contracts import EvidenceReceipt, ZERO
from traffic_light import TrafficLight
from test_traffic_obstacle import context, observation


def lamp_image(lamps=(), partial=(), squares=(), noise=()):
    """partial=(中心x, 被遮挡比例)；保留右侧红色残片，不另造检测结果。"""
    image = np.zeros((240, 320, 3), np.uint8)
    for color, x in lamps:
        cv2.circle(image, (x, 80), 12,
                   (0, 0, 255) if color == "RED" else (0, 255, 0), -1)
    for x, hidden_fraction in partial:
        cv2.circle(image, (x, 80), 12, (0, 0, 255), -1)
        cv2.rectangle(image, (x-12, 68),
                      (x-12+int(24*hidden_fraction), 92), (0, 0, 0), -1)
    for x in squares:
        cv2.rectangle(image, (x-12, 68), (x+12, 92), (0, 0, 255), -1)
    for x, y in noise:
        image[y, x] = (0, 0, 255)
    return image


class RedPartialVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.c = replace(Config(), traffic_mode="external", external_light_release="red_removed")
        self.task, self.ctx = TrafficLight(self.c), context(self.c)
        self.seq = 0

    def observe(self, image):
        self.seq += 1
        now = 1.0+self.seq*.125  # 二进制精确间隔，三帧跨度0.25s，避免浮点边界。
        image.setflags(write=False)
        obs = observation(self.seq, now, image=image)
        return replace(obs, lights=self.task.detect(obs.frame))

    def tick(self, image):
        obs = self.observe(image)
        step = self.task.tick(obs, self.ctx, .125)
        self.assertEqual(step.motion, ZERO)
        if step.evidence is not None:
            req = step.evidence
            self.ctx.receipts[req.request_id] = EvidenceReceipt(
                req.request_id, "SAVED", "synthetic-red.png", None)
        return obs, step

    def begin(self, lamps=(("RED", 130),)):
        obs = self.observe(lamp_image(lamps))
        target = self.task.current_stop_light(obs)
        self.assertIsNotNone(target)
        self.task.start(obs, self.ctx, {"light_id": target})
        step = self.task.tick(obs, self.ctx, .125)
        self.assertEqual(step.motion, ZERO)
        for _ in range(4):
            self.tick(lamp_image(lamps))
        self.assertTrue(self.task.red_saved)

    def expect_release(self, image_factory=lamp_image):
        for index in range(3):
            _, step = self.tick(image_factory())
            self.assertEqual(step.status, "SUCCEEDED" if index == 2 else "RUNNING")
        self.assertEqual(step.reason, "RED_REMOVED")

    def test_half_occluded_red_stays_stopped_despite_no_round_detection(self):
        self.begin()
        for _ in range(6):
            obs, step = self.tick(lamp_image(partial=((130, .5),)))
            self.assertEqual(obs.lights, ())
            self.assertEqual(step.status, "RUNNING")
            self.assertEqual(step.reason, "RED_PARTIALLY_VISIBLE")
            self.assertIsNone(step.evidence)

    def test_quarter_remaining_red_stays_stopped_despite_no_round_detection(self):
        self.begin()
        for _ in range(6):
            obs, step = self.tick(lamp_image(partial=((130, .75),)))
            self.assertEqual(obs.lights, ())
            self.assertEqual(step.status, "RUNNING")
            self.assertEqual(step.reason, "RED_PARTIALLY_VISIBLE")

    def test_residual_red_restarts_absence_confirmation_then_true_removal_releases(self):
        self.begin()
        self.assertEqual(self.tick(lamp_image())[1].status, "RUNNING")
        for _ in range(3):
            _, step = self.tick(lamp_image(partial=((130, .5),)))
            self.assertEqual(step.reason, "RED_PARTIALLY_VISIBLE")
        self.expect_release()

    def test_far_red_square_does_not_trigger_a_new_stop(self):
        obs = self.observe(lamp_image(squares=(260,)))
        self.assertEqual(obs.lights, ())
        self.assertIsNone(self.task.current_stop_light(obs))

    def test_far_red_square_does_not_hold_a_removed_light(self):
        self.begin()
        self.expect_release(lambda: lamp_image(squares=(260,)))

    def test_six_isolated_nearby_red_pixels_do_not_hold_a_removed_light(self):
        self.begin()
        points = ((121, 73), (126, 73), (131, 73), (121, 84), (126, 84), (131, 84))
        self.expect_release(lambda: lamp_image(noise=points))

    def test_partial_second_light_keeps_stop_after_first_light_is_removed(self):
        self.begin(lamps=(("RED", 110), ("RED", 230)))
        for _ in range(6):
            obs, step = self.tick(lamp_image(partial=((230, .5),)))
            self.assertEqual(obs.lights, ())
            self.assertEqual(step.status, "RUNNING")
            self.assertEqual(step.reason, "RED_PARTIALLY_VISIBLE")
        self.expect_release()

    def test_fixed_light_is_not_remembered_as_temporary_red_residue(self):
        self.task.set_fixed_branch_light_ids({"fixed:test"})
        # 在同帧中同时看见固定红灯和临时红灯；左侧固定灯由模板可靠确认。
        with patch.object(self.task._fixed_registry, "identify", return_value={0: "fixed:test"}):
            self.begin(lamps=(("RED", 60), ("RED", 190)))
        self.expect_release(lambda: lamp_image(partial=((60, .5),)))

    def test_one_hsv_conversion_per_new_frame_and_repeated_frame_is_cached(self):
        image = lamp_image(lamps=(("RED", 130), ("GREEN", 230)))
        original_convert = cv2.cvtColor
        with patch("traffic_light.cv2.cvtColor", wraps=original_convert) as convert:
            obs = self.observe(image)
            self.assertEqual(self.task.detect(obs.frame), obs.lights)
            self.assertEqual({item.color for item in obs.lights}, {"RED", "GREEN"})
            calls = [call for call in convert.call_args_list
                     if len(call.args) >= 2 and call.args[1] == cv2.COLOR_BGR2HSV]
            self.assertEqual(len(calls), 1)

    def test_full_and_partial_detection_do_not_modify_read_only_input(self):
        self.begin()
        for image in (lamp_image(lamps=(("RED", 130), ("GREEN", 230))),
                      lamp_image(partial=((130, .75),))):
            before = image.copy()
            self.tick(image)
            np.testing.assert_array_equal(image, before)
            self.assertFalse(image.flags.writeable)

    def test_legacy_green_mode_does_not_release_on_residual_disappearance(self):
        self.c = replace(self.c, external_light_release="green")
        self.task, self.ctx = TrafficLight(self.c), context(self.c)
        self.begin()
        for _ in range(3):
            _, step = self.tick(lamp_image(partial=((130, .5),)))
            self.assertEqual(step.status, "RUNNING")
            self.assertEqual(step.reason, "TARGET_LOST")
        for index in range(self.c.green_stable_frames):
            _, step = self.tick(lamp_image(lamps=(("GREEN", 130),)))
            self.assertEqual(step.status, "SUCCEEDED" if index == self.c.green_stable_frames-1
                             else "RUNNING")
        self.assertEqual(step.reason, "GREEN_CONFIRMED")

    def test_cancel_discards_old_light_region_before_next_stop(self):
        self.begin()
        self.task.cancel("new stop starts independently")
        self.begin(lamps=(("RED", 230),))
        # 上次红灯位置现为普通红方块，新一次停车不应继承旧位置记忆。
        self.expect_release(lambda: lamp_image(squares=(130,)))


if __name__ == "__main__":
    unittest.main()
