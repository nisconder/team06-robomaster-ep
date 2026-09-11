"""红灯与S1标签视觉冲突审计。

使用组员实际7x7模板文件渲染合成帧，调用真实标签/红灯检测器；并非实拍精度结论。
expectedFailure明确记录仍可复现的缺陷，修复后应移除标记并保留正常断言。
"""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from config import Config
from contracts import BranchObs, BranchPath, EvidenceReceipt, Frame, ZERO
from marker_task import FrameMarkerVerifier
from traffic_light import TrafficLight
from team_vision import vision_core as core
from test_traffic_obstacle import context, observation


def marker_scene(marker_id=1, *, lamp_x=None, half_covered=False, rotation=0, size=196):
    matrix = core.load_templates()[str(marker_id)]
    tag, _ = core.make_synthetic_tag(matrix[1:-1, 1:-1], size=size)
    image = np.full((480, 640, 3), 255, np.uint8)
    image[142:142+size, 222:222+size] = np.rot90(tag, rotation)
    if lamp_x is not None:
        cv2.circle(image, (lamp_x, 240), 18, (0, 0, 255), -1)
        if half_covered:
            # 白色遮挡物仅遮左半圆，不触及标签。
            cv2.rectangle(image, (lamp_x-19, 221), (lamp_x, 259), (255, 255, 255), -1)
    image.setflags(write=False)
    return image


class TrafficMarkerAuditTests(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.traffic = TrafficLight(self.config)
        self.marker = FrameMarkerVerifier(self.config)
        self.ctx = context(self.config)
        self.seq = 0

    def scene(self, *, lamp_x=None, half_covered=False):
        self.seq += 1
        obs = observation(self.seq, 1. + self.seq * .1,
                          image=marker_scene(lamp_x=lamp_x, half_covered=half_covered))
        return replace(obs, lights=self.traffic.detect(obs.frame), markers=self.marker.detect(obs.frame))

    def begin_and_save(self, lamp_x):
        for index in range(6):
            obs = self.scene(lamp_x=lamp_x)
            if index == 0:
                light_id = self.traffic.current_stop_light(obs)
                self.assertIsNotNone(light_id)
                self.traffic.start(obs, self.ctx, {"light_id": light_id})
            step = self.traffic.tick(obs, self.ctx, .1)
            self.assertEqual(step.motion, ZERO)
            if step.evidence is not None:
                request = step.evidence
                self.ctx.receipts[request.request_id] = EvidenceReceipt(
                    request.request_id, "SAVED", "synthetic-red.png", None)
        self.assertTrue(self.traffic.red_saved)

    def remove_until_release(self):
        reasons = []
        for _ in range(10):
            obs = self.scene()
            self.assertEqual([marker.marker_id for marker in obs.markers], [1])
            self.assertEqual(obs.lights, ())
            step = self.traffic.tick(obs, self.ctx, .1)
            self.assertEqual(step.motion, ZERO)
            reasons.append(step.reason)
            if step.status == "SUCCEEDED":
                break
        return step, reasons

    def test_clear_real_templates_are_markers_not_round_lights_at_all_rotations(self):
        for marker_id in range(1, 6):
            for rotation in range(4):
                self.seq += 1
                image = marker_scene(marker_id, rotation=rotation)
                before = image.tobytes()
                frame = Frame(self.seq, float(self.seq), image)
                with self.subTest(marker_id=marker_id, rotation=rotation):
                    self.assertEqual([m.marker_id for m in self.marker.detect(frame)], [marker_id])
                    self.assertEqual(self.traffic.detect(frame), ())
                    self.assertEqual(image.tobytes(), before)
                    self.assertFalse(image.flags.writeable)

    def test_full_clear_template_dictionary_does_not_trigger_red_at_three_sizes(self):
        templates = core.load_templates()
        self.assertTrue(templates, "实际模板字典不能为空，避免测试空跑")
        for marker_id in templates:
            for size in (70, 140, 196):
                for rotation in range(4):
                    self.seq += 1
                    frame = Frame(self.seq, float(self.seq),
                                  marker_scene(marker_id, rotation=rotation, size=size))
                    with self.subTest(marker_id=marker_id, size=size, rotation=rotation):
                        self.assertEqual(self.traffic.detect(frame), ())

    def test_separate_red_circle_is_detected_alongside_each_real_template(self):
        for marker_id in core.load_templates():
            for rotation in range(4):
                self.seq += 1
                frame = Frame(self.seq, float(self.seq),
                              marker_scene(marker_id, lamp_x=190, rotation=rotation))
                with self.subTest(marker_id=marker_id, rotation=rotation):
                    if marker_id in {"1", "2", "3", "4", "5"}:
                        self.assertEqual([m.marker_id for m in self.marker.detect(frame)], [int(marker_id)])
                    self.assertEqual([light.color for light in self.traffic.detect(frame)], ["RED"])

    @unittest.expectedFailure
    def test_red_circle_tangent_to_marker_is_still_detected(self):
        # 圆心204、半径18与标签左边222相切；圆的几乎全部外边界仍清楚可见。
        # 当前RETR_EXTERNAL将两者合并，再按整个大轮廓圆度过滤，导致漏检。
        image = marker_scene(lamp_x=204)
        frame = Frame(1, 1., image)
        self.assertTrue(any(light.color == "RED" for light in self.traffic.detect(frame)),
                        "相切红圆不能因连接到标签红边而被整个滤除")

    def test_removed_circle_beside_marker_releases_when_only_marker_red_border_remains(self):
        # 独立红圆x200可被正常检测；外扩watchbox额外包含x222起的标签红边。
        self.begin_and_save(lamp_x=200)
        step, reasons = self.remove_until_release()
        self.assertEqual(step.status, "SUCCEEDED", "红灯已移除，仅标签留下；观察结果=" + repr(reasons))
        self.assertEqual(step.reason, "RED_REMOVED")

    def test_removed_circle_farther_from_marker_releases(self):
        self.begin_and_save(lamp_x=190)
        step, reasons = self.remove_until_release()
        self.assertEqual(step.status, "SUCCEEDED", repr(reasons))
        self.assertEqual(step.reason, "RED_REMOVED")

    def test_half_occluded_circle_beside_marker_keeps_holding(self):
        self.begin_and_save(lamp_x=190)
        for _ in range(5):
            obs = self.scene(lamp_x=190, half_covered=True)
            self.assertEqual([marker.marker_id for marker in obs.markers], [1])
            step = self.traffic.tick(obs, self.ctx, .1)
            self.assertEqual(step.status, "RUNNING")
            self.assertEqual(step.motion, ZERO)
            self.assertIn(step.reason, {"WAIT_RED_REMOVAL", "RED_PARTIALLY_VISIBLE"})

    def test_default_without_fixed_templates_does_not_exempt_current_branch_red(self):
        self.assertEqual(self.config.fixed_light_template_dir, "")
        self.assertEqual(self.traffic.fixed_template_ids, frozenset())
        obs = self.scene(lamp_x=190)
        light_id = obs.lights[0].track_id
        path = BranchPath("fork:left", "LEFT", (190., 240.), light_id, False)
        obs = replace(obs, branch=BranchObs(obs.line.meta, "fork", True, (path,)))
        self.assertEqual(self.traffic.current_stop_light(obs), light_id)


if __name__ == "__main__":
    unittest.main()
