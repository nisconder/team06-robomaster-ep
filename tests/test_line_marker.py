"""成员2/3/4的可重复离线测试：合成像素/真实当帧匹配，不连接机器人。

合成模板只用于算法测试，不是课程标签，也不可作为实车模板交付。
运行：python -m unittest discover -s tests -v
"""
import dataclasses
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from config import Config
from contracts import (BBox, BranchObs, EvidenceReceipt, Frame, GimbalPose, LineObs,
                       MarkerObs, Meta, Observation, ObstacleObs, RunContext, Sample,
                       Telemetry, ZERO)
from gimbal_control import GimbalController
from line_follow import LineFollower
from line_recovery import LineRecovery
from marker_task import FrameMarkerVerifier, MarkerTask


def context(config, receipts=None, completed=frozenset()):
    return RunContext("test-run", 1, "06", completed, frozenset(), receipts or {}, config)


def observation(frame_id=1, now=1.0, image=None, error=0.0, markers=(), front=1.0,
                velocity=(0.0, 0.0, 0.0), velocity_stamp=None, gimbal=GimbalPose(0.0, 0.0)):
    if image is None:
        image = np.zeros((480, 640, 3), np.uint8)
    image = image.copy()
    image.setflags(write=False)
    frame = Frame(frame_id, now, image)
    meta = Meta("local", now, frame_id, frame_id, None)
    telemetry = Telemetry({}, Sample((0.0, 0.0, 0.0), now, True),
                          Sample(velocity, now if velocity_stamp is None else velocity_stamp, True),
                          Sample(gimbal, now, True))
    line = LineObs(meta, error is not None, error, None)
    return Observation(frame, line, markers, (),
        ObstacleObs(meta, False if front is not None else None, front, None, None),
        BranchObs(meta, "", False, ()), telemetry, now)


def synthetic_template():
    rng = np.random.default_rng(8125)
    small = rng.integers(0, 2, (32, 32), dtype=np.uint8) * 255
    template = cv2.resize(small, (192, 192), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(template, (0, 0), (191, 191), 0, 8)
    cv2.putText(template, "1", (70, 128), cv2.FONT_HERSHEY_SIMPLEX, 2, 127, 5)
    return template


class LineTests(unittest.TestCase):
    def test_local_line_right_error_and_no_image_mutation(self):
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.line(image, (400, 479), (400, 250), (255, 0, 0), 18)
        obs = observation(image=image)
        before = obs.frame.image.copy()
        follower = LineFollower(Config())
        line = follower.detect(obs.frame, Sample(None, 0.0, False))
        self.assertTrue(line.visible)
        self.assertAlmostEqual(line.error_x, .25, places=2)
        self.assertEqual(line.meta.frame_id, 1)
        self.assertTrue(np.array_equal(obs.frame.image, before))
        step = follower.tick(dataclasses.replace(obs, line=line), context(Config()), .05)
        self.assertGreater(step.motion.forward_mps, 0)
        self.assertGreater(step.motion.yaw_right_dps, 0)
        self.assertEqual(step.motion.pan_right_dps, 0)

    def test_invisible_and_stale_stop(self):
        cfg = Config()
        follower = LineFollower(cfg)
        obs = observation(error=None)
        line = follower.detect(obs.frame, Sample(None, 0.0, False))
        self.assertFalse(line.visible)
        self.assertIsNone(line.error_x)
        step = follower.tick(dataclasses.replace(obs, line=line), context(cfg), .3)
        self.assertEqual(step.reason, "LINE_LOST")
        self.assertEqual(step.motion, ZERO)
        stale = dataclasses.replace(obs, now=2.0)
        self.assertEqual(follower.tick(stale, context(cfg), .05).reason, "STALE_INPUT")

    def test_sdk_single_source_metadata_and_center_geometry(self):
        cfg = dataclasses.replace(Config(), line_source="sdk")
        follower = LineFollower(cfg)
        obs = observation()
        sample = Sample({"seq": 18, "data": (1, (.7, .85, 12, 2), (.6, .62, 12, 2))}, 1.0, True)
        result = follower.detect(obs.frame, sample)
        self.assertAlmostEqual(result.error_x, .4)
        self.assertIsNone(result.meta.frame_id)
        self.assertIsNone(result.meta.confidence)
        self.assertEqual(result.meta.seq, 18)
        self.assertEqual(follower.detect(obs.frame, sample).meta.seq, 18)
        # SDK空时不使用画面中恰好出现的蓝线。
        self.assertFalse(follower.detect(obs.frame, Sample(None, 1.0, False)).visible)


class RecoveryTests(unittest.TestCase):
    def test_same_observation_does_not_stabilize_and_cause_controls_evidence(self):
        cfg = Config()
        ctx = context(cfg)
        for cause in ("BROKEN_LINE", "REACQUIRE"):
            task = LineRecovery(cfg)
            obs = observation()
            task.start(obs, ctx, {"cause": cause, "last_error_x": 0.1})
            for _ in range(5):
                self.assertEqual(task.tick(obs, ctx, .02).status, "RUNNING")
            self.assertEqual(task.tick(observation(2, 1.05), ctx, .05).status, "RUNNING")
            result = task.tick(observation(3, 1.1), ctx, .05)
            self.assertEqual(result.status, "SUCCEEDED")
            self.assertEqual(result.motion, ZERO)
            self.assertEqual(result.evidence is not None, cause == "BROKEN_LINE")
            if result.evidence:
                self.assertEqual(result.evidence.kind, "broken_line_recovered")

    def test_unknown_front_and_missing_direction_never_move(self):
        cfg = Config()
        ctx = context(cfg)
        for last_error, front in ((.2, None), (None, 1.0)):
            task = LineRecovery(cfg)
            task.start(observation(error=None), ctx,
                       {"cause": "BROKEN_LINE", "last_error_x": last_error})
            for i in range(20):
                obs = observation(i+1, 1+i*.1, error=None, front=front)
                self.assertEqual(task.tick(obs, ctx, .1).motion, ZERO)

    def test_pause_freezes_timer_and_resume_replans(self):
        cfg = dataclasses.replace(Config(), recovery_timeout_s=1.0)
        task = LineRecovery(cfg)
        ctx = context(cfg)
        obs = observation(error=None)
        task.start(obs, ctx, {"cause": "BROKEN_LINE", "last_error_x": .2})
        task.tick(obs, ctx, .1)
        task.pause(1.1)
        self.assertEqual(task.tick(obs, ctx, 100).reason, "PAUSED")
        task.resume(observation(2, 101, error=None), 101)
        self.assertEqual(task.tick(observation(3, 101.1, error=None), ctx, 100).status, "RUNNING")

    def test_unknown_goal_keys_and_terminal_zero(self):
        cfg = Config()
        task = LineRecovery(cfg)
        obs, ctx = observation(), context(cfg)
        task.start(obs, ctx, {"cause": "REACQUIRE", "last_error_x": 0, "speed": 1})
        step = task.tick(obs, ctx, .05)
        self.assertEqual((step.status, step.reason, step.motion), ("FAILED", "BAD_INPUT", ZERO))


class MarkerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        template = synthetic_template()
        encoded = cv2.imencode(".png", template)[1]
        encoded.tofile(str(Path(self.directory.name) / "1.png"))
        self.image = np.full((480, 640, 3), 220, np.uint8)
        self.image[144:336, 224:416] = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
        # 本组专测旧 ORB 图片模板与异步 SDK 候选，不能依赖实车默认后端。
        self.cfg = dataclasses.replace(Config(), marker_verifier="template", marker_source="sdk",
            marker_template_dir=self.directory.name,
            marker_stable_frames=2, marker_stop_stable_frames=2,
            pose_stable_frames=2, drive_tilt_up_deg=0.0)
        self.clock = [1.0]
        self.task = MarkerTask(self.cfg, GimbalController(self.cfg, clock=lambda: self.clock[0]))

    def tearDown(self):
        self.directory.cleanup()

    def marked(self, frame_id=1, now=1.0, bbox=BBox(224, 144, 416, 336), **kwargs):
        meta = Meta("sdk", now, None, frame_id, None)
        return observation(frame_id, now, self.image, markers=(MarkerObs(meta, 1, bbox),), **kwargs)

    def test_real_frame_verification_not_async_sdk_proof(self):
        verifier = FrameMarkerVerifier(self.cfg)
        obs = self.marked()
        result = verifier.detect(obs.frame)
        self.assertEqual([m.marker_id for m in result], [1])
        self.assertEqual(result[0].meta.source, "local")
        self.assertEqual(result[0].meta.frame_id, obs.frame.frame_id)
        # 同一个SDK结果不应让没有标记的原图通过验证。
        empty = observation(2, 1.1)
        self.assertEqual(verifier.detect(empty.frame), ())

    def test_sdk_parsing_and_strict_selection_threshold_dedup(self):
        obs = self.marked()
        sample = Sample({"seq": 77, "data": ((.5, .5, .3, .4, "1"),
                          (.5, .5, .3, .4, "person"), (.5, .5, .3, .4, "1.2"))}, 1.0, True)
        markers = self.task.detect(obs.frame, sample)
        self.assertEqual(len(markers), 1)
        self.assertEqual(markers[0].meta.seq, 77)
        self.assertIsNone(markers[0].meta.frame_id)
        self.assertAlmostEqual(markers[0].bbox.x1, 224)
        self.assertEqual(self.task.select(obs, context(self.cfg)), 1)
        self.assertIsNone(self.task.select(obs, context(self.cfg, completed=frozenset({1}))))
        meta = obs.markers[0].meta
        too_small = MarkerObs(meta, 2, BBox(100, 100, 228, 228))
        ignored = MarkerObs(meta, 6, BBox(100, 100, 400, 400))
        self.assertIsNone(self.task.select(dataclasses.replace(obs, markers=(too_small, ignored)), context(self.cfg)))

    def test_full_order_save_receipt_then_restore_and_zero_terminal(self):
        ctx = context(self.cfg)
        obs = self.marked()
        self.task.start(obs, ctx, {"marker_id": 1})
        request = None
        for i in range(1, 12):
            now = 1+i*.05
            self.clock[0] = now
            step = self.task.tick(self.marked(i, now), ctx, .05)
            self.assertEqual((step.motion.forward_mps, step.motion.right_mps, step.motion.yaw_right_dps), (0, 0, 0))
            self.assertEqual(step.status, "RUNNING")
            if step.evidence:
                request = step.evidence
                break
        self.assertIsNotNone(request)
        self.assertTrue(request.proof.verified_on_frame)
        self.assertEqual(request.proof.frame_id, request.frame.frame_id)
        self.assertEqual(request.text, "Team 06 detects a marker with ID of 1")
        # 保存回执到来前不能成功；任务不能自己修改共享去重集合。
        self.assertEqual(self.task.tick(self.marked(20, 2.0), ctx, .05).reason, "WAITING_SAVE")
        self.assertEqual(ctx.completed_marker_ids, frozenset())
        ctx = context(self.cfg, {request.request_id: EvidenceReceipt(request.request_id, "SAVED", "image.png", None)})
        self.clock[0] = 2.05
        self.assertEqual(self.task.tick(self.marked(21, 2.05), ctx, .05).reason, "SAVE_CONFIRMED")
        self.clock[0] = 2.10
        self.assertEqual(self.task.tick(self.marked(22, 2.1), ctx, .05).status, "RUNNING")
        self.clock[0] = 2.15
        terminal = self.task.tick(self.marked(23, 2.15), ctx, .05)
        self.assertEqual((terminal.status, terminal.motion), ("SUCCEEDED", ZERO))

    def test_duplicate_velocity_sample_does_not_complete_stop(self):
        ctx = context(self.cfg)
        obs = self.marked(1, 1.0, velocity_stamp=1.0)
        self.task.start(obs, ctx, {"marker_id": 1})
        for i in range(5):
            step = self.task.tick(self.marked(i+1, 1+i*.01, velocity_stamp=1.0), ctx, .01)
            self.assertEqual(step.reason, "STOP_STABILIZING")

    def test_missing_template_is_unsupported_and_goal_fixed(self):
        cfg = dataclasses.replace(self.cfg, marker_verifier="template", marker_source="sdk",
                                  marker_template_dir="")
        task = MarkerTask(cfg)
        obs, ctx = self.marked(), context(cfg)
        task.start(obs, ctx, {"marker_id": 1})
        result = task.tick(obs, ctx, .05)
        self.assertEqual((result.status, result.reason, result.motion), ("FAILED", "UNSUPPORTED", ZERO))
        task.start(obs, ctx, {"marker_id": 1, "unchecked_proof": True})
        self.assertEqual(task.tick(obs, ctx, .05).reason, "BAD_INPUT")

    def test_save_failure_has_finite_retry_with_new_request_id(self):
        ctx = context(self.cfg)
        self.task.start(self.marked(), ctx, {"marker_id": 1})
        requests = []
        for index in range(1, 40):
            now = 1+index*.05
            self.clock[0] = now
            step = self.task.tick(self.marked(index, now), ctx, .05)
            if step.evidence:
                requests.append(step.evidence)
                receipt = EvidenceReceipt(step.evidence.request_id, "FAILED", None, "DISK_FULL")
                ctx = context(self.cfg, dict(ctx.receipts, **{receipt.request_id: receipt}))
            if step.status == "FAILED":
                self.assertEqual((step.reason, step.motion), ("SAVE_FAILED", ZERO))
                break
        else:
            self.fail("保存失败必须在有限重试后终止")
        self.assertEqual(len(requests), 2)
        self.assertNotEqual(requests[0].request_id, requests[1].request_id)
        self.assertNotEqual(requests[0].frame.frame_id, requests[1].frame.frame_id)
        self.assertEqual(ctx.completed_marker_ids, frozenset())

    def test_unreachable_gimbal_limit_fails_without_chassis_motion(self):
        ctx = context(self.cfg)
        kwargs = dict(bbox=BBox(360, 144, 552, 336),
                      gimbal=GimbalPose(self.cfg.gimbal_pan_max_deg, 0.0))
        self.task.start(self.marked(**kwargs), ctx, {"marker_id": 1})
        result = None
        for index in range(1, 5):
            now = 1+index*.05
            self.clock[0] = now
            result = self.task.tick(self.marked(index, now, **kwargs), ctx, .05)
            self.assertEqual(result.motion, ZERO)
            if result.status == "FAILED":
                break
        self.assertEqual((result.status, result.reason), ("FAILED", "ALIGN_UNREACHABLE"))


if __name__ == "__main__":
    unittest.main()
