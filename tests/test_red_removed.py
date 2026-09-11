"""第6项今年规则回归：临时红灯拿走后恢复；合成输入不代表实车验证。"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from config import Config, validate_config
from contracts import EvidenceReceipt, GimbalPose, Motion, Sample, ZERO
from main import Controller
from robot_io import FakeRobotIO
from traffic_light import TrafficLight
from test_controller import MemoryMedia, TaskProbe
from test_traffic_obstacle import context, observation


def scene(task, seq, now, lamps=(), *, pan=0.0, velocity=(0.0, 0.0, 0.0),
          detect=True, frame_time=None):
    """通过真实 detect 产生整帧结果；空元组确实表示本帧处理成功且无圆灯。"""
    image = np.zeros((240, 320, 3), np.uint8)
    for color, x in lamps:
        cv2.circle(image, (x, 80), 12,
                   (0, 0, 255) if color == "RED" else (0, 255, 0), -1)
    image.setflags(write=False)
    obs = observation(seq, now, image=image)
    if frame_time is not None:
        obs = replace(obs, frame=replace(obs.frame, received_at=frame_time))
    obs = replace(obs, telemetry=replace(obs.telemetry,
        velocity=Sample(velocity, now, True),
        gimbal=Sample(GimbalPose(pan, -15.0), now, True)))
    return replace(obs, lights=task.detect(obs.frame) if detect else ())


class RedRemovedTests(unittest.TestCase):
    def setUp(self):
        self.c = replace(Config(), traffic_mode="external")
        self.task, self.ctx = TrafficLight(self.c), context(self.c)

    def begin(self, *, save=False, pan=0.0):
        last = scene(self.task, 1, 1.0, (("RED", 130),), pan=pan)
        self.task.start(last, self.ctx, {"light_id": last.lights[0].track_id})
        steps = [self.task.tick(last, self.ctx, .1)]
        if save:
            if steps[0].evidence is not None:
                req = steps[0].evidence
                self.ctx.receipts[req.request_id] = EvidenceReceipt(
                    req.request_id, "SAVED", "synthetic-red.png", None)
            for seq in range(2, 7):
                last = scene(self.task, seq, 1.0+(seq-1)*.1, (("RED", 130),), pan=pan)
                step = self.task.tick(last, self.ctx, .1)
                steps.append(step)
                if step.evidence is not None:
                    req = step.evidence
                    self.ctx.receipts[req.request_id] = EvidenceReceipt(
                        req.request_id, "SAVED", "synthetic-red.png", None)
            self.assertTrue(any(s.evidence is not None for s in steps))
        return last

    def clear_until_release(self, *, seq=20, now=3.0, pan=0.0):
        for index in range(12):
            obs = scene(self.task, seq+index, now+index*.1, pan=pan)
            step = self.task.tick(obs, self.ctx, .1)
            self.assertEqual(step.motion, ZERO)
            if step.status == "SUCCEEDED":
                self.assertEqual(step.reason, "RED_REMOVED")
                return step
        self.fail("连续有效无红帧、已停稳且视角未变，应允许恢复")

    def test_default_release_mode_is_red_removed_and_can_be_switched_back(self):
        self.assertEqual(self.c.external_light_release, "red_removed")
        self.assertEqual(self.c.red_absent_stable_frames, 3)
        self.assertAlmostEqual(self.c.red_absent_min_s, .2)
        validate_config(replace(self.c, external_light_release="green"))
        for name, value in (("external_light_release", "anything"),
                            ("red_absent_stable_frames", 0), ("red_absent_min_s", 0)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_config(replace(self.c, **{name: value}))

    def test_early_removal_can_release_without_fabricating_red_stop_photo(self):
        self.begin()
        self.assertFalse(self.task.red_saved)
        step = self.clear_until_release(seq=2, now=1.1)
        self.assertIsNone(step.evidence)
        self.assertIsNone(self.task.request)
        self.assertFalse(self.task.red_saved)

    def test_saved_stop_photo_then_remove_red_releases_without_green(self):
        self.begin(save=True)
        self.clear_until_release()
        self.assertTrue(self.task.red_saved)

    def test_both_distinct_frames_and_elapsed_capture_time_are_required(self):
        self.c = replace(self.c, pose_stable_frames=1, stop_stable_samples=1)
        self.task, self.ctx = TrafficLight(self.c), context(self.c)
        self.begin(save=True)
        for seq, now in ((20, 3.0), (21, 3.02), (22, 3.04)):
            step = self.task.tick(scene(self.task, seq, now), self.ctx, .02)
            self.assertEqual(step.status, "RUNNING")
        step = self.task.tick(scene(self.task, 23, 3.25), self.ctx, .21)
        self.assertEqual(step.status, "SUCCEEDED")

    def test_repeated_frame_cannot_accumulate_no_red_confirmation(self):
        self.begin(save=True)
        obs = scene(self.task, 20, 3.0)
        for index in range(20):
            # 同一相机帧虽尚未过期，也不能随主循环次数累加。
            repeated = replace(obs, now=3.0+index*.01)
            self.assertEqual(self.task.tick(repeated, self.ctx, .01).status, "RUNNING")
        self.clear_until_release(seq=21, now=3.3)

    def test_increasing_frame_ids_with_same_capture_time_cannot_release(self):
        self.begin(save=True)
        for seq in range(20, 26):
            obs = scene(self.task, seq, 3.0+(seq-20)*.04, frame_time=3.0)
            self.assertEqual(self.task.tick(obs, self.ctx, .04).status, "RUNNING")

    def test_unprocessed_or_stale_frame_does_not_mean_red_removed(self):
        self.begin(save=True)
        for seq in range(20, 26):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1, detect=False)
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
        for seq in range(26, 32):
            now = 3.6+(seq-26)*.1
            obs = scene(self.task, seq, now, frame_time=now-1.0)
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
        self.clear_until_release(seq=32, now=4.3)

    def test_detect_exception_cannot_certify_empty_result(self):
        self.begin(save=True)
        for seq in range(20, 25):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1, detect=False)
            with patch("traffic_light.cv2.cvtColor", side_effect=RuntimeError("synthetic detector failure")):
                with self.assertRaises(RuntimeError):
                    self.task.detect(obs.frame)
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")

    def test_empty_observation_disagreeing_with_detected_red_never_releases(self):
        self.begin(save=True)
        for seq in range(20, 28):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1, (("RED", 230),))
            self.assertEqual(self.task.tick(replace(obs, lights=()), self.ctx, .1).status, "RUNNING")

    def test_other_temporary_red_keeps_robot_stopped_after_original_is_removed(self):
        self.begin(save=True)
        for seq in range(20, 28):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1, (("RED", 230),))
            step = self.task.tick(obs, self.ctx, .1)
            self.assertEqual(step.status, "RUNNING")
            self.assertEqual(step.motion, ZERO)
        self.clear_until_release(seq=28, now=3.8)

    def test_unknown_from_replacement_detector_cannot_release(self):
        self.begin(save=True)
        for seq in range(20, 28):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1, (("RED", 230),))
            # 默认颜色检测器只输出红/绿；模拟可替换检测器已处理但无法判断颜色。
            unknown = (replace(obs.lights[0], color="UNKNOWN"),)
            self.task._last_result = unknown
            obs = replace(obs, lights=unknown)
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")

    def test_red_reappearing_resets_absence_interval(self):
        self.begin(save=True)
        for seq, now, lamps in ((20, 3.0, ()), (21, 3.1, ()),
                                (22, 3.2, (("RED", 130),)), (23, 3.3, ())):
            self.assertEqual(self.task.tick(scene(self.task, seq, now, lamps), self.ctx, .1).status,
                             "RUNNING")
        self.clear_until_release(seq=24, now=3.4)

    def test_stale_or_moving_velocity_never_proves_safe_release(self):
        self.begin(save=True)
        for seq in range(20, 26):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1, velocity=(.1, 0.0, 0.0))
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
        for seq in range(26, 32):
            obs = scene(self.task, seq, 3.6+(seq-26)*.1)
            obs = replace(obs, telemetry=replace(obs.telemetry,
                velocity=Sample((0.0, 0.0, 0.0), obs.now-1.0, True)))
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
        self.clear_until_release(seq=32, now=4.3)

    def test_gimbal_turning_red_out_of_view_is_not_removal(self):
        self.begin(save=True, pan=40.0)
        for seq in range(20, 28):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1, pan=60.0)
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
        self.clear_until_release(seq=28, now=3.8, pan=40.0)

    def test_stale_gimbal_cannot_certify_same_view(self):
        self.begin(save=True)
        for seq in range(20, 28):
            obs = scene(self.task, seq, 3.0+(seq-20)*.1)
            obs = replace(obs, telemetry=replace(obs.telemetry,
                gimbal=Sample(GimbalPose(0.0, -15.0), obs.now-1.0, True)))
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")

    def test_pending_red_stop_request_waits_for_real_save_receipt(self):
        obs = scene(self.task, 1, 1.0, (("RED", 130),))
        self.task.start(obs, self.ctx, {"light_id": obs.lights[0].track_id})
        req = None
        for seq in range(1, 7):
            step = self.task.tick(scene(self.task, seq, 1.0+(seq-1)*.1,
                                        (("RED", 130),)), self.ctx, .1)
            req = step.evidence or req
        self.assertIsNotNone(req)
        self.ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "PENDING", None, None)
        for seq in range(20, 27):
            obs = scene(self.task, seq, 2.0+(seq-20)*.1)
            self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
        self.ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "SAVED", "red.png", None)
        self.clear_until_release(seq=27, now=2.7)

    def test_pause_and_resume_require_new_absence_confirmation(self):
        self.begin(save=True)
        for seq, now in ((20, 3.0), (21, 3.1)):
            self.assertEqual(self.task.tick(scene(self.task, seq, now), self.ctx, .1).status,
                             "RUNNING")
        self.task.pause(3.15)
        obs = scene(self.task, 22, 3.4)
        self.assertEqual(self.task.tick(obs, self.ctx, .1).reason, "PAUSED")
        self.task.resume(obs, 3.4)
        self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
        self.clear_until_release(seq=23, now=3.5)

    def test_failed_red_photo_cannot_be_silently_treated_as_early_removal(self):
        obs = scene(self.task, 1, 1.0, (("RED", 130),))
        self.task.start(obs, self.ctx, {"light_id": obs.lights[0].track_id})
        req = None
        for seq in range(1, 7):
            step = self.task.tick(scene(self.task, seq, 1.0+(seq-1)*.1,
                                        (("RED", 130),)), self.ctx, .1)
            req = step.evidence or req
        self.assertIsNotNone(req)
        self.ctx.receipts[req.request_id] = EvidenceReceipt(
            req.request_id, "FAILED", None, "synthetic disk failure")
        step = self.task.tick(scene(self.task, 20, 2.0), self.ctx, .1)
        self.assertEqual(step.status, "FAILED")
        self.assertEqual(step.reason, "SAVE_FAILED")
        self.assertEqual(step.motion, ZERO)

    def test_pending_red_photo_timeout_stops_instead_of_releasing(self):
        obs = scene(self.task, 1, 1.0, (("RED", 130),))
        self.task.start(obs, self.ctx, {"light_id": obs.lights[0].track_id})
        req = None
        for seq in range(1, 7):
            step = self.task.tick(scene(self.task, seq, 1.0+(seq-1)*.1,
                                        (("RED", 130),)), self.ctx, .1)
            req = step.evidence or req
        self.assertIsNotNone(req)
        self.ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "PENDING", None, None)
        now = self.task.request_at+self.c.save_timeout_s+.1
        step = self.task.tick(scene(self.task, 20, now), self.ctx, .1)
        self.assertEqual(step.status, "FAILED")
        self.assertEqual(step.reason, "TIMEOUT")
        self.assertEqual(step.motion, ZERO)

    def test_fixed_lamp_retains_green_mode_even_with_external_red_removed_default(self):
        with patch.object(self.task._fixed_registry, "identify", return_value={0: "fixed:test"}):
            self.task.set_fixed_branch_light_ids({"fixed:test"})
            obs = scene(self.task, 1, 1.0, (("RED", 130),))
            self.task.start(obs, self.ctx, {"light_id": "fixed:test"})
            for seq in range(1, 7):
                obs = scene(self.task, seq, 1.0+(seq-1)*.1, (("RED", 130),))
                step = self.task.tick(obs, self.ctx, .1)
                if step.evidence:
                    req = step.evidence
                    self.ctx.receipts[req.request_id] = EvidenceReceipt(
                        req.request_id, "SAVED", "fixed-red.png", None)
            for seq in range(20, 27):
                obs = scene(self.task, seq, 3.0+(seq-20)*.1)
                self.assertEqual(self.task.tick(obs, self.ctx, .1).status, "RUNNING")
            for seq in range(27, 32):
                obs = scene(self.task, seq, 3.7+(seq-27)*.1, (("GREEN", 130),))
                step = self.task.tick(obs, self.ctx, .1)
                if step.status == "SUCCEEDED":
                    break
            self.assertEqual(step.reason, "GREEN_CONFIRMED")
            self.assertEqual(step.motion, ZERO)


class RedRemovedControllerTests(unittest.TestCase):
    def setUp(self):
        self.now, self.seq = 10.0, 0
        self.c = replace(Config(), pose_stable_frames=1, stop_stable_samples=1)
        self.media = MemoryMedia()
        self.io = FakeRobotIO(self.c, clock=lambda: self.now)
        self.io.connect()
        self.controller = Controller(self.c, self.io, self.media, clock=lambda: self.now)

    def obs(self, lamps=(), *, pan=40.0):
        self.seq += 1
        self.now += .1
        return scene(self.controller.traffic, self.seq, self.now, lamps, pan=pan)

    def enter_then_release(self):
        task = TaskProbe(Motion(0.0, 0.0, 0.0, 10.0, 0.0))
        self.controller._start(task, "MARKER", self.obs(), {})
        self.controller.tick(self.obs((("RED", 130),)))
        self.assertEqual(task.pauses, 1)
        for _ in range(12):
            self.controller.tick(self.obs())
            self.assertEqual(self.controller.last_applied, ZERO)
            self.assertEqual(task.resumes, 0)
            if not self.controller.waiting_light:
                return task
        self.fail("红灯拿走后应完成等待并预约恢复原任务")

    def test_success_stays_stopped_then_resumes_marker_on_next_cycle_without_green_evidence(self):
        task = self.enter_then_release()
        self.assertTrue(self.controller.resume_pending)
        self.assertIsNone(self.controller.green_pending)
        release = [e for e in self.media.events if e.get("event") == "light_release"]
        self.assertEqual(len(release), 1)
        self.assertEqual(release[0]["release_mode"], "red_removed")
        self.assertIs(release[0]["red_stop_saved"], True)
        self.controller.tick(self.obs())
        self.assertEqual(task.resumes, 1)
        self.assertEqual(task.calls, 1)
        self.assertEqual(self.controller.active_state, "MARKER")
        self.assertNotEqual(self.controller.last_applied, ZERO)
        self.assertNotIn("green_go", [req.kind for req in self.media.requests.values()])

    def test_red_reappears_before_resume_and_immediately_holds_again(self):
        task = self.enter_then_release()
        self.controller.tick(self.obs((("RED", 230),)))
        self.assertTrue(self.controller.waiting_light)
        self.assertEqual(self.controller.last_applied, ZERO)
        self.assertEqual(task.resumes, 0)
        self.assertEqual(task.calls, 0)

    def test_early_removal_release_log_reports_no_stop_picture(self):
        self.c = replace(self.c, stop_stable_samples=3)
        self.controller = Controller(self.c, self.io, self.media, clock=lambda: self.now)
        self.enter_then_release()
        release = next(e for e in self.media.events if e.get("event") == "light_release")
        self.assertIs(release["red_stop_saved"], False)
        self.assertNotIn("red_stop", [req.kind for req in self.media.requests.values()])


if __name__ == "__main__":
    unittest.main()
