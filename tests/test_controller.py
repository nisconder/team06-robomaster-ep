"""总控交接回归：不仅检查字段，还验证突发抢占、回执和不同任务间动作隔离。"""
from dataclasses import replace
import unittest
import numpy as np

from config import Config, preflight
from contracts import (BBox, BranchObs, EvidenceReceipt, EvidenceRequest, Frame,
                       GimbalPose, LightObs, LineObs, MarkerProof, Meta, Motion,
                       Observation, ObstacleObs, Sample, TaskStep, Telemetry, ZERO)
from main import Controller
from robot_io import FakeRobotIO


class MemoryMedia:
    fault = None

    def __init__(self):
        self.requests = {}
        self.events = []
        self.status = "SAVED"

    def submit(self, request):
        self.requests[request.request_id] = request

    def poll(self, request_id):
        return EvidenceReceipt(request_id, self.status, "synthetic.png" if self.status == "SAVED" else None, None)

    def log_event(self, event):
        self.events.append(event)


class TaskProbe:
    def __init__(self, motion):
        self.motion = motion
        self.calls = self.pauses = self.resumes = 0

    def start(self, obs, ctx, goal):
        pass

    def tick(self, obs, ctx, dt):
        self.calls += 1
        return TaskStep("RUNNING", self.motion, "TEST_TASK", gimbal_owner="TASK")

    def pause(self, now):
        self.pauses += 1

    def resume(self, obs, now):
        self.resumes += 1

    def cancel(self, reason):
        pass


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.c = replace(Config(), external_light_release="green", pose_stable_frames=1, stop_stable_samples=1,
                         green_stable_frames=2, finish_min_run_s=.1)
        self.media = MemoryMedia()
        self.io = FakeRobotIO(self.c, clock=lambda: self.now)
        self.io.connect()
        self.controller = Controller(self.c, self.io, self.media, clock=lambda: self.now)
        self.seq = 0

    def obs(self, color=None, light_id="external-A", pan=0, velocity=(0, 0, 0), frame_age=0, front=1.5, yellow=False):
        self.now += .05
        self.seq += 1
        meta = Meta("local", self.now, self.seq, self.seq, None)
        image = np.full((240, 320, 3), 255, np.uint8)
        if yellow:
            image[190:205, 5:315] = (0, 255, 255)
        image.setflags(write=False)
        frame = Frame(self.seq, self.now-frame_age, image)
        lights = () if color is None else (LightObs(meta, light_id, color, BBox(5, 10, 45, 50), True),)
        telemetry = Telemetry({}, Sample((0, 0, 0), self.now, True), Sample(velocity, self.now, True),
                              Sample(GimbalPose(pan, -15), self.now, True))
        return Observation(frame, LineObs(meta, True, 0., None), (), lights,
                           ObstacleObs(meta, False, front, True, True),
                           BranchObs(meta, "", False, ()), telemetry, self.now)

    def test_sudden_red_pauses_every_special_task_even_when_aiming_sideways(self):
        for state in ("MARKER", "RECOVER", "AVOID", "BRANCH"):
            with self.subTest(state=state):
                self.setUp()
                obs = self.obs(pan=55 if state == "MARKER" else 0)
                task = TaskProbe(Motion(0, 0, 0, 10, 5))
                goal = {"fork_id": "fork-A", "path_id": "left"} if state == "BRANCH" else {}
                self.controller._start(task, state, obs, goal)
                self.controller.tick(self.obs("RED", pan=55 if state == "MARKER" else 0))
                self.assertEqual(self.controller.state, "WAIT_LIGHT")
                self.assertEqual(self.controller.last_applied, ZERO)
                self.assertEqual(task.calls, 0)
                self.assertEqual(task.pauses, 1)

    def test_red_disappears_or_other_green_never_resumes(self):
        task = TaskProbe(ZERO)
        self.controller._start(task, "MARKER", self.obs(pan=40), {})
        self.controller.tick(self.obs("RED", pan=40))
        for _ in range(5):
            self.controller.tick(self.obs(None, pan=40))
            self.controller.tick(self.obs("GREEN", light_id="other", pan=40))
        self.assertEqual(self.controller.state, "WAIT_LIGHT")
        self.assertEqual(task.resumes, 0)
        self.assertEqual(self.controller.last_applied, ZERO)

    def test_same_green_resumes_paused_task_on_later_cycle(self):
        task = TaskProbe(ZERO)
        self.controller._start(task, "MARKER", self.obs(pan=30), {})
        self.controller.tick(self.obs("RED", pan=30))
        for _ in range(2):
            self.controller.tick(self.obs("GREEN", pan=30))
        self.assertEqual(task.resumes, 0)
        self.controller.tick(self.obs("GREEN", pan=30))
        self.assertEqual(task.resumes, 1)
        self.assertEqual(self.controller.active_state, "MARKER")

    def test_green_go_requires_feedback_not_green_pixels(self):
        self.controller.tick(self.obs("RED"))
        for _ in range(5):
            self.controller.tick(self.obs("GREEN"))
        self.assertNotIn("green_go", [r.kind for r in self.media.requests.values()])
        self.controller.tick(self.obs("GREEN", velocity=(.12, 0, 0)))
        self.assertIn("green_go", [r.kind for r in self.media.requests.values()])

    def test_frozen_video_and_lost_range_stop_following(self):
        self.controller.tick(self.obs())
        self.assertEqual(self.controller.state, "FOLLOW")
        self.controller.tick(self.obs(frame_age=1.0))
        self.assertEqual(self.controller.state, "ERROR")
        self.assertEqual(self.controller.reason, "STALE_FRAME")
        self.assertEqual(self.controller.last_applied, ZERO)
        self.setUp()
        self.controller.tick(self.obs())
        self.controller.tick(self.obs(front=None))
        self.assertEqual(self.controller.reason, "STALE_RANGE")

    def test_marker_success_receipt_updates_id_before_pose_restore(self):
        obs = self.obs()
        self.controller._start(TaskProbe(ZERO), "MARKER", obs, {})
        req = EvidenceRequest("save1", self.controller.ctx.run_id, "marker", obs.frame,
            MarkerProof(2, BBox(110, 70, 210, 170), obs.frame.frame_id, True),
            "Team 06 detects a marker with ID of 2", {"marker_id": 2, "team_id": "06"})
        self.controller._submit(req, self.controller.epoch)
        self.controller._poll_receipts()
        self.assertIn(2, self.controller.ctx.completed_marker_ids)
        self.assertEqual(self.controller.active_state, "MARKER")
        with self.assertRaises(TypeError):
            self.controller.ctx.receipts["bad"] = None

    def test_cancelled_old_receipt_never_mutates_new_task(self):
        obs = self.obs()
        self.controller._start(TaskProbe(ZERO), "MARKER", obs, {})
        req = EvidenceRequest("save1", self.controller.ctx.run_id, "marker", obs.frame,
            MarkerProof(2, BBox(110, 70, 210, 170), obs.frame.frame_id, True), "test", {})
        self.controller._submit(req, self.controller.epoch)
        self.controller._cancel("CANCEL")
        self.controller._start(TaskProbe(ZERO), "RECOVER", obs, {})
        self.controller._poll_receipts()
        self.assertNotIn(2, self.controller.ctx.completed_marker_ids)

    def test_failed_save_does_not_mark_completed(self):
        self.media.status = "FAILED"
        obs = self.obs()
        self.controller._start(TaskProbe(ZERO), "MARKER", obs, {})
        req = EvidenceRequest("failed", self.controller.ctx.run_id, "marker", obs.frame,
            MarkerProof(3, BBox(110, 70, 210, 170), obs.frame.frame_id, True), "test", {})
        self.controller._submit(req, self.controller.epoch)
        self.controller._poll_receipts()
        self.assertFalse(self.controller.ctx.completed_marker_ids)

    def test_yellow_requires_confirmed_rule_and_new_frames(self):
        for _ in range(6):
            self.controller.tick(self.obs(yellow=True))
        self.assertNotEqual(self.controller.state, "FINISHED")
        confirmed = replace(self.c, finish_rule_confirmed=True)
        ctrl = Controller(confirmed, self.io, self.media, clock=lambda: self.now)
        for _ in range(6):
            ctrl.tick(self.obs(yellow=True))
        self.assertEqual(ctrl.state, "FINISHED")

    def test_new_attempt_has_new_run_id_and_empty_dedup(self):
        other = Controller(replace(self.c, attempt_no=2), self.io, self.media, clock=lambda: self.now)
        self.assertNotEqual(other.ctx.run_id, self.controller.ctx.run_id)
        self.assertFalse(other.ctx.completed_marker_ids)
        self.assertFalse(other.ctx.completed_fork_ids)

    def test_expensive_algorithm_cannot_renew_motion_from_now_stale_frame(self):
        task = TaskProbe(Motion(0, 0, 0, 10, 0))
        def slow_tick(obs, ctx, dt):
            self.now += 1.0
            return TaskStep("RUNNING", task.motion, "SLOW", gimbal_owner="TASK")
        task.tick = slow_tick
        self.controller._start(task, "MARKER", self.obs(), {})
        self.controller.tick(self.obs())
        self.assertEqual(self.controller.state, "ERROR")
        self.assertEqual(self.controller.last_applied, ZERO)

    def test_unfilled_real_configuration_is_rejected_before_connection(self):
        with self.assertRaisesRegex(ValueError, "实车配置尚未完整"):
            preflight(replace(self.c, hardware_profile="custom"))


if __name__ == "__main__":
    unittest.main()
