"""成员5/6/7的可重复离线验收；合成图像不代表实车感知准确率。"""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from config import Config
from contracts import (BBox, BranchObs, BranchPath, EvidenceReceipt, Frame, GimbalPose,
                       LightObs, LineObs, Meta, ObstacleObs, Observation, RunContext,
                       Sample, Telemetry, ZERO)
from traffic_light import TrafficLight
from obstacle_task import ObstacleTask
from branch_task import BranchTask
from fixed_lights import FixedLightRegistry


def context(c):
    return RunContext("test-run", 1, "03", frozenset(), frozenset(), {}, c)


def observation(seq=1, now=1.0, image=None, pose=(0.0, 0.0, 0.0), lights=(),
                ahead=False, left=True, right=True, branch=None, line_visible=True, error=0.0):
    image = np.full((240, 320, 3), 255, np.uint8) if image is None else image
    meta = Meta("local", now, seq, seq, None)
    frame = Frame(seq, now, image)
    telemetry = Telemetry({}, Sample(pose, now, True), Sample((0.0, 0.0, 0.0), now, True),
                          Sample(GimbalPose(0.0, -15.0), now, True))
    return Observation(frame, LineObs(meta, line_visible, error if line_visible else None, None),
                       (), tuple(lights), ObstacleObs(meta, ahead, .3 if ahead else 1.2, left, right),
                       branch or BranchObs(meta, "", False, ()), telemetry, now)


def lamp(seq, now, color="RED", track="lamp-A", x=160):
    return LightObs(Meta("local", now, seq, seq, None), track, color,
                    BBox(x-12, 58.0, x+12, 82.0), True)


def fork(seq, now, congested=(False, True), ids=("left-lamp", "right-lamp")):
    meta = Meta("local", now, seq, seq, None)
    paths = tuple(BranchPath("fork-1:"+side.lower(), side, (x, 139.2), light, state)
                  for side, x, light, state in zip(("LEFT", "RIGHT"), (80.0, 240.0), ids, congested))
    return BranchObs(meta, "fork-1", True, paths)


class TrafficTests(unittest.TestCase):
    def setUp(self):
        self.c = replace(Config(), traffic_mode="road", current_road_light_roi=(.2, .1, .8, .6))

    def test_track_id_survives_color_change_and_input_is_unchanged(self):
        task = TrafficLight(self.c)
        frames = []
        for seq, color in ((1, (0, 0, 255)), (2, (0, 255, 0))):
            image = np.zeros((240, 320, 3), np.uint8)
            cv2.circle(image, (160, 70), 12, color, -1)
            original = image.copy()
            frames.append(task.detect(Frame(seq, seq*.05, image)))
            np.testing.assert_array_equal(image, original)
        self.assertEqual(len(frames[0]), 1)
        self.assertEqual(frames[0][0].track_id, frames[1][0].track_id)
        self.assertEqual(frames[1][0].color, "GREEN")

    def test_branch_red_is_not_current_stop_light(self):
        task = TrafficLight(self.c)
        light = lamp(1, 1.0, track="left-lamp")
        obs = observation(lights=(light,), branch=fork(1, 1.0))
        self.assertIsNone(task.current_stop_light(obs))

    def test_red_square_marker_is_not_a_round_traffic_light(self):
        task = TrafficLight(self.c)
        image = np.zeros((240, 320, 3), np.uint8)
        cv2.rectangle(image, (145, 55), (175, 85), (0, 0, 255), -1)
        self.assertEqual(task.detect(Frame(1, 1., image)), ())

    def test_unconfigured_association_is_explicitly_ambiguous(self):
        task = TrafficLight(replace(Config(), traffic_mode="road"))
        obs = observation(lights=(lamp(1, 1.0),))
        self.assertIsNone(task.current_stop_light(obs))
        self.assertTrue(task.ambiguous_current_light(obs))

    def test_external_red_first_frame_at_edge_during_gimbal_aiming_stops(self):
        task = TrafficLight(replace(Config(), traffic_mode="external"))
        image = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(image, (25, 215), 12, (0, 0, 255), -1)
        detected = task.detect(Frame(1, 1., image))
        self.assertEqual(len(detected), 1)
        obs = observation(image=image, lights=detected)
        # 云台正在偏离行驶角度瞄准标记，也必须识别从画面边缘突入的红灯。
        obs = replace(obs, telemetry=replace(obs.telemetry,
                      gimbal=Sample(GimbalPose(60., 20.), 1., True)))
        self.assertEqual(task.current_stop_light(obs), detected[0].track_id)
        self.assertFalse(task.ambiguous_current_light(obs))

    def test_external_new_red_not_hidden_by_same_frame_fork_association(self):
        task = TrafficLight(replace(Config(), traffic_mode="external"))
        light = lamp(1, 1., track="left-lamp")
        obs = observation(lights=(light,), branch=fork(1, 1.))
        self.assertEqual(task.current_stop_light(obs), "left-lamp")
        task.set_fixed_branch_light_ids({"left-lamp"})
        self.assertIsNone(task.current_stop_light(obs))
        unexpected = lamp(1, 1., track="assistant-red", x=240)
        obs = replace(obs, lights=(light, unexpected))
        self.assertEqual(task.current_stop_light(obs), "assistant-red")

    def _stop_and_save(self, task, ctx):
        first = observation(lights=(lamp(1, 1.0),))
        task.start(first, ctx, {"light_id": "lamp-A"})
        for seq in range(1, 4):
            now = 1.0+seq*.05
            step = task.tick(observation(seq, now, lights=(lamp(seq, now),)), ctx, .05)
            self.assertEqual(step.motion, ZERO)
        self.assertIsNotNone(step.evidence)
        req = step.evidence
        ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "SAVED", "red.png", None)
        return req

    def test_same_velocity_sample_never_proves_stopped(self):
        task, ctx = TrafficLight(self.c), context(self.c)
        obs = observation(lights=(lamp(1, 1.0),))
        task.start(obs, ctx, {"light_id": "lamp-A"})
        for _ in range(20):
            step = task.tick(obs, ctx, .05)
            self.assertIsNone(step.evidence)
            self.assertEqual(step.motion, ZERO)

    def test_green_requires_saved_red_and_distinct_new_observations(self):
        task, ctx = TrafficLight(self.c), context(self.c)
        self._stop_and_save(task, ctx)
        green = observation(4, 1.2, lights=(lamp(4, 1.2, "GREEN"),))
        for _ in range(10):
            self.assertEqual(task.tick(green, ctx, .05).status, "RUNNING")
        for seq in (5, 6):
            now = 1.0+seq*.05
            step = task.tick(observation(seq, now, lights=(lamp(seq, now, "GREEN"),)), ctx, .05)
        self.assertEqual(step.status, "SUCCEEDED")
        self.assertEqual(step.motion, ZERO)

    def test_disappeared_red_or_different_green_never_releases(self):
        task, ctx = TrafficLight(self.c), context(self.c)
        self._stop_and_save(task, ctx)
        for seq in range(4, 10):
            now = 1+seq*.05
            step = task.tick(observation(seq, now, lights=(lamp(seq, now, "GREEN", "other"),)), ctx, .05)
            self.assertEqual(step.reason, "TARGET_LOST")
            self.assertEqual(step.motion, ZERO)


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.c = replace(Config(), branch_layout_calibrated=True, branch_mode="light")

    def test_y_geometry_detects_fork_and_associates_lights(self):
        task = BranchTask(self.c)
        image = np.zeros((240, 320, 3), np.uint8)
        for endpoint in ((60, 120), (260, 120), (160, 239)):
            cv2.line(image, (160, 190), endpoint, (255, 0, 0), 12)
        lights = (lamp(1, 1., "GREEN", "left", 87), lamp(1, 1., "RED", "right", 232))
        result = task.detect(Frame(1, 1., image), lights, observation().obstacle)
        self.assertTrue(result.visible)
        self.assertEqual([p.light_id for p in result.paths], ["left", "right"])
        same = task.detect(Frame(1, 1., image), lights, observation().obstacle)
        self.assertEqual(result, same)

    def test_two_disconnected_color_pieces_are_not_a_fork(self):
        task = BranchTask(self.c)
        image = np.zeros((240, 320, 3), np.uint8)
        for x in (80, 240):
            cv2.rectangle(image, (x-10, 130), (x+10, 148), (255, 0, 0), -1)
        cv2.rectangle(image, (150, 195), (170, 225), (255, 0, 0), -1)
        self.assertFalse(task.detect(Frame(1, 1., image), (), observation().obstacle).visible)

    def test_only_unique_stable_green_can_be_chosen(self):
        task, ctx = BranchTask(self.c), context(self.c)
        for seq in range(1, 4):
            now = 1+seq*.05
            lights = (lamp(seq, now, "GREEN", "left-lamp", 80), lamp(seq, now, "RED", "right-lamp", 240))
            obs = observation(seq, now, lights=lights, branch=fork(seq, now))
            result = task.choose(obs, ctx)
        self.assertEqual(result, "fork-1:left")
        both = replace(obs, lights=(lights[0], replace(lights[1], color="GREEN")))
        self.assertIsNone(task.choose(both, ctx))
        missing = replace(obs, lights=(lights[0],))
        self.assertIsNone(task.choose(missing, ctx))

    def test_unknown_congestion_is_not_clear_and_both_clear_is_ambiguous(self):
        c = replace(self.c, branch_mode="congestion")
        task, ctx = BranchTask(c), context(c)
        for states in ((None, True), (False, None), (False, False)):
            self.assertIsNone(task.choose(observation(branch=fork(1, 1., states)), ctx))
        self.assertEqual(task.choose(observation(branch=fork(1, 1., (True, False))), ctx), "fork-1:right")

    def test_auto_mode_never_bypasses_ambiguous_lamp_association(self):
        c = replace(self.c, branch_mode="auto")
        task, ctx = BranchTask(c), context(c)
        obs = observation(branch=fork(1, 1., ids=(None, None)), lights=(lamp(1, 1.),))
        self.assertIsNone(task.choose(obs, ctx))

    def test_selected_path_is_locked_and_lost_search_is_bounded(self):
        c = replace(self.c, branch_mode="congestion")
        task, ctx = BranchTask(c), context(c)
        start = observation(branch=fork(1, 1., ids=(None, None)))
        task.start(start, ctx, {"fork_id": "fork-1", "path_id": "fork-1:left"})
        self.assertLess(task.tick(start, ctx, .05).motion.yaw_right_dps, 0)
        blank = observation(2, 1.1, line_visible=False)
        self.assertEqual(task.tick(blank, ctx, .05).motion, ZERO)
        expired = observation(3, 4., line_visible=False)
        self.assertEqual(task.tick(expired, ctx, .05).status, "FAILED")

    def test_branch_requires_travel_then_stable_selected_line_and_save_receipt(self):
        c = replace(self.c, branch_mode="congestion")
        task, ctx = BranchTask(c), context(c)
        start = observation(branch=fork(1, 1., ids=(None, None)))
        task.start(start, ctx, {"fork_id": "fork-1", "path_id": "fork-1:left"})
        for seq in range(2, 6):
            image = np.full((240, 320, 3), 255, np.uint8)
            x = 120 if seq == 2 else 160
            cv2.line(image, (x, 130), (x, 235), (255, 0, 0), 12)
            obs = observation(seq, 1+seq*.05, image=image, pose=(.6, 0., 0.))
            step = task.tick(obs, ctx, .05)
        self.assertEqual(step.status, "RUNNING")
        self.assertIsNotNone(step.evidence)
        self.assertEqual(step.evidence.metadata["path_id"], "fork-1:left")
        req = step.evidence
        ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "SAVED", "branch.png", None)
        self.assertEqual(task.tick(obs, ctx, .05).status, "SUCCEEDED")

    def test_pause_pose_change_stops_instead_of_reusing_old_branch_target(self):
        task, ctx = BranchTask(self.c), context(self.c)
        obs = observation(branch=fork(1, 1., ids=(None, None)))
        task.start(obs, ctx, {"fork_id": "fork-1", "path_id": "fork-1:left"})
        task.pause(1.1)
        moved = observation(2, 2., pose=(0., .2, 15.), branch=fork(2, 2., ids=(None, None)))
        task.resume(moved, 2.)
        step = task.tick(moved, ctx, .05)
        self.assertEqual(step.status, "FAILED")
        self.assertEqual(step.motion, ZERO)


class ObstacleTests(unittest.TestCase):
    def setUp(self):
        self.c = replace(Config(), obstacle_image_calibrated=True,
                         obstacle_floor_hsv=(((0, 0, 200), (179, 40, 255)),))

    def test_front_tof_does_not_invent_side_coverage_and_is_not_rescaled(self):
        c = replace(Config(), tof_mounts={0: {"direction": "FRONT", "scale_to_m": .001,
                                              "min_m": .02, "max_m": 4.}})
        task = ObstacleTask(c)
        obs = observation()
        telemetry = replace(obs.telemetry, ranges={0: Sample(.28, 1., True)})
        with patch("obstacle_task.time.monotonic", return_value=1.):
            result = task.detect(obs.frame, telemetry)
        self.assertEqual(result.front_m, .28)
        self.assertTrue(result.ahead)
        self.assertIsNone(result.left_clear)
        self.assertIsNone(result.right_clear)

    def test_stale_or_missing_distance_is_unknown(self):
        c = replace(Config(), tof_mounts={0: {"direction": "FRONT", "scale_to_m": .001,
                                              "min_m": .02, "max_m": 4.}})
        obs, task = observation(), ObstacleTask(c)
        telemetry = replace(obs.telemetry, ranges={0: Sample(2., .1, True)})
        with patch("obstacle_task.time.monotonic", return_value=1.):
            result = task.detect(obs.frame, telemetry)
        self.assertIsNone(result.front_m)
        self.assertIsNone(result.ahead)

    def test_initial_body_projection_works_after_world_rotation(self):
        task, ctx = ObstacleTask(self.c), context(self.c)
        task.start(observation(pose=(2., 3., 90.)), ctx, {"side": "RIGHT"})
        forward, right = task._progress((1.6, 3.7, 90.))
        self.assertAlmostEqual(forward, .7)
        self.assertAlmostEqual(right, .4)

    def test_unknown_side_never_starts_lateral_motion(self):
        task, ctx = ObstacleTask(self.c), context(self.c)
        task.start(observation(ahead=True, left=None), ctx, {"side": "LEFT"})
        for seq in range(1, 6):
            step = task.tick(observation(seq, 1+seq*.05, ahead=True, left=None), ctx, .05)
            self.assertEqual(step.motion, ZERO)
        self.assertEqual(step.reason, "NO_SAFE_PATH")

    def test_all_bypass_phases_then_line_recovery_and_evidence_receipt(self):
        task, ctx = ObstacleTask(self.c), context(self.c)
        task.start(observation(ahead=True, line_visible=False), ctx, {"side": "LEFT"})
        for seq in range(1, 4):
            task.tick(observation(seq, 1+seq*.05, ahead=True, line_visible=False), ctx, .05)
        self.assertEqual(task.phase, "SHIFT_OUT")
        step = task.tick(observation(4, 1.2, ahead=True, line_visible=False), ctx, .05)
        self.assertLess(step.motion.right_mps, 0)
        task.tick(observation(5, 1.25, pose=(0., -.46, 0.), line_visible=False), ctx, .05)
        self.assertEqual(task.phase, "PASS")
        for seq in range(6, 9):
            task.tick(observation(seq, 1+seq*.05, pose=(.75, -.46, 0.), line_visible=False), ctx, .05)
        self.assertEqual(task.phase, "RETURN")
        step = task.tick(observation(9, 1.45, pose=(.75, -.46, 0.), line_visible=False), ctx, .05)
        self.assertGreater(step.motion.right_mps, 0)
        task.tick(observation(10, 1.5, pose=(.75, -.01, 0.)), ctx, .05)
        self.assertEqual(task.phase, "REACQUIRE")
        for seq in range(11, 14):
            obs = observation(seq, 1+seq*.05, pose=(.75, -.01, 0.))
            step = task.tick(obs, ctx, .05)
        self.assertIsNotNone(step.evidence)
        self.assertEqual(step.evidence.kind, "obstacle_pass")
        self.assertEqual(step.motion, ZERO)
        req = step.evidence
        ctx.receipts[req.request_id] = EvidenceReceipt(req.request_id, "SAVED", "obstacle.png", None)
        self.assertEqual(task.tick(obs, ctx, .05).status, "SUCCEEDED")

    def test_odometry_alone_cannot_claim_pass(self):
        task, ctx = ObstacleTask(self.c), context(self.c)
        task.start(observation(ahead=True), ctx, {"side": "LEFT"})
        task.phase = "PASS"
        blocked = np.zeros((240, 320, 3), np.uint8)
        for seq in range(2, 8):
            step = task.tick(observation(seq, 1+seq*.05, image=blocked, pose=(.8, -.5, 0.)), ctx, .05)
        self.assertEqual(task.phase, "PASS")
        self.assertEqual(step.motion, ZERO)
        self.assertIsNone(step.evidence)


class FixedLightTests(unittest.TestCase):
    def _write_template(self, root, textured=True):
        rng = np.random.default_rng(4203)
        if textured:
            grey = rng.integers(25, 220, (220, 300), dtype=np.uint8)
            grey = cv2.GaussianBlur(grey, (3, 3), 0)
            board = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
            for index in range(16):
                cv2.putText(board, str(index), (10+(index % 4)*70, 30+(index // 4)*53),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        else:
            board = np.full((220, 300, 3), 180, np.uint8)
        cv2.circle(board, (150, 110), 18, (0, 0, 255), -1)
        encoded = cv2.imencode(".png", board)[1]
        encoded.tofile(str(Path(root) / "fixture.png"))
        (Path(root) / "manifest.json").write_text(json.dumps([
            {"id": "fixture-left", "image": "fixture.png", "lamp_bbox": [130, 90, 170, 130]}]), encoding="utf-8")
        return board

    def test_distinct_fixture_texture_identifies_fixed_lamp_on_current_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            board = self._write_template(folder)
            task = TrafficLight(replace(Config(), fixed_light_template_dir=folder, traffic_mode="external"))
            self.assertEqual(task.fixed_template_ids, frozenset({"fixed:fixture-left"}))
            task.set_fixed_branch_light_ids(task.fixed_template_ids)
            image = np.full((400, 600, 3), 240, np.uint8)
            image[80:300, 120:420] = board
            lights = task.detect(Frame(1, 1., image))
            self.assertEqual(len(lights), 1)
            self.assertEqual(lights[0].track_id, "fixed:fixture-left")
            self.assertIsNone(task.current_stop_light(observation(image=image, lights=lights)))
            # 同样圆灯离开固定灯架成为助教手持灯，不能凭上一帧的身份豁免。
            moved = np.full_like(image, 240)
            cv2.circle(moved, (270, 190), 18, (0, 0, 255), -1)
            lights = task.detect(Frame(2, 1.05, moved))
            self.assertFalse(lights[0].track_id.startswith("fixed:"))
            self.assertEqual(task.current_stop_light(observation(2, 1.05, moved, lights=lights)), lights[0].track_id)

    def test_circle_color_is_excluded_from_fixture_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            board = self._write_template(folder)
            registry = FixedLightRegistry(folder)
            cv2.circle(board, (150, 110), 18, (0, 255, 0), -1)
            result = registry.identify(Frame(1, 1., board), [BBox(132, 92, 169, 129)])
            self.assertEqual(result, {0: "fixed:fixture-left"})

    def test_plain_circle_template_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            self._write_template(folder, textured=False)
            with self.assertRaises(ValueError):
                FixedLightRegistry(folder)


if __name__ == "__main__":
    unittest.main()
