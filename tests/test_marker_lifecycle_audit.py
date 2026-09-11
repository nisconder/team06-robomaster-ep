"""真实总控/标签/红灯类生命周期审计；合成像素和显式反馈，不连接硬件。

云台反馈由场景明确给出，不把发出的转动命令当作已经转到位。
媒体回执按请求单独控制，覆盖红灯期间落盘、失败、迟到与去重。
"""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from config import Config
from contracts import (BranchObs, EvidenceReceipt, Frame, GimbalPose, Meta,
                       Observation, ObstacleObs, Sample, Telemetry, ZERO)
from main import Controller
from robot_io import FakeRobotIO
from team_vision import vision_core


class AuditMedia:
    fault = None

    def __init__(self):
        self.requests = {}
        self.statuses = {}
        self.events = []

    def submit(self, request):
        if request.request_id in self.requests:
            raise AssertionError("同一个证据请求被重复提交")
        self.requests[request.request_id] = request
        self.statuses[request.request_id] = "PENDING" if request.kind == "marker" else "SAVED"

    def poll(self, request_id):
        status = self.statuses[request_id]
        return EvidenceReceipt(request_id, status, "synthetic.png" if status == "SAVED" else None,
                               "synthetic write failure" if status == "FAILED" else None)

    def log_event(self, event):
        self.events.append(event)

    def markers(self):
        return [request for request in self.requests.values() if request.kind == "marker"]


class MarkerLifecycleAuditTests(unittest.TestCase):
    def setUp(self):
        self.now, self.seq = 10., 0
        self.config = replace(Config(), pose_stable_frames=2, marker_stop_stable_frames=2,
                              marker_stable_frames=2, drive_tilt_up_deg=0.,
                              run_timeout_s=180., traffic_timeout_s=90.)
        self.io = FakeRobotIO(self.config, clock=lambda: self.now)
        self.io.connect()
        self.media = AuditMedia()
        self.ctrl = Controller(self.config, self.io, self.media, clock=lambda: self.now)
        matrix = vision_core.load_templates()["1"]
        self.tag, _ = vision_core.make_synthetic_tag(matrix[1:-1, 1:-1], size=196)
        self.history = []

    def step(self, marker_x=222, *, pan=0., red=False, dt=.1, frame_age=0., velocity=(0., 0., 0.)):
        self.now += dt
        self.seq += 1
        image = np.full((480, 640, 3), 255, np.uint8)
        cv2.line(image, (320, 400), (320, 479), (255, 0, 0), 20)
        if marker_x is not None:
            image[142:338, marker_x:marker_x+196] = self.tag
        if red:
            cv2.circle(image, (55, 65), 20, (0, 0, 255), -1)
        image.setflags(write=False)
        frame = Frame(self.seq, self.now-frame_age, image)
        meta = Meta("local", self.now, self.seq, self.seq, None)
        telemetry = Telemetry({}, Sample((0., 0., 0.), self.now, True),
                              Sample(velocity, self.now, True), Sample(GimbalPose(pan, 0.), self.now, True))
        self.io.set_telemetry(telemetry)
        # 三个相关感知模块均处理实际合成像素；其余场景输入明确为无岔路/前向1.5米。
        line = self.ctrl.line.detect(frame, Sample(None, 0., False))
        markers = self.ctrl.marker.detect(frame, Sample(None, 0., False))
        lights = self.ctrl.traffic.detect(frame)
        observation = Observation(frame, line, markers, lights,
                                  ObstacleObs(meta, False, 1.5, None, None),
                                  BranchObs(meta, "", False, ()), telemetry, self.now)
        self.ctrl.tick(observation)
        self.history.append((self.ctrl.state, self.ctrl.marker._phase, self.ctrl.last_applied))
        return observation

    def reach_aim(self, marker_x=380):
        for _ in range(3):
            self.step(None)
        self.assertEqual(self.ctrl.state, "FOLLOW")
        self.assertGreater(self.ctrl.last_applied.forward_mps, 0.)
        for _ in range(8):
            self.step(marker_x)
            self.assertEqual(self.ctrl.last_applied.forward_mps, 0.)
            self.assertEqual(self.ctrl.last_applied.right_mps, 0.)
            self.assertEqual(self.ctrl.last_applied.yaw_right_dps, 0.)
            if self.ctrl.marker._phase == "AIM" and self.ctrl.last_applied.pan_right_dps != 0:
                self.assertEqual(np.sign(self.ctrl.last_applied.pan_right_dps), 1 if marker_x > 222 else -1)
                return
        self.fail("真实S1检测和停稳后应进入云台瞄准")

    def reach_wait_save(self, pan=20.):
        for _ in range(12):
            self.step(pan=pan)
            self.assertEqual(self.ctrl.last_applied.forward_mps, 0.)
            if self.ctrl.marker._phase == "WAIT_SAVE":
                self.assertTrue(self.media.markers())
                request = self.media.markers()[-1]
                self.assertTrue(request.proof.verified_on_frame)
                self.assertEqual(request.proof.frame_id, request.frame.frame_id)
                return request
        self.fail("居中且有不同新帧后应提交真实同帧证据")

    def release_red(self, pan=20.):
        for _ in range(12):
            self.step(pan=pan)
            self.assertEqual(self.ctrl.last_applied, ZERO)
            if not self.ctrl.waiting_light:
                self.assertTrue(self.ctrl.resume_pending)
                return
        self.fail("同视角撤走红灯后应释放，并保留下一周期恢复标志")

    def finish_marker_and_follow(self, pan=20.):
        restore_seen = False
        for _ in range(20):
            if self.media.markers():
                self.media.statuses[self.media.markers()[-1].request_id] = "SAVED"
            self.step(pan=pan if not restore_seen else 0.)
            self.assertNotEqual(self.ctrl.state, "ERROR", self.ctrl.reason)
            if self.ctrl.marker._phase == "RESTORE":
                if self.ctrl.last_applied.pan_right_dps != 0:
                    self.assertEqual(np.sign(self.ctrl.last_applied.pan_right_dps), -np.sign(pan))
                    restore_seen = True
            if self.ctrl.state == "FOLLOW":
                self.assertGreater(self.ctrl.last_applied.forward_mps, 0.)
                self.assertIsNone(self.ctrl.active)
                self.assertIn(1, self.ctrl.ctx.completed_marker_ids)
                self.assertIn("RECOVER", self.ctrl.transitions)
                self.assertEqual(self.ctrl.recovery._cause, "REACQUIRE")
                self.assertNotIn("broken_line_recovered", [r.kind for r in self.media.requests.values()])
                return
        self.fail("保存后应恢复云台、重新接线、再恢复前进；当前%s/%s" % (self.ctrl.state, self.ctrl.reason))

    def test_left_and_right_marker_save_restore_reacquire_follow_and_dedup(self):
        for marker_x, pan in ((380, 20.), (65, -20.)):
            with self.subTest(side=marker_x):
                self.setUp()
                self.reach_aim(marker_x)
                request = self.reach_wait_save(pan)
                self.assertNotIn(1, self.ctrl.ctx.completed_marker_ids)
                self.assertEqual(request.text, "Team 06 detects a marker with ID of 1")
                self.finish_marker_and_follow(pan)
                for _ in range(5):
                    self.step(marker_x)
                    self.assertEqual(self.ctrl.state, "FOLLOW")
                self.assertEqual(len(self.media.markers()), 1)

    def test_measured_chassis_motion_blocks_aiming_and_photograph_until_stopped(self):
        for _ in range(3):
            self.step(None)
        for velocity in ((.08, 0., 0.), (0., .08, 0.), (0., 0., 6.)):
            self.step(380, velocity=velocity)
            self.assertEqual(self.ctrl.active_state, "MARKER")
            self.assertEqual(self.ctrl.marker._phase, "STOP")
            self.assertEqual(self.ctrl.last_applied, ZERO)
            self.assertEqual(self.media.markers(), [])
        self.step(380)
        self.assertEqual(self.ctrl.last_applied, ZERO)
        self.assertEqual(self.ctrl.marker._phase, "STOP")
        self.step(380)
        self.assertEqual(self.ctrl.last_applied, ZERO)
        self.step(380)
        self.assertGreater(self.ctrl.last_applied.pan_right_dps, 0.)
        self.assertEqual(self.ctrl.last_applied.forward_mps, 0.)

    def test_red_during_aim_freezes_timer_then_resumes_same_marker(self):
        self.reach_aim()
        elapsed = self.ctrl.marker._elapsed
        for _ in range(4):
            self.step(pan=20., red=True)
            self.assertEqual(self.ctrl.state, "WAIT_LIGHT")
            self.assertEqual(self.ctrl.last_applied, ZERO)
        self.step(pan=20., red=True, dt=30.)  # 超过marker总超时，暂停期间不占用marker计时。
        self.assertEqual(self.ctrl.marker._elapsed, elapsed)
        self.assertEqual(self.ctrl.last_applied, ZERO)
        self.release_red()
        self.step(pan=20.)
        self.assertEqual(self.ctrl.active_state, "MARKER")
        self.assertEqual(self.ctrl.marker.marker_id, 1)
        self.assertEqual(self.ctrl.marker._elapsed, elapsed)
        self.finish_marker_and_follow()
        self.assertEqual(len(self.media.markers()), 1)

    def test_marker_receipt_arrives_during_red_hold_without_duplicate_save(self):
        self.reach_aim()
        request = self.reach_wait_save()
        self.step(pan=20., red=True)
        self.assertTrue(self.ctrl.marker._paused)
        self.media.statuses[request.request_id] = "SAVED"
        for _ in range(4):
            self.step(pan=20., red=True)
            self.assertEqual(self.ctrl.last_applied, ZERO)
        self.assertIn(1, self.ctrl.ctx.completed_marker_ids)
        self.assertFalse(self.ctrl.marker._saved)  # 任务暂停；回执先由总控记录。
        self.assertEqual(self.ctrl.marker._request.request_id, request.request_id)
        self.release_red()
        self.finish_marker_and_follow()
        self.assertEqual(len(self.media.markers()), 1)

    def test_red_during_restore_resumes_restore_without_reaim_or_second_photo(self):
        self.reach_aim()
        request = self.reach_wait_save()
        self.media.statuses[request.request_id] = "SAVED"
        self.step(pan=20.)
        self.step(pan=20.)
        self.assertEqual(self.ctrl.marker._phase, "RESTORE")
        self.assertLess(self.ctrl.last_applied.pan_right_dps, 0.)
        for _ in range(4):
            self.step(pan=20., red=True)
            self.assertEqual(self.ctrl.last_applied, ZERO)
        self.release_red()
        self.finish_marker_and_follow()
        self.assertEqual(len(self.media.markers()), 1)

    def test_failed_receipt_during_red_retries_new_frame_without_false_dedup(self):
        self.reach_aim()
        request = self.reach_wait_save()
        self.step(pan=20., red=True)
        self.media.statuses[request.request_id] = "FAILED"
        for _ in range(4):
            self.step(pan=20., red=True)
        self.assertNotIn(1, self.ctrl.ctx.completed_marker_ids)
        self.release_red()
        second = None
        for _ in range(12):
            self.step(pan=20.)
            self.assertEqual(self.ctrl.last_applied.forward_mps, 0.)
            if len(self.media.markers()) == 2:
                second = self.media.markers()[1]
                break
        self.assertIsNotNone(second)
        self.assertNotEqual(request.request_id, second.request_id)
        self.assertGreater(second.frame.frame_id, request.frame.frame_id)
        self.assertNotIn(1, self.ctrl.ctx.completed_marker_ids)
        self.finish_marker_and_follow()
        self.assertEqual(len(self.media.markers()), 2)

    def test_pending_save_timeout_stops_without_resending_or_marking_completed(self):
        self.reach_aim()
        self.reach_wait_save()
        for _ in range(60):
            self.step(pan=20.)
            if self.ctrl.state == "ERROR":
                break
        self.assertEqual(self.ctrl.state, "ERROR")
        self.assertEqual(self.ctrl.reason, "TIMEOUT")
        self.assertEqual(self.ctrl.last_applied, ZERO)
        self.assertNotIn(1, self.ctrl.ctx.completed_marker_ids)
        self.assertEqual(len(self.media.markers()), 1)

    def test_cancelled_marker_late_receipt_cannot_complete_current_run(self):
        self.reach_aim()
        request = self.reach_wait_save()
        self.ctrl.error("USER_STOP")
        self.media.statuses[request.request_id] = "SAVED"
        self.ctrl._poll_receipts()
        self.assertEqual(self.ctrl.state, "ERROR")
        self.assertNotIn(1, self.ctrl.ctx.completed_marker_ids)
        self.assertIn("ignored_cancelled_receipt", [e["event"] for e in self.media.events])
        self.assertEqual(self.ctrl.last_applied, ZERO)

    def test_stale_frame_during_restore_cannot_return_to_driving(self):
        self.reach_aim()
        request = self.reach_wait_save()
        self.media.statuses[request.request_id] = "SAVED"
        self.step(pan=20.)
        self.assertEqual(self.ctrl.marker._phase, "RESTORE")
        self.step(pan=20., frame_age=1.)
        self.assertEqual((self.ctrl.state, self.ctrl.reason), ("ERROR", "STALE_FRAME"))
        self.assertEqual(self.ctrl.last_applied, ZERO)

    def test_red_and_new_marker_same_frame_waits_before_starting_marker(self):
        for _ in range(3):
            self.step(None)
        self.assertEqual(self.ctrl.state, "FOLLOW")
        self.step(red=True)
        self.assertEqual(self.ctrl.state, "WAIT_LIGHT")
        self.assertIsNone(self.ctrl.active)
        self.assertEqual(self.media.markers(), [])
        for _ in range(4):
            self.step(red=True)
        self.release_red(pan=0.)
        for _ in range(4):
            self.step()
            if self.ctrl.active_state == "MARKER":
                break
        self.assertEqual(self.ctrl.active_state, "MARKER")
        self.assertEqual(self.ctrl.last_applied, ZERO)


if __name__ == "__main__":
    unittest.main()
