"""组员独立程序的证据与控制回归；仅假相机/假底盘/假云台，无硬件连接。"""
import contextlib
import io
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from team_vision import vision_final as vision


def marker(cx=320.0, cy=240.0, width=160.0, height=100.0, marker_id=1):
    corners = np.array([[cx-width/2, cy-height/2], [cx+width/2, cy-height/2],
                        [cx+width/2, cy+height/2], [cx-width/2, cy+height/2]], np.float32)
    return {"id": marker_id, "label": str(marker_id), "score": 1.0,
            "corners": corners, "center": (cx, cy), "area": width * height}


class FakeCamera:
    def __init__(self, frames=()):
        self.events = []
        self.frames = iter(frames)
        self.ep = SimpleNamespace(
            chassis=SimpleNamespace(drive_wheels=Mock(side_effect=self.stop)),
            gimbal=SimpleNamespace(drive_speed=Mock(side_effect=self.drive)))

    def stop(self, *args):
        self.events.append(("chassis_stop", args))
        return True

    def drive(self, **kwargs):
        self.events.append(("gimbal", kwargs["pitch_speed"], kwargs["yaw_speed"]))
        return True

    def read(self):
        self.events.append(("read",))
        return next(self.frames, None)


class StandaloneMarkerTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.shot = np.full_like(self.frame, 32)
        self.target = marker()
        vision.detected_ids.clear()
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.addCleanup(vision.detected_ids.clear)
        # 测试意外进入硬件入口会立即失败，不允许真实连接。
        self.connection_guard = patch.object(vision.RobotCamera, "open",
                                             side_effect=AssertionError("禁止测试连接机器人"))
        self.connection_guard.start()
        self.addCleanup(self.connection_guard.stop)

    def test_width_must_strictly_exceed_one_fifth(self):
        self.assertIsNone(vision.select_nearest_marker([marker(width=128)], set(), self.frame))
        valid = marker(width=129)
        self.assertIs(vision.select_nearest_marker([valid], set(), self.frame), valid)

    def test_missing_frame_cannot_approve_width(self):
        self.assertIsNone(vision.select_nearest_marker([self.target], set()))

    def test_locked_and_tracking_targets_also_require_size(self):
        lock = {"id": 1, "until": float("inf"), "seen": vision.time.monotonic()}
        self.assertIsNone(vision.select_target([marker(width=100)], set(), lock, self.frame))
        self.assertIsNone(vision.current_target([marker(width=100)], lock, self.frame))

    def test_clipped_and_malformed_geometry_rejected(self):
        for candidate in (marker(cx=20), marker(marker_id=6), {**self.target, "score": float("nan")},
                          {**self.target, "corners": np.zeros((3, 2))}):
            with self.subTest(candidate=candidate):
                self.assertFalse(vision.marker_aligned(candidate, self.frame))

    def test_center_uses_marker_width_and_height_not_twenty_pixels(self):
        self.assertTrue(vision.marker_aligned(marker(cx=328, cy=245), self.frame))
        self.assertFalse(vision.marker_aligned(marker(cx=328.1), self.frame))
        self.assertFalse(vision.marker_aligned(marker(cy=245.1), self.frame))
        self.assertFalse(vision.marker_aligned(marker(cx=339), self.frame))

    def test_twenty_pixel_cap_can_still_be_tightened(self):
        self.assertFalse(vision.marker_aligned(marker(cx=323), self.frame, tolerance=2))

    def test_aim_success_clears_gimbal_before_returning(self):
        camera = FakeCamera([self.frame])
        with patch.object(vision, "find_marker", return_value=self.target):
            self.assertTrue(vision.aim_at_marker(camera, 1, templates={}))
        self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_already_centered_axis_does_not_receive_minimum_speed(self):
        camera = FakeCamera([self.frame, self.frame])
        with patch.object(vision, "find_marker", side_effect=[marker(cy=260), self.target]), \
                patch.object(vision.time, "sleep"):
            self.assertTrue(vision.aim_at_marker(camera, 1, templates={}))
        moves = [e for e in camera.events if e[0] == "gimbal" and (e[1] or e[2])]
        self.assertEqual(moves, [("gimbal", -8.0, 0.0)])

    def test_aim_timeout_clears_previous_speed(self):
        camera = FakeCamera()
        with patch.object(vision.time, "monotonic", side_effect=[0.0, 3.0]):
            self.assertFalse(vision.aim_at_marker(camera, 1, timeout=2, templates={}))
        self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_camera_loss_clears_speed_without_waiting_for_timeout(self):
        camera = FakeCamera()
        with patch.object(vision.time, "sleep"), patch.object(vision.time, "monotonic", return_value=0):
            self.assertFalse(vision.aim_at_marker(camera, 1, templates={}))
        self.assertEqual(camera.events[:2], [("read",), ("gimbal", 0.0, 0.0)])
        self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_aim_read_and_detection_exceptions_clear_gimbal(self):
        for failure in ("read", "detect"):
            with self.subTest(failure=failure):
                camera = FakeCamera([self.frame])
                if failure == "read":
                    camera.read = Mock(side_effect=RuntimeError("reader failed"))
                with patch.object(vision, "find_marker", side_effect=RuntimeError("detector failed")):
                    self.assertFalse(vision.aim_at_marker(camera, 1, templates={}))
                self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_aim_sdk_exception_aborts_and_attempts_zero(self):
        camera = FakeCamera([self.frame])
        def fail_motion(**kwargs):
            if kwargs["pitch_speed"] or kwargs["yaw_speed"]:
                raise RuntimeError("motion failed")
            return camera.drive(**kwargs)
        camera.ep.gimbal.drive_speed.side_effect = fail_motion
        with patch.object(vision, "find_marker", return_value=marker(cy=260)):
            self.assertFalse(vision.aim_at_marker(camera, 1, templates={}))
        self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_aim_keyboard_interrupt_still_clears_gimbal(self):
        camera = FakeCamera([self.frame])
        with patch.object(vision, "find_marker", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                vision.aim_at_marker(camera, 1, templates={})
        self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_aim_too_small_never_moves(self):
        camera = FakeCamera([self.frame])
        with patch.object(vision, "find_marker", return_value=marker(width=100)):
            self.assertFalse(vision.aim_at_marker(camera, 1, templates={}))
        self.assertEqual(camera.events, [("read",), ("gimbal", 0.0, 0.0)])

    def test_chassis_stop_failure_never_continues_aiming(self):
        for failure in (False, RuntimeError("chassis unavailable")):
            with self.subTest(failure=failure):
                camera = FakeCamera([self.shot])
                camera.ep.chassis.drive_wheels.side_effect = failure if isinstance(failure, Exception) else None
                camera.ep.chassis.drive_wheels.return_value = failure
                with patch.object(vision, "find_marker", return_value=self.target), \
                        patch.object(vision, "aim_at_marker") as aim, \
                        patch.object(vision, "save_marker_photo") as save:
                    vision.handle_marker(camera, 1, self.frame, {})
                aim.assert_not_called()
                save.assert_not_called()
                self.assertNotIn(1, vision.detected_ids)
                self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_failed_aim_never_saves(self):
        camera = FakeCamera([self.shot])
        with patch.object(vision, "find_marker", return_value=self.target), \
                patch.object(vision, "aim_at_marker", return_value=False), \
                patch.object(vision, "save_marker_photo") as save:
            vision.handle_marker(camera, 1, self.frame, {})
        save.assert_not_called()
        self.assertNotIn(("read",), camera.events)
        self.assertNotIn(1, vision.detected_ids)

    def test_failed_photo_read_never_falls_back_to_initial_frame(self):
        camera = FakeCamera([None])
        with patch.object(vision, "find_marker", return_value=self.target) as find, \
                patch.object(vision, "aim_at_marker", return_value=True), \
                patch.object(vision, "save_marker_photo") as save:
            vision.handle_marker(camera, 1, self.frame, {})
        self.assertEqual(find.call_count, 1)
        save.assert_not_called()
        self.assertNotIn(1, vision.detected_ids)

    def test_photo_frame_must_contain_large_centered_target(self):
        for candidate in (None, marker(cx=340), marker(width=128), marker(marker_id=6)):
            with self.subTest(candidate=candidate):
                camera = FakeCamera([self.shot])
                with patch.object(vision, "find_marker", side_effect=[self.target, candidate]), \
                        patch.object(vision, "aim_at_marker", return_value=True), \
                        patch.object(vision, "save_marker_photo") as save:
                    vision.handle_marker(camera, 1, self.frame, {})
                save.assert_not_called()
                self.assertNotIn(1, vision.detected_ids)

    def test_failed_save_never_marks_done_or_restores(self):
        for failure in (None, OSError("disk full")):
            with self.subTest(failure=failure):
                camera = FakeCamera([self.shot])
                with patch.object(vision, "find_marker", return_value=self.target), \
                        patch.object(vision, "aim_at_marker", return_value=True), \
                        patch.object(vision, "save_marker_photo", return_value=None,
                                     side_effect=failure) as save, \
                        patch.object(vision, "restore_gimbal") as restore:
                    vision.handle_marker(camera, 1, self.frame, {})
                self.assertEqual(save.call_count, 1)
                restore.assert_not_called()
                self.assertNotIn(1, vision.detected_ids)
                self.assertEqual(camera.events[-1], ("gimbal", 0.0, 0.0))

    def test_success_stops_before_new_read_then_saves_and_marks_done(self):
        camera = FakeCamera([self.shot])
        original = self.shot.copy()
        with patch.object(vision, "find_marker", return_value=self.target) as find, \
                patch.object(vision, "aim_at_marker", return_value=True), \
                patch.object(vision, "save_marker_photo", return_value="marker_1.jpg") as save, \
                patch.object(vision, "restore_gimbal") as restore:
            vision.handle_marker(camera, 1, self.frame, {})
        self.assertEqual(camera.events[1:3], [("gimbal", 0.0, 0.0), ("read",)])
        self.assertIs(find.call_args_list[-1].args[0], self.shot)
        self.assertIsNot(save.call_args.args[1], self.shot)
        np.testing.assert_array_equal(self.shot, original)
        self.assertIn(1, vision.detected_ids)
        restore.assert_called_once_with(camera)

    def test_gimbal_hold_failure_blocks_photo(self):
        camera = FakeCamera([self.shot])
        camera.ep.gimbal.drive_speed.side_effect = RuntimeError("cannot stop gimbal")
        with patch.object(vision, "find_marker", return_value=self.target), \
                patch.object(vision, "aim_at_marker", return_value=True), \
                patch.object(vision, "save_marker_photo") as save:
            vision.handle_marker(camera, 1, self.frame, {})
        save.assert_not_called()
        self.assertNotIn(("read",), camera.events)
        self.assertNotIn(1, vision.detected_ids)

    def test_direct_script_help_needs_no_robot_sdk(self):
        script = Path(vision.__file__).resolve()
        with patch.object(sys, "argv", [str(script), "--help"]), \
                patch.object(sys, "path", [str(script.parent)] + sys.path), \
                patch.dict(sys.modules, {"robomaster": None}):
            with self.assertRaises(SystemExit) as stopped:
                runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(stopped.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
