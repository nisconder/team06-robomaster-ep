"""成员1/8验收：全部使用假硬件和临时文件；不会连接实车。"""
import dataclasses
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from contracts import BBox, EvidenceRequest, Frame, GimbalPose, MarkerProof, Motion, Sample, Telemetry, ZERO
from media_service import MediaService, ReplayMediaService
from robot_io import RobotIO, RobotIOError, FakeRobotIO


class Clock:
    def __init__(self):
        self.now = 100.0
    def __call__(self):
        return self.now


class FakeModule:
    def __init__(self, kind, clock, calls, *, no_data=False):
        self.kind, self.clock, self.calls = kind, clock, calls
        self.no_data = no_data
        self.fail_drive = False
        self.callbacks = {}

    def get_version(self):
        return "01.00.00.00"

    def drive_speed(self, **kwargs):
        self.calls.append((self.kind, "drive_speed", kwargs))
        if self.fail_drive:
            raise RuntimeError("INJECTED_SDK_ERROR")
        return True

    def __getattr__(self, name):
        if name.startswith("unsub_"):
            def unsubscribe(**kw):
                self.calls.append((self.kind, name, kw))
                return True
            return unsubscribe
        if name.startswith("sub_"):
            def subscribe(callback, **kw):
                self.calls.append((self.kind, name, kw))
                self.callbacks[name] = callback
                if not self.no_data:
                    if name == "sub_angle":
                        callback((10, 20, 80, 90))
                    elif name == "sub_position":
                        callback((1, 2, 123))
                    elif name == "sub_attitude":
                        callback((179, 0, 0))
                        self.clock.now += 0.05
                        callback((-179, 0, 0))
                    elif name == "sub_velocity":
                        callback((7, 8, 9, 0.1, 0.2, 99))
                    elif name == "sub_distance":
                        callback((1000, 0, 0, 0))
                    elif name == "sub_detect_info":
                        callback([])
                return True
            return subscribe
        raise AttributeError(name)


class FakeEP:
    def __init__(self, clock, *, no_gimbal_data=False):
        self.calls = []
        self.chassis = FakeModule("chassis", clock, self.calls)
        self.gimbal = FakeModule("gimbal", clock, self.calls, no_data=no_gimbal_data)
        self.sensor = FakeModule("sensor", clock, self.calls)
        self.vision = FakeModule("vision", clock, self.calls)
        self.camera = None
    def initialize(self, **kwargs):
        self.calls.append(("robot", "initialize", kwargs))
        return True
    def set_robot_mode(self, **kwargs):
        self.calls.append(("robot", "set_robot_mode", kwargs))
        return True
    def get_robot_mode(self):
        return "free"
    def close(self):
        self.calls.append(("robot", "close", {}))


class FakeCV2:
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 0
    def __init__(self):
        self.saved = []
        self.texts = []
        self.fail = False
    def rectangle(self, img, *args):
        img[0, 0] = (1, 2, 3)
    def getTextSize(self, text, font, scale, thickness):
        return (int(len(text) * 10 * scale), 10), 2
    def putText(self, img, text, *args):
        self.texts.append(text)
    def imwrite(self, path, image):
        self.saved.append((path, image.copy()))
        if self.fail:
            return False
        Path(path).write_bytes(image.tobytes())
        return True
    def imread(self, path):
        return np.zeros((100, 200, 3), np.uint8)


def wait_receipt(media, request_id):
    end = time.monotonic() + 2
    while time.monotonic() < end:
        receipt = media.poll(request_id)
        if receipt.status != "PENDING":
            return receipt
        time.sleep(0.005)
    raise AssertionError("evidence worker timed out")


class RobotIOTests(unittest.TestCase):
    def setup_io(self, **changes):
        clock = Clock()
        config = dataclasses.replace(Config(), hardware_profile="custom", axes_verified=True, marker_source="local", **changes)
        ep = FakeEP(clock)
        io = RobotIO(robot_factory=lambda: ep, clock=clock)
        self.addCleanup(io.close)
        io.connect(config)
        return io, ep, clock

    def test_requires_axes_verification_before_creating_robot(self):
        factory_calls = []
        io = RobotIO(robot_factory=lambda: factory_calls.append(1))
        with self.assertRaisesRegex(RobotIOError, "AXES_NOT_VERIFIED"):
            io.connect(dataclasses.replace(Config(), hardware_profile="custom"))
        self.assertEqual(factory_calls, [])

    def test_converts_and_clips_every_axis(self):
        io, ep, clock = self.setup_io(sdk_tilt_sign=-1, sdk_right_sign=-1)
        io.apply(Motion(1, 1, 90, 50, 50), lease_s=0.3)
        self.assertEqual(ep.calls[-2][2], {"x": 0.2, "y": -0.15, "z": 30, "timeout": 0.3})
        self.assertEqual(ep.calls[-1][2], {"pitch_speed": -30, "yaw_speed": 30})

    def test_feedback_is_real_body_and_relative_gimbal(self):
        io, ep, clock = self.setup_io(tof_mounts={0: {"direction": "FRONT", "scale_to_m": 0.001,
                                                   "min_m": 0.02, "max_m": 4}})
        tel = io.latest_telemetry()
        self.assertEqual(tel.pose.value, (1, 2, -179))  # 不使用position.z=123
        self.assertEqual(tel.gimbal.value, GimbalPose(20, 10))  # 不使用上电角80/90
        self.assertAlmostEqual(tel.velocity.value[2], 40)  # 179→-179是2度，不是-358
        self.assertEqual(tel.velocity.value[:2], (0.1, 0.2))
        self.assertEqual(tel.ranges[0].value, 1.0)
        clock.now += 0.31
        self.assertFalse(io.latest_telemetry().gimbal.valid)
        self.assertFalse(io.latest_telemetry().ranges[0].valid)

    def test_sdk_error_stops_both_outputs(self):
        io, ep, _ = self.setup_io()
        ep.chassis.fail_drive = True
        with self.assertRaises(RobotIOError):
            io.apply(Motion(0.1, 0, 0), 0.3)
        self.assertEqual(ep.calls[-1], ("gimbal", "drive_speed", {"pitch_speed": 0.0, "yaw_speed": 0.0}))

    def test_watchdog_explicitly_stops_gimbal(self):
        io, ep, clock = self.setup_io()
        io.apply(Motion(0, 0, 0, 5, 5), 0.3)
        clock.now += 0.31
        end = time.monotonic() + 0.5
        while io.fault is None and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(io.fault, "COMMAND_LEASE_EXPIRED")
        self.assertEqual(ep.calls[-1][2], {"pitch_speed": 0.0, "yaw_speed": 0.0})

    def test_close_is_repeatable_and_unsubscribes(self):
        io, ep, _ = self.setup_io()
        io.close()
        call_count = len(ep.calls)
        io.close()
        self.assertEqual(len(ep.calls), call_count)
        self.assertEqual(ep.calls[-1][1], "close")
        self.assertTrue(any(c[1] == "unsub_angle" for c in ep.calls))

    def test_fake_commands_are_not_feedback(self):
        io = FakeRobotIO(Config())
        io.connect()
        io.apply(Motion(0.1, 0, 0), 0.3)
        self.assertFalse(io.latest_telemetry().velocity.valid)
        self.assertFalse(io.capabilities.has_gimbal)

    def test_subscription_success_without_data_is_not_capability(self):
        ep = FakeEP(Clock(), no_gimbal_data=True)
        io = RobotIO(robot_factory=lambda: ep)
        cfg = dataclasses.replace(Config(), hardware_profile="custom", axes_verified=True, marker_source="local", capability_timeout_s=0.03)
        with self.assertRaisesRegex(RobotIOError, "CAPABILITY_NOT_VERIFIED"):
            io.connect(cfg)
        self.assertFalse(io.capabilities.has_gimbal)
        self.assertEqual(ep.calls[-1][1], "close")


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.clock = Clock()
        self.cv2 = FakeCV2()
        self.cfg = Config()
        self.media = MediaService(self.cfg, self.temp.name, clock=self.clock, cv2_module=self.cv2)
        self.media.start(None, "run-test")
        self.addCleanup(self.media.close)

    def request(self, **changes):
        frame = Frame(1, self.clock(), np.zeros((100, 200, 3), np.uint8))
        proof = MarkerProof(2, BBox(60, 25, 140, 75), 1, True)
        req = EvidenceRequest("test-1", "run-test", "marker", frame, proof,
                              "Team 06 detects a marker with ID of 2", {"team_id": "06"})
        return dataclasses.replace(req, **changes)

    def test_copy_idempotency_and_complete_annotated_frame(self):
        req = self.request()
        self.media.submit(req)
        req.frame.image[:] = 255
        self.media.submit(req)
        receipt = wait_receipt(self.media, req.request_id)
        self.assertEqual(receipt.status, "SAVED")
        self.assertEqual(len(self.cv2.saved), 1)
        self.assertEqual(self.cv2.saved[0][1].shape, (100, 200, 3))
        self.assertEqual(self.cv2.saved[0][1][50, 50].tolist(), [0, 0, 0])
        self.assertIn(req.text, self.cv2.texts)

    def test_proof_wrong_frame_small_unverified_off_center_fail(self):
        bad_proofs = [MarkerProof(2, BBox(60, 25, 140, 75), 9, True),
                      MarkerProof(2, BBox(80, 25, 120, 75), 1, True),
                      MarkerProof(2, BBox(60, 25, 140, 75), 1, False),
                      MarkerProof(2, BBox(10, 25, 90, 75), 1, True)]
        for i, proof in enumerate(bad_proofs):
            req = self.request(request_id="bad-" + str(i), proof=proof)
            self.media.submit(req)
            self.assertEqual(self.media.poll(req.request_id).status, "FAILED")
        self.assertEqual(len(self.cv2.saved), 0)

    def test_imwrite_failure_never_reports_saved(self):
        self.cv2.fail = True
        self.media.submit(self.request())
        self.assertEqual(wait_receipt(self.media, "test-1").status, "FAILED")
        self.cv2.fail = False
        self.media.submit(self.request())  # 相同ID保持首次失败，不能隐式重试。
        self.assertEqual(self.media.poll("test-1").status, "FAILED")
        self.media.submit(self.request(request_id="retry-2"))
        self.assertEqual(wait_receipt(self.media, "retry-2").status, "SAVED")

    def test_single_reader_thread_owns_camera(self):
        class Camera:
            def __init__(self):
                self.readers = set()
                self.start_count = self.stop_count = 0
                self.images = queue.Queue()
                self.images.put(np.zeros((100, 200, 3), np.uint8))
            def start_video_stream(self, display):
                self.start_count += 1
                return True
            def read_cv2_image(self, strategy, timeout):
                self.readers.add(threading.get_ident())
                return self.images.get(timeout=0.02)
            def stop_video_stream(self):
                self.stop_count += 1
        camera = Camera()
        media = MediaService(self.cfg, self.temp.name, cv2_module=self.cv2)
        media.start(camera, "camera-test")
        self.addCleanup(media.close)
        end = time.monotonic() + 1
        while media.latest(1) is None and time.monotonic() < end:
            time.sleep(0.005)
        self.assertIsNotNone(media.latest(1))
        self.assertEqual(len(camera.readers), 1)
        self.assertNotIn(threading.get_ident(), camera.readers)
        media.close()
        media.close()
        self.assertEqual((camera.start_count, camera.stop_count), (1, 1))

    def test_real_opencv_writes_decodable_complete_png(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("真实OpenCV未安装；其他媒体测试使用注入写盘器")
        media = MediaService(self.cfg, self.temp.name)
        media.start(None, "real-opencv")
        self.addCleanup(media.close)
        req = self.request(run_id="real-opencv")
        media.submit(req)
        receipt = wait_receipt(media, req.request_id)
        self.assertEqual(receipt.status, "SAVED", receipt.error)
        decoded = cv2.imread(receipt.image_path)
        self.assertEqual(decoded.shape, req.frame.image.shape)
        self.assertGreater(int(decoded.sum()), 0)

    def test_readonly_frame_and_same_frame_age(self):
        frame = self.media.publish_frame(np.zeros((10, 20, 3), np.uint8))
        with self.assertRaises(ValueError):
            frame.image.setflags(write=True)
        self.clock.now += 0.1
        self.assertIs(self.media.latest(0.3), frame)
        self.clock.now += 0.3
        self.assertIsNone(self.media.latest(0.3))
        self.assertEqual(frame.received_at, 100)

    def test_unknown_request_and_utc_log(self):
        self.assertEqual(self.media.poll("unknown").error, "UNKNOWN_REQUEST")
        self.media.log_event({"event": "test_event"})
        self.media.close()
        events = [json.loads(line) for line in (Path(self.temp.name) / "run-test" / "events.jsonl").read_text().splitlines()]
        self.assertTrue(events[-1]["utc"].endswith("+00:00"))
        self.assertEqual(events[-1]["event"], "test_event")

    def test_replay_retry_after_invalid_event_starts_with_a_clean_timeline(self):
        manifest = Path(self.temp.name) / "replay.json"
        replay = ReplayMediaService(self.cfg, manifest, self.temp.name, clock=self.clock, cv2_module=self.cv2)
        self.addCleanup(replay.close)
        manifest.write_text(json.dumps({"frames": [{"t": 0, "image": "bad.png", "frame_id": 8}],
                                        "events": [{"t": 1, "event": "old"}, {"t": 0}]}))
        with self.assertRaisesRegex(ValueError, "BAD_REPLAY_EVENT_ORDER"):
            replay.start(None, "bad")
        manifest.write_text(json.dumps({"frames": [{"t": 0, "image": "ok.png", "frame_id": 1}]}))
        replay.start(None, "retry")
        self.assertEqual(replay.latest(0.3).frame_id, 1)
        self.clock.now += 1
        self.assertEqual(replay.poll_events(), ())
        self.assertTrue(replay.ended)

    def test_replay_rejects_boolean_ids_before_starting(self):
        manifest = Path(self.temp.name) / "replay.json"
        manifest.write_text(json.dumps({"frames": [{"t": 0, "image": "a.png", "frame_id": True}]}))
        replay = ReplayMediaService(self.cfg, manifest, self.temp.name, clock=self.clock, cv2_module=self.cv2)
        self.addCleanup(replay.close)
        with self.assertRaisesRegex(ValueError, "BAD_REPLAY_FRAME_ORDER"):
            replay.start(None, "bad-id")

    def test_replay_schedules_numeric_text_without_rewriting_the_event(self):
        manifest = Path(self.temp.name) / "replay.json"
        event = {"t": "0.5", "event": "red_stop"}
        manifest.write_text(json.dumps({"frames": [{"t": 0, "image": "a.png"}], "events": [event]}))
        replay = ReplayMediaService(self.cfg, manifest, self.temp.name, clock=self.clock, cv2_module=self.cv2)
        self.addCleanup(replay.close)
        replay.start(None, "string-time")
        self.assertEqual(replay.poll_events(), ())
        self.clock.now += 0.5
        self.assertEqual(replay.poll_events(), (event,))
        self.assertEqual(replay.poll_events(), ())

    def test_replay_retains_timing_and_events(self):
        manifest = Path(self.temp.name) / "replay.json"
        manifest.write_text(json.dumps({"frames": [{"t": 0, "image": "a.png", "frame_id": 4},
                                                    {"t": 1, "image": "b.png", "frame_id": 8}],
                                        "events": [{"t": 0.5, "event": "red_stop"}]}))
        replay = ReplayMediaService(self.cfg, manifest, self.temp.name, clock=self.clock, cv2_module=self.cv2)
        replay.start(None, "replay-test")
        self.addCleanup(replay.close)
        self.assertEqual(replay.latest(0.3).frame_id, 4)
        self.clock.now += 0.5
        with self.assertRaisesRegex(RuntimeError, "MEDIA_ALREADY_STARTED_OR_CLOSED"):
            replay.start(None, "duplicate")
        self.assertIsNone(replay.latest(0.3))
        self.assertEqual(replay.poll_events()[0]["event"], "red_stop")
        self.assertEqual(replay.poll_events(), ())
        self.clock.now += 0.5
        self.assertEqual(replay.latest(0.3).received_at, 101)
        self.clock.now += 1
        self.assertIsNone(replay.latest(0.3))
        self.assertTrue(replay.ended)


if __name__ == "__main__":
    unittest.main()
