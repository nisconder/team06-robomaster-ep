"""本组员的采集优化验收：脚本相机和事件，不连接硬件、不实际sleep。"""
from collections import deque
from pathlib import Path
import queue
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from contracts import EvidenceReceipt
from media_service import MediaService


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class ScriptStopEvent:
    """替代真实Event等待；on_wait确定性模拟等待期间关闭或时间流逝。"""
    def __init__(self, on_wait=None):
        self.stopped = False
        self.waits = []
        self.on_wait = on_wait

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True

    def wait(self, timeout):
        self.waits.append(timeout)
        if self.on_wait is not None:
            self.on_wait(self)
        return self.stopped


class ScriptCamera:
    def __init__(self, steps):
        self.steps = deque(steps)
        self.calls = []

    def read_cv2_image(self, **kwargs):
        self.calls.append(kwargs)
        if not self.steps:
            raise AssertionError("UNEXPECTED_EXTRA_CAMERA_READ")
        step = self.steps.popleft()
        if isinstance(step, Exception):
            raise step
        return step() if callable(step) else step


class CaptureOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.media = MediaService(Config(), clock=self.clock)
        # 隔离读流循环，不启动写盘线程；模拟start已建立的active状态。
        self.media._active = True
        self.image = np.zeros((12, 20, 3), dtype=np.uint8)

    def run_reader(self, steps, event):
        camera = ScriptCamera(steps)
        self.media._camera = camera
        self.media._capture_stop = event
        self.media._reader_loop()
        self.assertIsNone(self.media.fault)
        self.assertTrue(all(call == {"strategy": "newest", "timeout": 0.2}
                            for call in camera.calls))
        return camera

    def test_none_wait_can_be_interrupted_without_another_read(self):
        event = ScriptStopEvent(on_wait=lambda stop: stop.set())
        camera = self.run_reader([None], event)
        self.assertEqual(event.waits, [0.01])
        self.assertEqual(len(camera.calls), 1)
        self.assertIsNone(self.media.latest(0.3))
        self.assertEqual(self.media._last_frame_id, -1)

    def test_immediate_empty_wait_can_be_interrupted_without_another_read(self):
        event = ScriptStopEvent(on_wait=lambda stop: stop.set())
        camera = self.run_reader([queue.Empty()], event)
        self.assertEqual(event.waits, [0.01])
        self.assertEqual(len(camera.calls), 1)
        self.assertIsNone(self.media.latest(0.3))
        self.assertEqual(self.media._last_frame_id, -1)

    def test_valid_frames_publish_immediately_without_backoff(self):
        event = ScriptStopEvent()

        def finish():
            event.set()
            return None

        second = np.full_like(self.image, 42)
        self.run_reader([self.image, second, finish], event)
        frame = self.media.latest(0.3)
        self.assertEqual(event.waits, [])
        self.assertEqual(frame.frame_id, 1)
        self.assertEqual(frame.received_at, 100.0)
        second[:] = 99
        self.assertTrue(np.all(frame.image == 42))
        self.assertFalse(frame.image.flags.writeable)

    def test_frame_returned_after_close_signal_does_not_replace_cache(self):
        old = self.media.publish_frame(self.image)
        event = ScriptStopEvent()

        def late_frame():
            event.set()
            return np.full_like(self.image, 255)

        camera = self.run_reader([late_frame], event)
        self.assertIs(self.media.latest(0.3), old)
        self.assertEqual(self.media._last_frame_id, old.frame_id)
        self.assertEqual(len(camera.calls), 1)
        self.assertEqual(event.waits, [])

    def test_empty_reads_do_not_refresh_old_frame_or_frame_id(self):
        old = self.media.publish_frame(self.image)

        def advance_and_stop(event):
            self.clock.now += 0.2
            if len(event.waits) == 2:
                event.set()

        event = ScriptStopEvent(on_wait=advance_and_stop)
        self.run_reader([None, queue.Empty()], event)
        self.assertEqual(event.waits, [0.01, 0.01])
        self.assertIs(self.media._latest, old)
        self.assertEqual(old.received_at, 100.0)
        self.assertEqual(self.media._last_frame_id, old.frame_id)
        self.assertIsNone(self.media.latest(0.3))

    def test_empty_read_can_recover_to_a_new_valid_frame(self):
        event = ScriptStopEvent()

        def recovered_frame():
            self.clock.now += 0.1
            return self.image

        def finish():
            event.set()
            return None

        self.run_reader([None, queue.Empty(), recovered_frame, finish], event)
        frame = self.media.latest(0.3)
        self.assertEqual(event.waits, [0.01, 0.01])
        self.assertEqual(frame.frame_id, 0)
        self.assertEqual(frame.received_at, self.clock())
        self.assertEqual(frame.image.shape, self.image.shape)

    def test_false_video_stop_records_fault_and_finishes_remaining_cleanup(self):
        calls = []

        def stop_video():
            calls.append("video_stop")
            return False

        self.media._camera = SimpleNamespace(stop_video_stream=stop_video)
        self.media._stream_started = True
        self.media._reader = SimpleNamespace(
            join=lambda timeout: calls.append("reader_join"), is_alive=lambda: False)
        self.media._writer = SimpleNamespace(
            join=lambda timeout: calls.append("writer_join"), is_alive=lambda: False)
        self.media._receipts["pending"] = EvidenceReceipt("pending", "PENDING", None, None)
        self.media.close()
        self.media.close()
        self.assertEqual(self.media.fault, "VIDEO_STOP_FAILED:SDK_RETURNED_FALSE")
        self.assertEqual(calls, ["video_stop", "reader_join", "writer_join"])
        self.assertTrue(self.media._capture_stop.is_set())
        self.assertTrue(self.media._writer_stop.is_set())
        self.assertTrue(self.media._closed)
        self.assertFalse(self.media._active)
        self.assertEqual(self.media.poll("pending").status, "FAILED")

    def test_false_video_stop_preserves_an_earlier_fault(self):
        self.media._camera = SimpleNamespace(stop_video_stream=lambda: False)
        self.media._stream_started = True
        self.media.fault = "VIDEO_READ_FAILED:first_failure"
        self.media.close()
        self.assertEqual(self.media.fault, "VIDEO_READ_FAILED:first_failure")
        self.assertTrue(self.media._closed)

    def test_successful_video_stop_does_not_report_a_fault(self):
        self.media._camera = SimpleNamespace(stop_video_stream=lambda: True)
        self.media._stream_started = True
        self.media.close()
        self.assertIsNone(self.media.fault)
        self.assertTrue(self.media._closed)

    def test_actual_sdk_converts_disconnect_exception_to_false_and_media_records_it(self):
        try:
            from robomaster.camera import EPCamera
            from robomaster.media import LiveView
        except ImportError:
            self.skipTest("此解释器未安装原厂SDK；其它关闭测试仍运行")

        def disconnect():
            raise RuntimeError("synthetic disconnect failure")

        # 调用真实SDK的关闭实现，但只传内存对象，不创建SDK机器人、socket或线程。
        live = SimpleNamespace(_video_streaming=True, _displaying=False,
                               _video_stream_conn=SimpleNamespace(disconnect=disconnect))
        camera = SimpleNamespace(_video_enable=True, _audio_enable=False,
            _video_stream=lambda flag: True, _stream_sdk=lambda flag: True,
            _liveview=SimpleNamespace(stop_video_stream=lambda: LiveView.stop_video_stream(live)))
        camera.stop_video_stream = lambda: EPCamera.stop_video_stream(camera)
        self.media._camera = camera
        self.media._stream_started = True
        self.media.close()
        self.assertFalse(live._video_streaming)
        self.assertFalse(camera._video_enable)
        self.assertEqual(self.media.fault, "VIDEO_STOP_FAILED:SDK_RETURNED_FALSE")
        self.assertTrue(self.media._closed)


if __name__ == "__main__":
    unittest.main()
