"""ToF 原始值只作预览诊断；全部假硬件和合成像素，不连接机器人。"""
import contextlib
from dataclasses import replace
import io as text_io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from config import Config
from contracts import Frame, GimbalPose, Sample, Telemetry, ZERO
from robot_io import FakeRobotIO
from tof_diagnostics import build_tof_diagnostics
from test_member_live import Clock, MemoryMedia
import member_test


def diagnostic(raw=(0, 0, 65534, 0), now=10.0, sequence=1):
    return build_tof_diagnostics(Config(), {"distance": (list(raw), now, sequence)}, now)


class PreviewToFDisplayTests(unittest.TestCase):
    def test_one_second_rate_limit_applies_to_getter_and_output_hint_once(self):
        display = member_test.PreviewToFDisplay()
        io = SimpleNamespace(latest_tof_diagnostics=Mock(return_value=diagnostic()))
        output = text_io.StringIO()
        with contextlib.redirect_stdout(output):
            for now in (10., 10.1, 10.8, 10.99, 11., 11.9, 12.):
                display.update(io, now)
        self.assertEqual(io.latest_tof_diagnostics.call_count, 3)
        self.assertEqual(output.getvalue().count("ToF回调"), 3)
        self.assertEqual(output.getvalue().count("哑光浅色纸板"), 1)
        self.assertIn("0.5–1米", output.getvalue())
        self.assertIn("不能据此判断前方无障碍", output.getvalue())
        self.assertIn("65534", display.line)
        self.assertIn("NO_VALUE_IN_RANGE", display.line)
        self.assertTrue(display.line.isascii())

    def test_fresh_diagnostics_replace_previous_status_after_interval(self):
        display = member_test.PreviewToFDisplay()
        io = SimpleNamespace(latest_tof_diagnostics=Mock(side_effect=[diagnostic(), diagnostic((800, 0, 0, 0))]))
        with contextlib.redirect_stdout(text_io.StringIO()):
            first = display.update(io, 10.)
            second = display.update(io, 11.)
        self.assertIn("65534", first)
        self.assertIn("800", second)
        self.assertIn("VALID_VALUE", second)

    def test_media_event_keeps_report_and_is_limited_to_one_request_per_second(self):
        display = member_test.PreviewToFDisplay()
        report = diagnostic()
        io = SimpleNamespace(latest_tof_diagnostics=Mock(return_value=report))
        media = SimpleNamespace(log_event=Mock())
        with contextlib.redirect_stdout(text_io.StringIO()):
            for now in (10., 10.01, 10.99, 11., 11.4, 12.):
                display.update(io, now, media=media)
        self.assertEqual(media.log_event.call_count, 3)
        self.assertEqual(io.latest_tof_diagnostics.call_count, 3)
        for call in media.log_event.call_args_list:
            event = call[0][0]
            self.assertEqual(event["event"], "tof_preview")
            self.assertEqual(event["tof"], report)
            self.assertEqual(event["tof"]["raw"], [0, 0, 65534, 0])
            self.assertEqual(event["tof"]["age_s"], 0.)
            self.assertEqual(event["tof"]["status"], "NO_VALUE_IN_RANGE")

    def test_media_logging_failure_does_not_interrupt_or_replace_diagnostic(self):
        display = member_test.PreviewToFDisplay()
        io = SimpleNamespace(latest_tof_diagnostics=Mock(return_value=diagnostic()))
        media = SimpleNamespace(log_event=Mock(side_effect=OSError("disk unavailable")))
        output = text_io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertIn("65534", display.update(io, 10., media=media))
            self.assertIn("65534", display.update(io, 10.1, media=media))
            self.assertIn("65534", display.update(io, 11., media=media))
        self.assertEqual(media.log_event.call_count, 2)
        self.assertIn("日志写入失败", output.getvalue())
        self.assertEqual(output.getvalue().count("ToF回调"), 2)

    def test_missing_getter_exception_and_malformed_snapshot_do_not_raise(self):
        for source in (object(), SimpleNamespace(latest_tof_diagnostics=Mock(side_effect=RuntimeError("fault"))),
                       SimpleNamespace(latest_tof_diagnostics=Mock(return_value=None))):
            with self.subTest(source=type(source).__name__), contextlib.redirect_stdout(text_io.StringIO()):
                display = member_test.PreviewToFDisplay()
                line = display.update(source, 10.)
                self.assertIn("TOF", line)
                self.assertIsInstance(display.update(source, 10.1), str)

    def test_console_failure_does_not_break_diagnostic_or_preview(self):
        display = member_test.PreviewToFDisplay()
        io = SimpleNamespace(latest_tof_diagnostics=Mock(return_value=diagnostic()))
        with patch("builtins.print", side_effect=OSError("closed stdout")):
            self.assertIn("65534", display.update(io, 10.))

    def test_window_tof_text_ascii_and_original_image_unchanged(self):
        image = np.zeros((240, 320, 3), np.uint8)
        image.setflags(write=False)
        frame = Frame(1, 10., image)
        before = image.tobytes()
        session = SimpleNamespace(lights=(), state="PREVIEW", reason="ZERO_COMMAND",
                                  clock=lambda: 10., last_motion=ZERO, displacement=0., drive=False)
        display = member_test.PreviewToFDisplay()
        source = SimpleNamespace(latest_tof_diagnostics=lambda: {"raw": ["异常", 65534], "status": "未知"})
        with contextlib.redirect_stdout(text_io.StringIO()):
            line = display.update(source, 10.)
        with patch.object(cv2, "putText") as put, patch.object(cv2, "imshow") as show:
            member_test._show(cv2, session, frame, tof_line=line)
        texts = [call[0][1] for call in put.call_args_list]
        self.assertIn(line, texts)
        self.assertTrue(all(text.isascii() for text in texts))
        self.assertEqual(image.tobytes(), before)
        self.assertIsNot(show.call_args[0][1], image)


class PreviewToFRunTests(unittest.TestCase):
    def run_gui(self, *, drive=False, diagnostic_error=False, missing_getter=False):
        clock = Clock()
        mounts = {0: {"direction": "FRONT", "scale_to_m": .001, "min_m": .05, "max_m": 10.}}
        config = replace(Config(), tof_mounts=mounts if drive else {})
        captured = []
        views = []

        class RunIO(FakeRobotIO):
            diagnostics_called = 0

            def latest_telemetry(self):
                stamp = clock()
                return Telemetry({0: Sample(1.5 if drive else None, stamp, drive)},
                    Sample((0., 0., 0.), stamp, True), Sample((0., 0., 0.), stamp, True),
                    Sample(GimbalPose(0., -15.), stamp, True))

            def latest_tof_diagnostics(self):
                self.diagnostics_called += 1
                if drive:
                    raise AssertionError("drive不应查询预览诊断")
                if diagnostic_error:
                    raise RuntimeError("synthetic diagnostic failure")
                return diagnostic(now=clock(), sequence=media.index)

        class RunMedia(MemoryMedia):
            def __init__(self):
                super().__init__()
                self.index = 0
                self.closed = False

            def start(self, camera, run_id):
                pass

            def latest(self, max_age_s):
                self.index += 1
                clock.now += .1
                image = np.zeros((240, 320, 3), np.uint8)
                if not drive and 2 <= self.index <= 7:
                    cv2.circle(image, (150, 80), 14, (0, 0, 255), -1)
                image.setflags(write=False)
                return Frame(self.index, clock(), image)

            def close(self):
                self.closed = True

        io = RunIO(config, clock=clock)
        if missing_getter:
            io.latest_tof_diagnostics = None
        media = RunMedia()
        real_session = member_test.MemberSession

        def session_factory(*args, **kwargs):
            session = real_session(*args, clock=clock, **kwargs)
            captured.append(session)
            return session

        def show(_, session, frame, tof_line=None):
            views.append((session.state, session.armed, session.done, tof_line))

        keys = iter([32] + [-1] * 19 + [ord("q")])
        output = text_io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(member_test, "RobotIO", return_value=io))
            stack.enter_context(patch.object(member_test, "MediaService", return_value=media))
            stack.enter_context(patch.object(member_test, "MemberSession", side_effect=session_factory))
            stack.enter_context(patch.object(member_test, "_show", side_effect=show))
            stack.enter_context(patch.object(member_test.time, "monotonic", side_effect=clock))
            stack.enter_context(patch.object(member_test.time, "sleep"))
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=lambda _: next(keys)))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            stack.enter_context(patch.object(cv2, "destroyAllWindows"))
            stack.enter_context(contextlib.redirect_stdout(output))
            self.assertEqual(member_test.run_test(config, drive=drive), "USER_STOP")
        self.assertEqual(media.index, 21)
        self.assertTrue(media.closed)
        self.assertTrue(captured[0]._ready)
        return io, captured[0], views, output.getvalue(), media

    def test_65534_preview_stays_alive_red_stop_release_and_space_never_arms(self):
        io, session, views, output, media = self.run_gui()
        self.assertTrue(all(command == ZERO for _, command, _ in io.commands))
        self.assertTrue(all(not armed and not done for _, armed, done, _ in views))
        self.assertIn("RED_STOP", [state for state, _, _, _ in views])
        self.assertIn("RELEASED", [state for state, _, _, _ in views])
        self.assertIn("PREVIEW", [state for state, _, _, _ in views])
        self.assertIn("member_red_release", [event["event"] for event in media.events])
        self.assertEqual(output.count("哑光浅色纸板"), 1)
        self.assertGreaterEqual(io.diagnostics_called, 2)
        self.assertLessEqual(io.diagnostics_called, 3)
        saved_diagnostics = [event for event in media.events if event["event"] == "tof_preview"]
        self.assertEqual(len(saved_diagnostics), io.diagnostics_called)
        self.assertTrue(all(event["tof"]["raw"] == [0, 0, 65534, 0] for event in saved_diagnostics))

    def test_diagnostic_getter_failure_does_not_end_preview_or_disable_red_logic(self):
        io, session, views, output, media = self.run_gui(diagnostic_error=True)
        self.assertTrue(all(command == ZERO for _, command, _ in io.commands))
        self.assertIn("RED_STOP", [state for state, _, _, _ in views])
        self.assertIn("RELEASED", [state for state, _, _, _ in views])
        self.assertIn("读取诊断失败", output)

    def test_fake_io_without_getter_remains_compatible(self):
        io, session, views, output, media = self.run_gui(missing_getter=True)
        self.assertTrue(all(command == ZERO for _, command, _ in io.commands))
        self.assertIn("没有诊断接口", output)
        self.assertIn("RELEASED", [state for state, _, _, _ in views])

    def test_drive_does_not_read_or_show_preview_diagnostics(self):
        io, session, views, output, media = self.run_gui(drive=True)
        self.assertEqual(io.diagnostics_called, 0)
        self.assertTrue(all(line is None for _, _, _, line in views))
        self.assertTrue(any(command.forward_mps > 0 for _, command, _ in io.commands))
        self.assertNotIn("[ToF诊断]", output)


if __name__ == "__main__":
    unittest.main()
