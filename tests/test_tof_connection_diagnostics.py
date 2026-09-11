"""连接失败后仍保留ToF原始证据；FakeEP，不创建网络或运动。"""
import json
from concurrent.futures import Future
from types import SimpleNamespace
import unittest

from robot_io import RobotIOError
import test_stock_hardware as hardware
from test_stock_hardware import reading


class ToFConnectionDiagnosticsTests(unittest.TestCase):
    def fixture(self, readings):
        # 复用原装硬件测试的注入设施，不继承其测试方法。
        fixture = hardware.StockHardwareTests()
        result = fixture.make_io(readings)
        self.addCleanup(fixture.doCleanups)
        return result

    def test_no_callback_is_distinguished_and_preserved_after_close(self):
        io, ep, clock, config = self.fixture([])
        with self.assertRaisesRegex(RobotIOError, "AUTO_TOF_NO_VALID_CHANNEL"):
            io.connect(config)
        report = io.connection_diagnostics
        self.assertEqual(report["status"], "NO_CALLBACK")
        self.assertEqual(report["callback_count"], 0)
        self.assertTrue(report["subscription_results"]["distance"])
        self.assertGreater(report["feedback"]["gimbal"]["seq"], 0)
        self.assertEqual(io._raw, {})
        self.assertIsNone(io._ep)
        io.close()
        self.assertEqual(io.connection_diagnostics, report)
        json.dumps(report, allow_nan=False)

    def test_invalid_values_report_actual_values_not_missing_hardware(self):
        payload = (0, 65535, 12, 10001)
        io, ep, clock, config = self.fixture([payload] * 3)
        with self.assertRaises(RobotIOError):
            io.connect(config)
        report = io.connection_diagnostics
        self.assertEqual(report["status"], "NO_VALUE_IN_RANGE")
        self.assertEqual(report["callback_count"], 3)
        self.assertEqual(list(report["raw"]), list(payload))
        self.assertEqual(len(report["slots"]), 4)
        self.assertTrue(all(slot["status"] != "VALID" for slot in report["slots"]))
        self.assertEqual(io.effective_config.tof_mounts, {})
        json.dumps(report, allow_nan=False)

    def test_success_records_actual_channel_and_copy_cannot_mutate_internal_report(self):
        io, ep, clock, config = self.fixture([reading(2, 900)] * 3)
        io.connect(config)
        snapshot = io.connection_diagnostics
        self.assertEqual(snapshot["status"], "VALID_VALUE")
        self.assertEqual(snapshot["callback_count"], 3)
        self.assertEqual(snapshot["tof_frequency_hz"], 20)
        self.assertEqual(snapshot["auto_confirmation"]["candidate"], 2)
        snapshot["raw"][2] = 5000
        self.assertEqual(io.connection_diagnostics["raw"][2], 900)

    def test_dds_actual_thread_and_callback_exception_are_diagnostic_only(self):
        io, ep, clock, config = self.fixture([reading(0)] * 3)
        failed_task = Future()
        failed_task.set_exception(RuntimeError("SYNTHETIC_CALLBACK_ERROR"))
        subject = SimpleNamespace(_task=failed_task, _cmd_id=[1, 0, 0, 0],
                                  _direct=[0]*4, _flag=[7]*4, _distance=[900, 0, 0, 0])
        ep._modules = {"Subscriber": SimpleNamespace(
            _dispatcher_running=True, _dispatcher_thread=SimpleNamespace(is_alive=lambda: False),
            _publisher={"tof": SimpleNamespace(subject=subject)})}
        io.connect(config)
        report = io.connection_diagnostics
        self.assertFalse(report["sdk_status"]["dispatcher_alive"])
        self.assertIn("SYNTHETIC_CALLBACK_ERROR", report["sdk_status"]["callback_exception"])
        self.assertEqual(report["sdk_status"]["tof_subject_raw"]["_flag"], [7]*4)
        # 状态字节不参与有效性判断，保留真实回调的1800mm，不拿subject里900冒充。
        self.assertEqual(report["raw"][0], 1800)
        self.assertEqual(io.effective_config.tof_mounts[0]["direction"], "FRONT")

    def test_reported_65534_has_distinct_measurement_error_and_stays_invalid(self):
        io, ep, clock, config = self.fixture([(65534, 0, 0, 0)] * 3)
        with self.assertRaisesRegex(RobotIOError, "TOF_NO_VALID_MEASUREMENT"):
            io.connect(config)
        report = io.connection_diagnostics
        self.assertEqual(report["callback_count"], 3)
        self.assertTrue(report["subscription_results"]["distance"])
        self.assertEqual(report["raw"], [65534, 0, 0, 0])
        self.assertIsNone(report["slots"][0]["distance_m"])
        self.assertIn("0xFFFE", report["slots"][0]["reason"])
        self.assertFalse(io._connected)

    def test_preview_with_65534_keeps_video_entry_available_but_rejects_motion(self):
        from contracts import Motion, ZERO
        io, ep, clock, config = self.fixture([(65534, 0, 0, 0)] * 3)
        self.assertTrue(io.connect_preview(config).has_gimbal)
        self.assertEqual(io.latest_tof_diagnostics()["raw"], [65534, 0, 0, 0])
        self.assertEqual(io.effective_config.tof_mounts, {})
        io.apply(ZERO, .3)
        with self.assertRaisesRegex(RobotIOError, "PREVIEW_MOTION_FORBIDDEN"):
            io.apply(Motion(.01, 0, 0), .3)

    def test_preview_optional_sensor_subscription_failure_does_not_prevent_zero_mode(self):
        from contracts import ZERO
        io, ep, clock, config = self.fixture([])
        ep.sensor.sub_distance = lambda **kwargs: False
        self.assertTrue(io.connect_preview(config).has_gimbal)
        self.assertIsNone(io.fault)
        self.assertFalse(io.connection_diagnostics["subscription_results"]["distance"])
        self.assertEqual(io.latest_tof_diagnostics()["status"], "NO_CALLBACK")
        io.apply(ZERO, .3)


if __name__ == "__main__":
    unittest.main()
