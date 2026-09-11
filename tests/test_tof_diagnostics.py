"""ToF纯快照诊断：不创建RobotIO，不读写文件，不连接SDK。"""
from dataclasses import replace
import json
import unittest

import numpy as np

from config import Config
from tof_diagnostics import build_tof_diagnostics, concise_tof_summary, measurement_advice


class BadRepr:
    def __repr__(self):
        raise ValueError("synthetic repr failure")


class TofDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config(), tof_auto_min_m=.05, tof_auto_max_m=10., range_max_age_s=.3)

    def report(self, payload, stamp=10., seq=7, now=10.1, **kwargs):
        report = build_tof_diagnostics(self.config, {"distance": (payload, stamp, seq)}, now, **kwargs)
        json.dumps(report, allow_nan=False, ensure_ascii=False)
        return report

    def test_no_callback_and_all_required_classifications(self):
        report = build_tof_diagnostics(self.config, {}, 10.)
        self.assertEqual(report["status"], "NO_CALLBACK")
        self.assertEqual(report["callback_count"], 0)
        cases = [([0, 500, 0], "MALFORMED"),
                 ([0, 0, 0, 0], "NO_VALUE_IN_RANGE"),
                 ([0, 500, 0, 0], "VALID_VALUE"),
                 ([600, 500, 0, 0], "MULTIPLE_CHANNELS")]
        for payload, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(self.report(payload)["status"], expected)
        self.assertEqual(self.report([0, 500, 0, 0], stamp=9.)["status"], "STALE")

    def test_slot_reasons_and_conversion_keep_invalid_distances_invalid(self):
        cases = [(False, "NON_NUMERIC", None), ("500", "NON_NUMERIC", None),
                 (float("nan"), "NON_FINITE", None), (float("inf"), "NON_FINITE", None),
                 (0, "NON_POSITIVE", 0.), (-10, "NON_POSITIVE", -.01),
                 (49, "BELOW_MIN", .049), (10001, "ABOVE_MAX", 10.001),
                 (500, "VALID", .5)]
        for value, status, meters in cases:
            with self.subTest(status=status, value=value):
                report = self.report([value, 0, 0, 0])
                slot = report["slots"][0]
                self.assertEqual(slot["status"], status)
                if meters is None:
                    self.assertIsNone(slot["distance_m"])
                else:
                    self.assertAlmostEqual(slot["distance_m"], meters)
                self.assertEqual(report["status"], "VALID_VALUE" if status == "VALID" else "NO_VALUE_IN_RANGE")
                self.assertNotIn("direction", slot)
                self.assertNotIn("physical_id", slot)

    def test_minimum_and_maximum_are_inclusive(self):
        for value in (50, 10000):
            with self.subTest(value=value):
                self.assertEqual(self.report([value, 0, 0, 0])["status"], "VALID_VALUE")

    def test_65534_and_65535_are_raw_out_of_range_codes_not_meter_measurements(self):
        for value in (65534, 65535):
            with self.subTest(value=value):
                report = self.report([value, 0, 0, 0])
                slot = report["slots"][0]
                self.assertEqual(report["status"], "NO_VALUE_IN_RANGE")
                self.assertEqual(slot["status"], "ABOVE_MAX")
                self.assertEqual(slot["raw_mm"], value)
                self.assertIsNone(slot["distance_m"])
                self.assertIn("0x{:04X}".format(value), slot["reason"])
                self.assertIn("没有有效测量；含义未确认", slot["reason"])
                self.assertNotIn("65.53", concise_tof_summary(report))
                relaxed = build_tof_diagnostics(replace(self.config, tof_auto_max_m=100.),
                    {"distance": ([value, 0, 0, 0], 10., 7)}, 10.1)
                self.assertEqual(relaxed["status"], "NO_VALUE_IN_RANGE")
                self.assertIsNone(relaxed["slots"][0]["distance_m"])

    def test_new_out_of_range_feedback_gets_stationary_preview_measurement_advice(self):
        for value in (65534, 65535, 10001, 49):
            with self.subTest(value=value):
                report = self.report([value, 0, 0, 0])
                advice = measurement_advice(report)
                self.assertIn("原地零动作预览", advice)
                self.assertIn("哑光白纸板", advice)
                self.assertIn("0.5–1米", advice)
                self.assertIn("不要运行会自动开始任务的main.py", advice)
        reports = [None, {}, self.report([0, 0, 0, 0]), self.report([500, 0, 0, 0]),
                   self.report([65534, 0, 0, 0], stamp=9.),
                   build_tof_diagnostics(self.config, {}, 10.1)]
        for report in reports:
            self.assertEqual(measurement_advice(report), "")

    def test_numpy_int_and_float32_do_not_appear_valid_when_robot_io_rejects_them(self):
        for value in (np.int32(500), np.int64(500), np.float32(500), np.bool_(True)):
            with self.subTest(value_type=type(value).__name__):
                report = self.report([value, 0, 0, 0])
                self.assertEqual(report["status"], "NO_VALUE_IN_RANGE")
                self.assertEqual(report["slots"][0]["status"], "NON_NUMERIC")
                self.assertIn("不支持的数值类型", report["slots"][0]["reason"])
                self.assertIsNone(report["slots"][0]["distance_m"])
        # np.float64在当前Python/NumPy中属于float子类，与RobotIO的isinstance语义相同。
        for value in (500, 500., np.float64(500)):
            with self.subTest(value_type=type(value).__name__):
                report = self.report([value, 0, 0, 0])
                self.assertEqual(report["status"], "VALID_VALUE")
                self.assertEqual(report["slots"][0]["distance_m"], .5)

    def test_sequence_age_payload_shape_and_other_feedback_are_reported(self):
        payload = [0, 1234, 0, 0]
        raw = {"distance": (payload, 10., 24), "attitude": ((0., 0., 0.), 10.02, 31),
               "velocity": ((0.,) * 6, 10.05, 22), "malformed": None}
        report = build_tof_diagnostics(self.config, raw, 10.1, reason="AUTO_TOF_NO_VALID_CHANNEL")
        self.assertEqual(report["callback_count"], 24)
        self.assertEqual(report["raw"], payload)
        self.assertEqual(report["raw_type"], "list")
        self.assertEqual(report["raw_length"], 4)
        self.assertAlmostEqual(report["age_s"], .1)
        self.assertEqual(report["feedback"]["attitude"]["seq"], 31)
        self.assertAlmostEqual(report["feedback"]["velocity"]["age_s"], .05)
        self.assertEqual(report["feedback"]["malformed"]["status"], "MALFORMED")
        self.assertIs(raw["distance"][0], payload)
        self.assertEqual(payload, [0, 1234, 0, 0])

    def test_stale_or_future_timestamps_never_become_valid_values(self):
        for stamp in (9., 11.):
            with self.subTest(stamp=stamp):
                report = self.report([0, 500, 0, 0], stamp=stamp)
                self.assertEqual(report["status"], "STALE")
                self.assertEqual(report["slots"][1]["status"], "VALID")
        for stamp in (float("nan"), None, True):
            with self.subTest(stamp=stamp):
                self.assertEqual(self.report([0, 500, 0, 0], stamp=stamp)["status"], "MALFORMED")

    def test_malformed_payload_or_cache_does_not_crash(self):
        for payload in (None, "0000", {"distance": 500}, np.array([0, 500, 0, 0]), BadRepr()):
            with self.subTest(payload_type=type(payload).__name__):
                self.assertEqual(self.report(payload)["status"], "MALFORMED")
        for raw in (None, [0, 500, 0, 0], {"distance": [0, 1]}, {"distance": BadRepr()}):
            with self.subTest(raw_type=type(raw).__name__):
                report = build_tof_diagnostics(self.config, raw, 10.)
                self.assertEqual(report["status"], "MALFORMED")
                json.dumps(report, allow_nan=False)
        for seq in (None, True, float("nan"), -1):
            self.assertEqual(self.report([0, 500, 0, 0], seq=seq)["status"], "MALFORMED")

    def test_nonfinite_and_complex_sdk_status_is_strict_json_safe_and_bounded(self):
        cyclic = []
        cyclic.append(cyclic)
        status = {"version": None, "nan": float("nan"), "infinity": np.float64("inf"),
                  "complex": 2+3j, "cycle": cyclic, "bad_repr": BadRepr(),
                  "long": "x" * 10000, "bytes": b"x" * 10000}
        report = self.report([np.int64(500), np.bool_(True), complex(1, 2), float("nan")],
                             sdk_status=status)
        encoded = json.dumps(report, allow_nan=False)
        self.assertLess(len(encoded), 5000)
        self.assertIsNone(report["slots"][0]["distance_m"])
        self.assertIsNone(report["slots"][1]["distance_m"])
        self.assertIs(report["sdk_status"]["version"], None)
        self.assertEqual(len(cyclic), 1)
        self.assertIs(cyclic[0], cyclic)

    def test_chinese_summary_includes_raw_count_age_and_classification(self):
        summary = concise_tof_summary(self.report([0, 0, 0, 0]))
        self.assertIn("7次", summary)
        self.assertIn("[0, 0, 0, 0]", summary)
        self.assertIn("0.100秒", summary)
        self.assertIn("NO_VALUE_IN_RANGE", summary)
        self.assertIn("已收到反馈，但没有有效测量", summary)
        self.assertIn("距离不是正数", summary)
        for report in ({}, None, {"slots": None}, {"slots": [{}]}):
            self.assertIsInstance(concise_tof_summary(report), str)


if __name__ == "__main__":
    unittest.main()
