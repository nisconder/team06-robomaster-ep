"""SDK 0.1.1.68 的真实发送实现 + 内存传输；无网络、无真实 Robot 实例。"""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from contracts import Motion, ZERO
from robot_io import RobotIO, RobotIOError
from test_io_media import Clock, FakeEP

try:
    from robomaster import client as sdk_client, gimbal as sdk_gimbal, chassis as sdk_chassis, conn as sdk_conn, protocol as sdk_protocol
    from robomaster import robot as sdk_robot
except ImportError:
    sdk_client = sdk_gimbal = None


def real_sdk_gimbal_with_memory_transport():
    """绑定真正 Client 方法，仅把最终字节传输换成 list.append，不创建 socket。"""
    packets = []
    client = SimpleNamespace(_running=True, _has_sent=0, hostbyte=201,
                             _conn=SimpleNamespace(send=packets.append))
    for name in ("send", "send_msg", "send_sync_msg", "send_async_msg"):
        setattr(client, name, MethodType(getattr(sdk_client.Client, name), client))
    robot = SimpleNamespace(client=client, action_dispatcher=None)
    return sdk_gimbal.Gimbal(robot), packets


@unittest.skipIf(sdk_client is None, "需要本机课程 Python 3.8 的真实 RoboMaster SDK")
class ActualSDKSubmissionTests(unittest.TestCase):
    def make_io(self, *, real_chassis=False):
        cfg = replace(Config(), hardware_profile="custom", axes_verified=True,
                      tof_mounts={}, line_source="local", marker_source="local")
        clock = Clock()
        ep = FakeEP(clock)
        real_gimbal, packets = real_sdk_gimbal_with_memory_transport()
        # 运动发送路径是真的 SDK；仅连接和传感器回调使用可控离线输入。
        ep.gimbal.drive_speed = real_gimbal.drive_speed
        if real_chassis:
            feedback = ep.chassis
            chassis = sdk_chassis.Chassis(real_gimbal._robot)
            for name in ("sub_position", "unsub_position", "sub_attitude", "unsub_attitude",
                         "sub_velocity", "unsub_velocity"):
                setattr(chassis, name, getattr(feedback, name))
            ep.chassis = chassis
            close = ep.close
            def close_and_cancel_sdk_timer():
                chassis.stop()
                close()
            ep.close = close_and_cancel_sdk_timer
        io = RobotIO(robot_factory=lambda: ep, clock=clock)
        self.addCleanup(io.close)
        return io, ep, cfg, packets

    def test_actual_sdk_gimbal_successful_send_returns_none(self):
        gimbal, packets = real_sdk_gimbal_with_memory_transport()
        self.assertIsNone(gimbal.drive_speed(pitch_speed=0, yaw_speed=0))
        self.assertEqual(len(packets), 1)
        self.assertGreater(len(packets[0]), 0)

    def test_connect_accepts_actual_sdk_gimbal_none_and_still_requires_real_feedback(self):
        io, ep, cfg, packets = self.make_io()
        self.assertTrue(io.connect(cfg).has_gimbal)
        self.assertIsNone(io.fault)
        self.assertTrue(packets)
        self.assertEqual(io.latest_telemetry().velocity.value[:2], (.1, .2))

    def test_apply_accepts_actual_sdk_gimbal_none_without_inventing_ack(self):
        io, ep, cfg, packets = self.make_io()
        io.connect(cfg)
        before = len(packets)
        io.apply(Motion(.05, 0, 0, 2, 3), .3)
        self.assertIsNone(io.fault)
        self.assertEqual(len(packets), before + 1)
        self.assertEqual(ep.calls[-1][2]["x"], .05)
        self.assertEqual(io.latest_telemetry().velocity.value[:2], (.1, .2))

    def test_stop_accepts_actual_sdk_gimbal_none_and_close_remains_idempotent(self):
        io, ep, cfg, packets = self.make_io()
        io.connect(cfg)
        io.apply(Motion(0, 0, 0, 2, 3), .3)
        before = len(packets)
        io.stop_all()
        self.assertIsNone(io.fault)
        self.assertEqual(len(packets), before + 1)
        io.close()
        before = len(packets)
        io.close()
        self.assertEqual(len(packets), before)

    def test_gimbal_false_and_exception_still_fault_and_stop_chassis(self):
        for mode in ("false", "exception"):
            with self.subTest(mode=mode):
                io, ep, cfg, packets = self.make_io()
                io.connect(cfg)
                def fail(**kwargs):
                    if mode == "exception":
                        raise RuntimeError("INJECTED_GIMBAL_EXCEPTION")
                    return False
                ep.gimbal.drive_speed = fail
                with self.assertRaises(RobotIOError):
                    io.apply(Motion(0, 0, 0, 2, 3), .3)
                self.assertIsNotNone(io.fault)
                last_chassis = next(call for call in reversed(ep.calls) if call[:2] == ("chassis", "drive_speed"))
                self.assertEqual(last_chassis[2]["x"], 0)
                self.assertEqual(last_chassis[2]["y"], 0)
                self.assertEqual(last_chassis[2]["z"], 0)
                io.close()

    def test_other_unadapted_sync_operations_do_not_accept_none(self):
        io, ep, cfg, packets = self.make_io()
        ep.gimbal.sub_angle = lambda **kwargs: None
        with self.assertRaisesRegex(RobotIOError, "SUBSCRIBE_FAILED:gimbal"):
            io.connect(cfg)
        self.assertFalse(io._connected)

    def test_actual_sdk_unadapted_chassis_sends_packet_but_returns_false(self):
        gimbal, packets = real_sdk_gimbal_with_memory_transport()
        chassis = sdk_chassis.Chassis(gimbal._robot)
        self.assertIs(chassis.drive_speed(0, 0, 0), False)
        self.assertEqual(len(packets), 1)

    def test_real_sdk_chassis_and_gimbal_connect_apply_stop_close_without_network(self):
        io, ep, cfg, packets = self.make_io(real_chassis=True)
        with patch("socket.socket", side_effect=AssertionError("禁止创建真实网络连接")):
            self.assertTrue(io.connect(cfg).has_gimbal)
            self.assertIsNotNone(io._sdk_chassis_patch)
            before = len(packets)
            io.apply(Motion(.05, 0, 0, 2, 3), .3)
            self.assertEqual(len(packets), before + 2)
            self.assertTrue(ep.chassis._auto_timer.is_alive())
            self.assertIsNone(io.fault)
            before = len(packets)
            io.stop_all()
            self.assertEqual(len(packets), before + 2)
            self.assertIsNone(io.fault)
            io.close()
        self.assertNotIn("_send_sync_proto", vars(ep.chassis))
        self.assertIsNone(io._sdk_chassis_patch)

    def test_sdk_chassis_adapter_only_changes_speed_push_and_restores_prior_override(self):
        io, ep, cfg, packets = self.make_io(real_chassis=True)
        other_calls = []
        def existing_send(proto, target=None):
            other_calls.append((proto, target))
            return "OTHER_PROTO_RESULT"
        ep.chassis._send_sync_proto = existing_send
        io.connect(cfg)
        proto = sdk_protocol.ProtoGetVersion()
        self.assertEqual(ep.chassis._send_sync_proto(proto, 4), "OTHER_PROTO_RESULT")
        self.assertEqual(other_calls, [(proto, 4)])
        io.close()
        self.assertIs(ep.chassis._send_sync_proto, existing_send)
        io.connect(cfg)
        self.assertEqual(ep.chassis._send_sync_proto(proto, 8), "OTHER_PROTO_RESULT")
        io.close()
        self.assertIs(ep.chassis._send_sync_proto, existing_send)

    def test_chassis_explicit_false_or_exception_is_not_accepted_even_with_adapter(self):
        for mode in ("false", "exception"):
            with self.subTest(mode=mode):
                io, ep, cfg, packets = self.make_io(real_chassis=True)
                io.connect(cfg)
                def fail(proto, target=None):
                    if mode == "exception":
                        raise RuntimeError("INJECTED_CHASSIS_EXCEPTION")
                    return False
                ep.chassis._send_async_proto = fail
                with self.assertRaises(RobotIOError):
                    io.apply(Motion(.05, 0, 0), .3)
                self.assertIsNotNone(io.fault)
                io.close()

    def test_unadapted_fake_chassis_none_and_false_remain_failures(self):
        for value in (None, False):
            with self.subTest(value=value):
                io, ep, cfg, packets = self.make_io()
                ep.chassis.drive_speed = lambda **kwargs: value
                with self.assertRaisesRegex(RobotIOError, "CHASSIS_STOP_FAILED"):
                    io.connect(cfg)
                self.assertIsNone(io._sdk_chassis_patch)

    def test_json_ap_value_is_normalized_to_sdk_identity_constant(self):
        io, ep, cfg, packets = self.make_io()
        value = json.loads('{"conn_type":"ap"}')["conn_type"]
        self.assertEqual(value, sdk_conn.CONNECTION_WIFI_AP)
        self.assertIsNot(value, sdk_conn.CONNECTION_WIFI_AP)
        initialize = ep.initialize
        seen = []
        def initialize_with_sdk_identity_check(conn_type):
            self.assertIs(conn_type, sdk_conn.CONNECTION_WIFI_AP)
            seen.append(conn_type)
            return initialize(conn_type=conn_type)
        ep.initialize = initialize_with_sdk_identity_check
        io.connect(replace(cfg, conn_type=value))
        self.assertEqual(seen, ["ap"])

    def partial_sdk_robot(self, *, fail_client_close=False):
        # 仅 __del__ 去噪；Robot.close、Client.stop、Connection.close 全部用真实 SDK。
        # 不执行 Robot.__init__，因为它会立即创建路由 socket。
        class PartialRobot(sdk_robot.Robot):
            def __del__(self):
                pass
        class PartialClient(sdk_client.Client):
            def __del__(self):
                pass
        closed = []
        def close_socket(name):
            closed.append(name)
            if fail_client_close and name == "client":
                raise RuntimeError("INJECTED_CLIENT_SOCKET_CLOSE_ERROR")
        transport = sdk_conn.Connection(("0.0.0.0", 0), ("0.0.0.0", 0))
        transport._sock = SimpleNamespace(close=lambda: close_socket("client"))
        route = sdk_conn.Connection(("0.0.0.0", 0), ("0.0.0.0", 0))
        route._sock = SimpleNamespace(close=lambda: close_socket("route"))
        client = PartialClient(connect=transport)
        ep = PartialRobot.__new__(PartialRobot)
        ep._client, ep._sdk_conn = client, route
        ep._ftp = SimpleNamespace(stop=lambda: closed.append("ftp"))
        ep._initialized = False
        ep._modules = {}
        def fail_initialize(**kwargs):
            raise RuntimeError("ORIGINAL_INITIALIZE_FAILED")
        ep.initialize = fail_initialize
        return ep, closed, transport, route

    def test_partial_sdk_initialization_closes_existing_connections_and_preserves_cause(self):
        with patch("socket.socket", side_effect=AssertionError("禁止创建网络连接")):
            ep, closed, transport, route = self.partial_sdk_robot()
            io = RobotIO(robot_factory=lambda: ep)
            cfg = replace(Config(), hardware_profile="custom", axes_verified=True,
                          line_source="local", marker_source="local")
            with self.assertRaisesRegex(RobotIOError, "ORIGINAL_INITIALIZE_FAILED"):
                io.connect(cfg)
            self.assertEqual(io.fault, "ORIGINAL_INITIALIZE_FAILED")
            self.assertEqual(closed, ["ftp", "client", "route"])
            self.assertIsNone(transport._sock)
            self.assertIsNone(route._sock)
            self.assertIsNone(io._ep)
            io.close()
            self.assertEqual(closed, ["ftp", "client", "route"])

    def test_partial_sdk_cleanup_continues_when_one_existing_socket_close_fails(self):
        with patch("socket.socket", side_effect=AssertionError("禁止创建网络连接")):
            ep, closed, transport, route = self.partial_sdk_robot(fail_client_close=True)
            io = RobotIO(robot_factory=lambda: ep)
            cfg = replace(Config(), hardware_profile="custom", axes_verified=True,
                          line_source="local", marker_source="local")
            with self.assertRaisesRegex(RobotIOError, "ORIGINAL_INITIALIZE_FAILED"):
                io.connect(cfg)
            self.assertEqual(io.fault, "ORIGINAL_INITIALIZE_FAILED")
            self.assertIn("client", closed)
            self.assertIn("route", closed)
            self.assertIsNone(route._sock)

    def test_partial_cleanup_never_inspects_or_closes_fake_private_resources(self):
        calls = []
        ep = FakeEP(Clock())
        ep._client = SimpleNamespace(_thread=None, _conn=SimpleNamespace(close=lambda: calls.append("client")))
        ep._sdk_conn = SimpleNamespace(close=lambda: calls.append("route"))
        def fail_close():
            raise RuntimeError("FAKE_CLOSE_FAILED")
        ep.close = fail_close
        io = RobotIO()
        io._ep = ep
        io.fault = "ORIGINAL_FAKE_ERROR"
        with patch("socket.socket", side_effect=AssertionError("禁止创建网络连接")):
            io.close()
        self.assertEqual(calls, [])
        self.assertEqual(io.fault, "ORIGINAL_FAKE_ERROR")


if __name__ == "__main__":
    unittest.main()
