"""成员1：唯一运动指令出口；所有 SDK 回调只缓存原始数据。

【不可改】公共方法签名、单位、安全限速、租约、异常停车和清理顺序。
【成员1可改】已在实机低速验证的符号转换、硬件能力验证、缓存适配。
【其他成员不可改】禁止绕过本文件调用 ep.chassis / ep.gimbal。

官方核对（2026-09-10）：
https://robomaster-dev.readthedocs.io/en/latest/python_sdk/beginner_ep.html
https://raw.githubusercontent.com/dji-sdk/RoboMaster-SDK/master/src/robomaster/chassis.py
https://raw.githubusercontent.com/dji-sdk/RoboMaster-SDK/master/src/robomaster/gimbal.py
SDK drive_speed: x 前进、y 右移、z 右转；与 move 的符号示例不可混用。
云台回调前两项是相对底盘角度。公开 API 未明确 pitch 正向，必须现场登记。
"""
from __future__ import annotations

import copy
from dataclasses import replace
import math
import threading
import time
from collections import deque
from types import MappingProxyType

from contracts import Capabilities, GimbalPose, Motion, Sample, Telemetry, ZERO, empty_telemetry


class RobotIOError(RuntimeError):
    pass


def _finite(values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) for v in values)


def _limit_motion(motion, config):
    values = (motion.forward_mps, motion.right_mps, motion.yaw_right_dps,
              motion.pan_right_dps, motion.tilt_up_dps)
    if not _finite(values):
        raise RobotIOError("BAD_MOTION")
    limits = (min(config.max_forward_mps, 3.5), min(config.max_right_mps, 3.5),
              min(config.max_yaw_right_dps, 600), min(config.max_gimbal_dps, 360),
              min(config.max_gimbal_dps, 360))
    if not _finite(limits) or any(v <= 0 for v in limits):
        raise RobotIOError("BAD_SPEED_LIMIT")
    return Motion(*(max(-limit, min(limit, value)) for value, limit in zip(values, limits)))


def _require_stationary(motion, reason="PREVIEW_MOTION_FORBIDDEN"):
    """【不可放宽】预览/等待测距检查原始指令；不能先限幅、容差比较或修正云台行程。"""
    values = (motion.forward_mps, motion.right_mps, motion.yaw_right_dps,
              motion.pan_right_dps, motion.tilt_up_dps)
    if not _finite(values):
        raise RobotIOError("BAD_MOTION")
    if any(value != 0 for value in values):
        raise RobotIOError(reason)


class RobotIO:
    def __init__(self, *, robot_factory=None, clock=time.monotonic):
        # robot_factory仅供自动测试注入。生产环境到connect才加载SDK，不会导入即连车。
        self._factory = robot_factory
        self._clock = clock
        self._ep = None
        self._config = None
        self._lock = threading.RLock()
        self._cache_lock = threading.Lock()
        self._raw = {}
        self._attitudes = deque(maxlen=2)
        self._distance_updates = deque(maxlen=128)
        self._feedback_generation = 0
        self._auto_front_channel = None
        self._auto_front_state = None
        self._auto_front_config = None
        self._awaiting_tof_measurement = False
        self._sdk_chassis_patch = None
        self._subscriptions = []
        self._subscription_results = {}
        self._connection_diagnostics = {}
        self._closing = threading.Event()
        self._cache_changed = threading.Event()
        self._watchdog = None
        self._deadline = None
        self._connected = False
        self._connecting = False
        self._stationary_only = True
        self.fault = None
        self.capabilities = Capabilities(False, (), False, False)

    @property
    def camera(self):
        """【不可由业务模块使用】仅主控把此对象交给 MediaService.start。"""
        if not self._connected:
            raise RobotIOError("NOT_CONNECTED")
        return self._ep.camera

    @property
    def effective_config(self):
        """只读快照：原始配置不变，仅包含已由真实回调确认的原装前向 ToF 通道。"""
        return copy.deepcopy(self._config)

    @property
    def awaiting_tof_measurement(self):
        """【只读】连接已建立但尚无可信前向测距；此状态绝不能放行任何非零动作。"""
        with self._lock:
            return self._awaiting_tof_measurement

    @property
    def connection_diagnostics(self):
        """【诊断只读】关闭前保存的原始反馈摘要；关闭清缓存后仍可读取。"""
        return copy.deepcopy(self._connection_diagnostics)

    def latest_tof_diagnostics(self):
        """原地预览可读取原始测距摘要；不把无测量值写成可行驶距离。"""
        from tof_diagnostics import build_tof_diagnostics
        with self._cache_lock:
            raw = copy.deepcopy(self._raw)
        return build_tof_diagnostics(self._config, raw, self._clock(), reason="LIVE_PREVIEW")

    def _capture_connection_diagnostics(self, reason, now=None, auto_state=None):
        # 不在SDK回调里打印/写盘；不可用诊断数据代替业务的实时测距。
        from tof_diagnostics import build_tof_diagnostics
        with self._cache_lock:
            raw = copy.deepcopy(self._raw)
        sdk_status = {}
        # 只读已存在的DDS对象，不查询版本、不创建订阅、不抢DDS互斥锁。
        # SDK在decode异常后可能仍令running=True，因此观察实际线程而非该标志。
        try:
            subscriber = vars(self._ep).get("_modules", {}).get("Subscriber") if self._ep else None
            if subscriber is not None:
                thread = vars(subscriber).get("_dispatcher_thread")
                sdk_status["dispatcher_alive"] = thread.is_alive() if thread is not None else False
                handler = vars(subscriber).get("_publisher", {}).get("tof")
                if handler is not None:
                    subject = handler.subject
                    task = vars(subject).get("_task")
                    sdk_status["callback_task_done"] = task.done() if task is not None else None
                    if task is not None and task.done():
                        try:
                            failure = task.exception(timeout=0)
                            sdk_status["callback_exception"] = repr(failure) if failure is not None else None
                        except Exception as exc:
                            sdk_status["callback_exception"] = repr(exc)
                    # 这些字节的有效位/朝向含义未公开，原样留证，不自行推断。
                    sdk_status["tof_subject_raw"] = {name: copy.deepcopy(vars(subject).get(name))
                        for name in ("_cmd_id", "_direct", "_flag", "_distance")}
        except Exception as exc:
            sdk_status["inspection_error"] = repr(exc)
        report = build_tof_diagnostics(self._config, raw, self._clock() if now is None else now,
                                       reason=reason, sdk_status=sdk_status)
        report["subscription_results"] = dict(self._subscription_results)
        report["tof_frequency_hz"] = self._config.tof_frequency_hz
        report["auto_confirmation"] = copy.deepcopy(auto_state or {})
        self._connection_diagnostics = report
        return report

    def _clear_feedback(self):
        with self._cache_lock:
            self._feedback_generation += 1
            self._raw.clear()
            self._attitudes.clear()
            self._distance_updates.clear()
        self._cache_changed.clear()

    def _callback(self, name):
        generation = self._feedback_generation
        def receive(value):
            # 【不可添加】运动、磁盘IO、检测或sleep。只复制、计时、存入缓存。
            stamp = self._clock()
            payload = copy.deepcopy(value)
            with self._cache_lock:
                # 关闭/重连后迟到的旧订阅，不能污染新连接的能力确认。
                if generation != self._feedback_generation:
                    return
                seq = self._raw.get(name, (None, 0, 0))[2] + 1
                item = (payload, stamp, seq)
                self._raw[name] = item
                if name == "attitude":
                    self._attitudes.append(item)
                elif name == "distance":
                    self._distance_updates.append(item)
            self._cache_changed.set()
        return receive

    def _subscribe(self, module, subscribe, unsubscribe, cache_name, **kwargs):
        result = getattr(module, subscribe)(callback=self._callback(cache_name), **kwargs)
        self._subscription_results[cache_name] = result is True
        if result is not True:
            raise RobotIOError("SUBSCRIBE_FAILED:" + cache_name)
        self._subscriptions.append((module, unsubscribe, {"name": cache_name} if cache_name in ("line", "marker") else {}))

    @staticmethod
    def _connection_type(value):
        # SDK 0.1.1.68 conn.request_connection 使用 is 比较字符串。
        # JSON 中的 "ap" 不是同一对象，必须归一到 SDK 常量；配置值本身不变。
        try:
            from robomaster import conn
        except ImportError:
            return value  # 无 SDK 的离线 FakeEP 仍可运行。
        for canonical in (conn.CONNECTION_WIFI_AP, conn.CONNECTION_WIFI_STA, conn.CONNECTION_USB_RNDIS):
            if value == canonical:
                return canonical
        return value

    def _install_sdk_motion_compat(self):
        """只修真实 SDK 底盘速度 PUSH 的错误同步路由，不替换公开 drive_speed。"""
        try:
            from robomaster.chassis import Chassis
            from robomaster import protocol
        except ImportError:
            return
        chassis = self._ep.chassis
        speed_type = protocol.ProtoChassisSpeedMode
        if (not isinstance(chassis, Chassis)
                or speed_type._cmdtype != protocol.DUSS_MB_TYPE_PUSH):
            return
        # 原 SDK 用 _send_sync_proto 发 PUSH：无 ACK 返回 None 被误译为 False。
        # 仅这个实例、这个协议改为异步提交；drive_speed 的限幅和 timeout Timer 保留。
        original = chassis._send_sync_proto
        had_override = "_send_sync_proto" in vars(chassis)
        previous_override = vars(chassis).get("_send_sync_proto")
        def send_speed_or_sync(proto, target=None):
            if type(proto) is speed_type and proto._cmdtype == protocol.DUSS_MB_TYPE_PUSH:
                return chassis._send_async_proto(proto, target)
            return original(proto, target)
        chassis._send_sync_proto = send_speed_or_sync
        self._sdk_chassis_patch = (chassis, had_override, previous_override)

    def _restore_sdk_motion_compat(self):
        if self._sdk_chassis_patch is None:
            return
        chassis, had_override, previous_override = self._sdk_chassis_patch
        if had_override:
            chassis._send_sync_proto = previous_override
        else:
            del chassis._send_sync_proto
        self._sdk_chassis_patch = None

    def _chassis_submitted(self, result):
        # False 永远失败；只有上面已确认的 SDK 无 ACK 速度路径才允许 None。
        return result is True or (self._sdk_chassis_patch is not None and result is None)

    def connect(self, config) -> Capabilities:
        """正式控制：原装 EP 使用 SDK 轴约定；自定义装配仍须验证轴方向。"""
        with self._lock:
            return self._connect(config, stationary_only=False)

    def connect_for_task(self, config) -> Capabilities:
        """总控启动入口：仅允许原装 ToF 有新鲜反馈但无有效测量时原地等待。

        不更改 connect 的严格行为，不把量程外原值转换成距离或猜测通道。
        调用方须持续 poll_tof_registration，直到登记完成再进入设备动作检查。
        """
        with self._lock:
            return self._connect(config, stationary_only=False, defer_measurement=True)

    def connect_preview(self, config) -> Capabilities:
        """【仅静止预览】允许未标定轴方向；底盘及云台始终仅能发送零速度。

        不修改 config.axes_verified，不回中云台，不伪造停止反馈。
        仍订阅并验证真实反馈，摄像头仍只交给 MediaService 读取。
        """
        with self._lock:
            return self._connect(config, stationary_only=True)

    def _connect(self, config, *, stationary_only, defer_measurement=False) -> Capabilities:
        # 调用方持运动锁；必须先拒绝重复连接，再设置本次连接的控制权限。
        if self._connecting or self._connected or self._ep is not None:
            raise RobotIOError("ALREADY_CONNECTED")
        self._config = config
        self._connection_diagnostics = {}
        self._subscription_results = {}
        profile = getattr(config, "hardware_profile", "custom")
        if profile not in {"stock_ep", "custom"}:
            raise RobotIOError("BAD_HARDWARE_PROFILE")
        # 【不可伪造】用户确认原装前向装配，允许使用 SDK 默认方向；custom 保留验证。
        if not stationary_only and profile == "custom" and not config.axes_verified:
            raise RobotIOError("AXES_NOT_VERIFIED")
        auto_front = (not stationary_only and profile == "stock_ep" and
                      not config.tof_mounts and getattr(config, "tof_auto_front", False))
        observe_tof = stationary_only and profile == "stock_ep" and not config.tof_mounts
        if auto_front:
            bounds = (config.tof_auto_min_m, config.tof_auto_max_m)
            if (not _finite(bounds) or not 0 < bounds[0] < bounds[1]
                    or type(config.tof_auto_stable_samples) is not int
                    or config.tof_auto_stable_samples < 3):
                raise RobotIOError("BAD_AUTO_TOF_CONFIG")
        if config.line_source == config.marker_source == "sdk":
            raise RobotIOError("UNSUPPORTED:SIMULTANEOUS_SDK_LINE_MARKER")
        for name in ("sdk_forward_sign", "sdk_right_sign", "sdk_yaw_sign", "sdk_pan_sign",
                     "sdk_tilt_sign", "odom_y_sign", "odom_yaw_sign",
                     "gimbal_pose_pan_sign", "gimbal_pose_tilt_sign"):
            if getattr(config, name) not in (-1, 1):
                raise RobotIOError("BAD_AXIS_SIGN:" + name)
        _limit_motion(ZERO, config)
        self._connecting = True
        self._stationary_only = stationary_only
        self._auto_front_channel = None
        self._auto_front_state = None
        self._auto_front_config = None
        self._awaiting_tof_measurement = False
        self._clear_feedback()
        self.capabilities = Capabilities(False, (), False, False)
        self._closing.clear()
        self.fault = None
        auto_state = {"seq": 0, "stamp": None, "candidate": None, "count": 0, "seen_valid": False}
        if auto_front and defer_measurement:
            self._auto_front_state = auto_state
            self._auto_front_config = config
        try:
            if self._factory is None:
                from robomaster import robot
                factory = robot.Robot
            else:
                factory = self._factory
            self._ep = factory()
            if self._ep.initialize(conn_type=self._connection_type(config.conn_type)) is not True:
                raise RobotIOError("CONNECT_FAILED")
            self._install_sdk_motion_compat()
            if self._ep.set_robot_mode(mode="free") is not True:
                raise RobotIOError("FREE_MODE_FAILED")
            # 公开API允许再读取工作模式；检查实际返回值，避免初始化失败被忽略。
            if self._ep.get_robot_mode() != "free":
                raise RobotIOError("FREE_MODE_NOT_CONFIRMED")
            if not self._ep.gimbal.get_version():
                raise RobotIOError("UNSUPPORTED:GIMBAL")
            self._send_stop()
            if self.fault:
                raise RobotIOError(self.fault)
            self._subscribe(self._ep.gimbal, "sub_angle", "unsub_angle", "gimbal", freq=20)
            self._subscribe(self._ep.chassis, "sub_position", "unsub_position", "position", cs=1, freq=20)
            self._subscribe(self._ep.chassis, "sub_attitude", "unsub_attitude", "attitude", freq=20)
            self._subscribe(self._ep.chassis, "sub_velocity", "unsub_velocity", "velocity", freq=20)
            if config.tof_mounts or auto_front:
                self._subscribe(self._ep.sensor, "sub_distance", "unsub_distance", "distance",
                                freq=config.tof_frequency_hz)
            elif observe_tof:
                # 预览只读原值，不要求量程内目标；ToF异常不阻断采集/红灯的零动作测试。
                try:
                    self._subscribe(self._ep.sensor, "sub_distance", "unsub_distance", "distance",
                                    freq=config.tof_frequency_hz)
                except Exception as exc:
                    print("原地预览：ToF订阅未成功，图像与红灯预览继续；" + str(exc), flush=True)
            requested = []
            for name, source in (("line", config.line_source), ("marker", config.marker_source)):
                if source == "sdk":
                    kwargs = {"name": name}
                    if name == "line":
                        kwargs["color"] = config.line_color
                    self._subscribe(self._ep.vision, "sub_detect_info", "unsub_detect_info", name, **kwargs)
                    requested.append(name)
            # sub=True仅说明注册成功。有效测距/姿态、实际视觉消息才作为能力证据。
            deadline = self._clock() + config.capability_timeout_s
            while True:
                if auto_front:
                    self._consume_auto_front(config, auto_state)
                tel = self.latest_telemetry()
                with self._cache_lock:
                    seen = set(self._raw)
                valid_channels = tuple(sorted(ch for ch, s in tel.ranges.items() if s.valid))
                wanted_channels = tuple(sorted(int(ch) for ch in self._config.tof_mounts))
                ready = (tel.gimbal.valid and tel.pose.valid and tel.velocity.valid
                         and (not auto_front or (self._auto_front_channel is not None
                              and auto_state["count"] >= config.tof_auto_stable_samples))
                         and valid_channels == wanted_channels and all(n in seen for n in requested))
                if ready or self._clock() >= deadline:
                    break
                self._cache_changed.wait(min(0.05, max(0, deadline - self._clock())))
                self._cache_changed.clear()
            self.capabilities = Capabilities(tel.gimbal.valid, valid_channels,
                                              "line" in seen, "marker" in seen)
            if not ready:
                if auto_front and (self._auto_front_channel is None
                                   or auto_state["count"] < config.tof_auto_stable_samples):
                    report = self._capture_connection_diagnostics("TOF_CHECK_FAILED", auto_state=auto_state)
                    if (not auto_state["seen_valid"] and report.get("status") == "NO_VALUE_IN_RANGE"
                            and any(_finite((slot.get("raw_mm"),)) and slot["raw_mm"] > 0
                                    for slot in report.get("slots", []))):
                        # 已收到新鲜非零数据，只是没得到有效测量；重连不解决目标反射问题。
                        if defer_measurement and self._task_feedback_ready(tel, requested):
                            self._awaiting_tof_measurement = True
                            self.capabilities = Capabilities(tel.gimbal.valid, (),
                                                            "line" in seen, "marker" in seen)
                        else:
                            raise RobotIOError("TOF_NO_VALID_MEASUREMENT")
                    else:
                        raise RobotIOError("AUTO_TOF_NOT_STABLE" if auto_state["seen_valid"] else "AUTO_TOF_NO_VALID_CHANNEL")
                else:
                    raise RobotIOError("CAPABILITY_NOT_VERIFIED")
            reason = "CONNECTED_WAITING_TOF" if self._awaiting_tof_measurement else "CONNECTED"
            self._capture_connection_diagnostics(reason, auto_state=auto_state)
            self._connected = True
            self._watchdog = threading.Thread(target=self._watchdog_loop, name="motion-lease", daemon=True)
            self._watchdog.start()
            return self.capabilities
        except Exception as exc:
            self.fault = str(exc)
            # 【不可移到close之后】close清空回调缓存，必须先保留本次失败证据。
            try:
                self._capture_connection_diagnostics(str(exc), auto_state=auto_state)
            except Exception as diagnostic_error:
                self._connection_diagnostics = {"reason": str(exc),
                    "diagnostic_error": repr(diagnostic_error)}
            self.close()
            raise RobotIOError(str(exc)) from exc
        finally:
            self._connecting = False

    def _task_feedback_ready(self, telemetry, requested):
        """等待测距只豁免距离本身；其他真实反馈及所需 SDK 视觉仍必须新鲜。"""
        if not (telemetry.gimbal.valid and telemetry.pose.valid and telemetry.velocity.valid):
            return False
        now = self._clock()
        with self._cache_lock:
            return all(name in self._raw and 0 <= now-self._raw[name][1] <= self._config.vision_max_age_s
                       for name in requested)

    def poll_tof_registration(self) -> bool:
        """总控原地等待时调用；True=登记完成，False=继续等待，不读相机或移动。

        每个真实距离回调只累计一次；候选变化或无效值重置连续计数。
        同时多通道、确认后换通道及所需 SDK 视觉过期都明确报错并停车，
        不能按编号猜前向，也不能把其他故障当测距等待。
        """
        with self._lock:
            if not self._connected or self.fault:
                raise RobotIOError(self.fault or "NOT_CONNECTED")
            if not self._awaiting_tof_measurement:
                return True
            config, state = self._auto_front_config, self._auto_front_state
            try:
                self._consume_auto_front(config, state)
                telemetry = self.latest_telemetry()
                channels = tuple(sorted(ch for ch, sample in telemetry.ranges.items() if sample.valid))
                requested = [name for name, source in (("line", config.line_source),
                                                       ("marker", config.marker_source)) if source == "sdk"]
                now = self._clock()
                with self._cache_lock:
                    for name in requested:
                        item = self._raw.get(name)
                        if item is None or not 0 <= now-item[1] <= config.vision_max_age_s:
                            raise RobotIOError("STALE_SDK_" + name.upper())
                ready = (self._auto_front_channel is not None
                         and state["count"] >= config.tof_auto_stable_samples
                         and channels == (self._auto_front_channel,)
                         and self._task_feedback_ready(telemetry, requested))
                if ready:
                    with self._cache_lock:
                        seen = set(self._raw)
                    self.capabilities = Capabilities(telemetry.gimbal.valid, channels,
                                                    "line" in seen, "marker" in seen)
                    self._awaiting_tof_measurement = False
                    self._capture_connection_diagnostics("CONNECTED", auto_state=state)
                return ready
            except Exception as exc:
                self.fault = str(exc)
                self.stop_all()
                self._capture_connection_diagnostics(str(exc), auto_state=state)
                raise RobotIOError(str(exc)) from exc

    @staticmethod
    def _auto_channels(payload, config):
        """原装 ToF 数据单位 mm；只判断有效通道，不按编号或距离大小猜安装方向。"""
        if not isinstance(payload, (tuple, list)) or len(payload) != 4:
            return ()
        return tuple(index for index, value in enumerate(payload)
                     if _finite((value,))
                     and value not in (65534, 65535)  # 量程外原值，未公开具体状态含义。
                     and config.tof_auto_min_m <= value * .001 <= config.tof_auto_max_m)

    def _consume_auto_front(self, config, state):
        with self._cache_lock:
            updates = tuple(copy.deepcopy(self._distance_updates))
        now = self._clock()
        for payload, stamp, seq in updates:
            if seq <= state["seq"]:
                continue
            continuous = (seq == state["seq"] + 1 and
                          (state["stamp"] is None or 0 < stamp-state["stamp"] <= config.range_max_age_s))
            state["seq"], state["stamp"] = seq, stamp
            if not 0 <= now-stamp <= config.range_max_age_s:
                state["candidate"], state["count"] = None, 0
                continue
            channels = self._auto_channels(payload, config)
            if len(channels) > 1:
                raise RobotIOError("AUTO_TOF_AMBIGUOUS_CHANNELS:" + ",".join(map(str, channels)))
            if not channels:
                state["candidate"], state["count"] = None, 0
                continue
            channel = channels[0]
            state["seen_valid"] = True
            state["count"] = state["count"] + 1 if continuous and state["candidate"] == channel else 1
            state["candidate"] = channel
            if self._auto_front_channel is not None and channel != self._auto_front_channel:
                raise RobotIOError("AUTO_TOF_CHANNEL_CHANGED")
            if state["count"] >= config.tof_auto_stable_samples:
                self._auto_front_channel = channel
                self._config = replace(config, tof_mounts={channel: {
                    "direction": "FRONT", "scale_to_m": .001,
                    "min_m": config.tof_auto_min_m, "max_m": config.tof_auto_max_m}})

    def _fresh_raw(self, name, raw, now):
        item = raw.get(name)
        max_age = self._config.range_max_age_s if name == "distance" else self._config.telemetry_max_age_s
        if item is None or not 0 <= now - item[1] <= max_age:
            return None
        return item

    def latest_telemetry(self) -> Telemetry:
        if self._config is None:
            return empty_telemetry()
        now = self._clock()
        with self._cache_lock:
            raw = copy.deepcopy(self._raw)
            attitudes = tuple(copy.deepcopy(self._attitudes))
        invalid = Sample(None, 0.0, False)
        c = self._config
        pose = velocity = gimbal = invalid
        position = self._fresh_raw("position", raw, now)
        attitude = self._fresh_raw("attitude", raw, now)
        angles = self._fresh_raw("gimbal", raw, now)
        speed = self._fresh_raw("velocity", raw, now)
        # 【不可改】position第三项不是yaw；姿态另由sub_attitude提供。
        try:
            if position and attitude and len(position[0]) >= 2 and len(attitude[0]) >= 1:
                values = (float(position[0][0]), float(position[0][1]) * c.odom_y_sign,
                          float(attitude[0][0]) * c.odom_yaw_sign)
                if _finite(values):
                    pose = Sample(values, min(position[1], attitude[1]), True)
            if angles and len(angles[0]) == 4:
                pitch, yaw = map(float, angles[0][:2])
                if _finite((pitch, yaw)):
                    gimbal = Sample(GimbalPose(yaw * c.gimbal_pose_pan_sign,
                                               pitch * c.gimbal_pose_tilt_sign), angles[1], True)
            # 【不可改】SDK速度第4/5项为车体平移；第6项不冒充角速度。
            # yaw角速度从连续两次真实姿态回调差分，过期/时间重复则未知。
            if speed and len(speed[0]) == 6 and len(attitudes) == 2:
                before, after = attitudes
                elapsed = after[1] - before[1]
                if 0 < elapsed <= c.telemetry_max_age_s and 0 <= now - before[1] <= c.telemetry_max_age_s:
                    delta = (float(after[0][0]) - float(before[0][0]) + 180) % 360 - 180
                    values = (float(speed[0][3]) * c.sdk_forward_sign,
                              float(speed[0][4]) * c.sdk_right_sign, delta / elapsed * c.odom_yaw_sign)
                    if _finite(values):
                        velocity = Sample(values, min(speed[1], before[1]), True)
        except (TypeError, ValueError, IndexError):
            pass
        ranges = {}
        dist = self._fresh_raw("distance", raw, now)
        if (dist and self._auto_front_channel is not None
                and self._auto_channels(dist[0], c) != (self._auto_front_channel,)):
            dist = None  # 自动登记后丢失、改通道或出现歧义，不能继续报告前向测距有效。
        for channel, mount in c.tof_mounts.items():
            channel = int(channel)
            ranges[channel] = invalid
            try:
                # 通道使用SDK数组0基下标；方向以安装登记为准，不预设四向都有。
                raw_value = dist[0][channel] if dist else None
                value = (raw_value * float(mount["scale_to_m"])
                         if _finite((raw_value,)) and raw_value not in (65534, 65535) else None)
                if (value is not None and math.isfinite(value)
                        and float(mount["min_m"]) <= value <= float(mount["max_m"])):
                    ranges[channel] = Sample(value, dist[1], True)
            except (IndexError, KeyError, ValueError, TypeError):
                pass
        return Telemetry(MappingProxyType(ranges), pose, velocity, gimbal)

    def _latest_vision(self, name):
        with self._cache_lock:
            item = copy.deepcopy(self._raw.get(name))
        if item is None:
            return Sample(None, 0.0, False)
        # 不绑定最近视频frame_id；SDK与摄像头独立异步。
        return Sample({"seq": item[2], "data": item[0]}, item[1], True)

    def latest_sdk_line(self):
        return self._latest_vision("line")

    def latest_sdk_markers(self):
        return self._latest_vision("marker")

    def apply(self, motion: Motion, lease_s: float) -> None:
        with self._lock:
            if not self._connected or self.fault:
                self.stop_all()
                raise RobotIOError(self.fault or "NOT_CONNECTED")
            if self._awaiting_tof_measurement:
                try:
                    _require_stationary(motion, "TOF_MEASUREMENT_PENDING")
                except RobotIOError:
                    # 等待不锁死连接；拒绝误发的非零指令后仍可原地采集、补充测量。
                    self.stop_all()
                    raise
            try:
                if self._stationary_only:
                    _require_stationary(motion)
                if not _finite((lease_s,)) or not 0 < lease_s <= self._config.command_lease_s:
                    raise RobotIOError("BAD_COMMAND_LEASE")
                motion = _limit_motion(motion, self._config)
                if not self.capabilities.has_gimbal:
                    raise RobotIOError("UNSUPPORTED:GIMBAL")
                c = self._config
                if motion != ZERO:
                    feedback = self.latest_telemetry().gimbal
                    if not feedback.valid:
                        raise RobotIOError("STALE_GIMBAL")
                    pose = feedback.value
                    # 【不可删除】按租期限制最远姿态，最后一道机械行程保护。
                    pan = max((c.gimbal_pan_min_deg - pose.pan_right_deg) / lease_s,
                              min((c.gimbal_pan_max_deg - pose.pan_right_deg) / lease_s, motion.pan_right_dps))
                    tilt = max((c.gimbal_tilt_min_deg - pose.tilt_up_deg) / lease_s,
                               min((c.gimbal_tilt_max_deg - pose.tilt_up_deg) / lease_s, motion.tilt_up_dps))
                    if not (c.gimbal_pan_min_deg <= pose.pan_right_deg <= c.gimbal_pan_max_deg
                            and c.gimbal_tilt_min_deg <= pose.tilt_up_deg <= c.gimbal_tilt_max_deg):
                        raise RobotIOError("GIMBAL_OUTSIDE_CONFIGURED_LIMITS")
                    motion = Motion(motion.forward_mps, motion.right_mps, motion.yaw_right_dps, pan, tilt)
                self._deadline = self._clock() + lease_s
                chassis_result = self._ep.chassis.drive_speed(
                    x=motion.forward_mps * c.sdk_forward_sign,
                    y=motion.right_mps * c.sdk_right_sign,
                    z=motion.yaw_right_dps * c.sdk_yaw_sign, timeout=lease_s)
                if not self._chassis_submitted(chassis_result):
                    raise RobotIOError("CHASSIS_COMMAND_FAILED")
                # SDK 0.1.1.68 云台速度走异步发送，正常返回 None，不是设备 ACK。
                # 仅异步速度接口接受 None；订阅/模式等同步接口仍严格检查 True。
                gimbal_result = self._ep.gimbal.drive_speed(
                    pitch_speed=motion.tilt_up_dps * c.sdk_tilt_sign,
                    yaw_speed=motion.pan_right_dps * c.sdk_pan_sign)
                if gimbal_result is not True and gimbal_result is not None:
                    raise RobotIOError("GIMBAL_COMMAND_FAILED")
                if self._clock() >= self._deadline:
                    raise RobotIOError("COMMAND_SEND_EXCEEDED_LEASE")
            except Exception as exc:
                self.fault = str(exc)
                self.stop_all()
                raise RobotIOError(str(exc)) from exc

    def _send_stop(self):
        """两个通道分别try，底盘抛异常也不能跳过云台停机。调用方持运动锁。"""
        if self._ep is None:
            return
        errors = []
        try:
            result = self._ep.chassis.drive_speed(x=0.0, y=0.0, z=0.0, timeout=0.1)
            if not self._chassis_submitted(result):
                errors.append("CHASSIS_STOP_FAILED")
        except Exception as exc:
            errors.append("CHASSIS_STOP:" + str(exc))
        try:
            gimbal_result = self._ep.gimbal.drive_speed(pitch_speed=0.0, yaw_speed=0.0)
            if gimbal_result is not True and gimbal_result is not None:
                errors.append("GIMBAL_STOP_FAILED")
        except Exception as exc:
            errors.append("GIMBAL_STOP:" + str(exc))
        self._deadline = None
        if errors:
            self.fault = self.fault or ";".join(errors)

    def stop_all(self) -> None:
        with self._lock:
            self._send_stop()

    def _watchdog_loop(self):
        # 底盘timeout由SDK实现；云台没有对应timeout，另设显式停车看门狗。
        while not self._closing.wait(0.02):
            with self._lock:
                if self._deadline is not None and self._clock() >= self._deadline:
                    self.fault = "COMMAND_LEASE_EXPIRED"
                    self._send_stop()

    @staticmethod
    def _close_partial_sdk_connections(ep):
        """仅兜底真实 SDK 的 Client.stop 空线程缺陷，不创建/重连任何资源。"""
        try:
            from robomaster.robot import Robot
            from robomaster.client import Client
            from robomaster.conn import BaseConnection
        except ImportError:
            return
        if not isinstance(ep, Robot):
            return
        client = vars(ep).get("_client")
        if not isinstance(client, Client) or vars(client).get("_thread") is not None:
            return
        # SDK Robot.close 已先处理 FTP/模块，再在 Client.stop 对 None.is_alive 失败。
        # 跳过其空线程访问，只关闭已经创建的 client 连接和 SDK 路由连接。
        # 两者独立尝试，异常不能中断后一个资源的清理，也不能覆盖原始连接故障。
        seen = set()
        for connection in (vars(client).get("_conn"), vars(ep).get("_sdk_conn")):
            if (not isinstance(connection, BaseConnection) or id(connection) in seen
                    or vars(connection).get("_sock") is None):
                continue
            seen.add(id(connection))
            try:
                connection.close()
                connection._sock = None
            except Exception:
                pass  # 外层仍保留原故障/CLOSE_FAILED，不误报关闭成功。

    def close(self) -> None:
        # 【不可改顺序】主控先stop_all，再media.close，再本方法取消订阅/close。
        self._closing.set()
        self.stop_all()
        if self._watchdog and self._watchdog is not threading.current_thread():
            self._watchdog.join(timeout=1.0)
        with self._lock:
            for module, method, kwargs in reversed(self._subscriptions):
                try:
                    getattr(module, method)(**kwargs)
                except Exception as exc:
                    self.fault = self.fault or "UNSUBSCRIBE_FAILED:" + str(exc)
            self._subscriptions.clear()
            if self._ep is not None:
                try:
                    self._ep.close()
                except Exception as exc:
                    self.fault = self.fault or "CLOSE_FAILED:" + str(exc)
                    self._close_partial_sdk_connections(self._ep)
                finally:
                    self._ep = None
            self._restore_sdk_motion_compat()
            self._connected = False
            self._stationary_only = True
            self._awaiting_tof_measurement = False
            self._auto_front_state = None
            self._auto_front_config = None
            self._auto_front_channel = None
        self._clear_feedback()


class FakeRobotIO:
    """【可扩展】纯离线命令记录器；只使用显式注入的反馈，不伪装实测通过。

    测试/回放主控可调用 set_telemetry。apply 不生成零速度或姿态反馈。
    """
    def __init__(self, config=None, *, clock=time.monotonic):
        self._config = config
        self._clock = clock
        self._telemetry = empty_telemetry()
        self._sdk_line = self._sdk_markers = Sample(None, 0.0, False)
        self.commands = []
        self.fault = None
        self.camera = None
        self.capabilities = Capabilities(False, (), False, False)
        self._connected = False
        self._deadline = None
        self._stationary_only = False

    def connect(self, config=None):
        return self._connect(config, stationary_only=False)

    @property
    def effective_config(self):
        return self._config

    def connect_preview(self, config=None):
        """离线预览同样限制为零指令；反馈仍须由测试显式注入。"""
        return self._connect(config, stationary_only=True)

    def _connect(self, config, *, stationary_only):
        if self._connected and (self._stationary_only or stationary_only):
            raise RobotIOError("ALREADY_CONNECTED")
        if config is not None:
            self._config = config
        if self._config is None:
            from config import Config
            self._config = Config()
        self._stationary_only = stationary_only
        self._connected = True
        self._update_capabilities()
        return self.capabilities

    def _update_capabilities(self):
        self.capabilities = Capabilities(self._telemetry.gimbal.valid,
            tuple(sorted(ch for ch, s in self._telemetry.ranges.items() if s.valid)),
            self._sdk_line.valid, self._sdk_markers.valid)

    def set_telemetry(self, telemetry):
        self._telemetry = Telemetry(MappingProxyType(dict(telemetry.ranges)), telemetry.pose,
                                    telemetry.velocity, telemetry.gimbal)
        self._update_capabilities()

    def set_sdk_line(self, sample):
        self._sdk_line = sample
        self._update_capabilities()

    def set_sdk_markers(self, sample):
        self._sdk_markers = sample
        self._update_capabilities()

    def latest_telemetry(self):
        return self._telemetry

    def latest_sdk_line(self):
        return self._sdk_line

    def latest_sdk_markers(self):
        return self._sdk_markers

    def apply(self, motion, lease_s):
        if not self._connected or self.fault:
            raise RobotIOError(self.fault or "NOT_CONNECTED")
        if self._stationary_only:
            try:
                _require_stationary(motion)
            except Exception as exc:
                self.fault = str(exc)
                self.stop_all()
                raise RobotIOError(str(exc)) from exc
        if not _finite((lease_s,)) or not 0 < lease_s <= self._config.command_lease_s:
            self.stop_all()
            raise RobotIOError("BAD_COMMAND_LEASE")
        self.commands.append((self._clock(), _limit_motion(motion, self._config), lease_s))
        self._deadline = self._clock() + lease_s

    def check_lease(self):
        """虚拟时钟测试显式推进；真实RobotIO由独立线程检查。"""
        if self._deadline is not None and self._clock() >= self._deadline:
            self.fault = "COMMAND_LEASE_EXPIRED"
            self.stop_all()

    def stop_all(self):
        self.commands.append((self._clock(), ZERO, 0.0))
        self._deadline = None

    def close(self):
        if self._connected:
            self.stop_all()
        self._connected = False
        self._stationary_only = True
