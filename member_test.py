"""你的实机分项测试：图像采集 + 临时红灯停车，完全独立于全赛道入口。

【可改】窗口标注和测试速度/时长/距离（在命令行允许范围内）。
【不可删】显式解锁、单一读流/运动出口、有效新帧、真实反馈、距离限额和清理。
【直接运行】点击运行本文件，默认原地视频预览，无需命令参数或整场标定。
preview使用RobotIO.connect_preview硬性锁定零动作，无需确认轴符号。
连接方式固定为Wi-Fi直连AP，使用原装EP（含前向ToF），无需额外传感器。
原装drive从连续真实回调确认唯一有效ToF通道，无需手填场地或标定布尔项。
仅custom装配要求已验证的轴符号；drive始终需要真实前向测距及窗口空格解锁。
原地预览每秒显示ToF缓存原值，仅作诊断；无效ToF不参与预览的红灯放行判断。
距离上限是首次实际发出前进指令处到当前位置的XY欧氏位移，不是轮子转数。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import time
from types import MappingProxyType
import uuid

from config import load_config, validate_config
from contracts import (BranchObs, LineObs, Meta, Motion, Observation, ObstacleObs,
                       RunContext, ZERO, fresh)
from media_service import MediaService
from robot_io import RobotIO
from traffic_light import TrafficLight


def _positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("必须填写有限的正数")
    return value


def member_preflight(config, drive=False, speed=0.05, distance=0.6, duration=120.0):
    """只检查本分项所需事实；不要求标签模板、岔路或终点标定。"""
    validate_config(config)
    if config.conn_type != "ap":
        raise ValueError("本次实测使用Wi-Fi直连AP：conn_type必须为ap，请修改配置后重试")
    if drive and config.hardware_profile == "custom" and config.axes_verified is not True:
        raise ValueError("行驶测试需要已实测的坐标/轴符号配置；原地预览无需axes_verified")
    if config.line_source != "local" or config.marker_source != "local":
        raise ValueError("本分项不订阅SDK巡线/标签：请设置line_source和marker_source为local")
    if config.traffic_mode != "external" or config.external_light_release != "red_removed":
        raise ValueError("本入口只测traffic_mode=external、external_light_release=red_removed")
    if config.fixed_light_template_dir:
        raise ValueError("独立临时灯试验请设置fixed_light_template_dir为空，避免灯被归入固定岔路灯")
    if not str(config.team_id).strip():
        raise ValueError("team_id不能为空")
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0
           for v in (speed, distance, duration)):
        raise ValueError("speed/distance/duration必须为有限正数")
    if speed > min(0.10, config.max_forward_mps):
        raise ValueError("speed不得超过0.10 m/s，也不得超过config.max_forward_mps")
    auto_front = config.hardware_profile == "stock_ep" and config.tof_auto_front and not config.tof_mounts
    if drive and not auto_front and not any(m.get("direction") == "FRONT" for m in config.tof_mounts.values()):
        raise ValueError("drive需要启用原装ToF自动确认或登记已有FRONT通道")


def write_member_config(path):
    """生成原装最小配置；空tof_mounts由drive连接时真实回调确认，不改标定布尔项。"""
    data = {"team_id": "06", "conn_type": "ap", "line_source": "local",
            "marker_source": "local", "traffic_mode": "external",
            "external_light_release": "red_removed", "axes_verified": False,
            "tof_mounts": {}, "fixed_light_template_dir": "", "output_dir": "member_runs"}
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


class MemberSession:
    """可注入fake IO/media/clock的单步会话；step本身不会连接机器人。"""
    def __init__(self, config, io, media, *, drive=False, speed=0.05, distance=0.6,
                 duration=120.0, clock=time.monotonic, run_id=None):
        member_preflight(config, drive, speed, distance, duration)
        self.config, self.io, self.media, self.clock = config, io, media, clock
        self.drive, self.speed, self.distance, self.duration = drive, speed, distance, duration
        self.run_id = run_id or "MEMBER_" + uuid.uuid4().hex
        self.traffic = TrafficLight(config)
        self.ctx = RunContext(self.run_id, config.attempt_no, config.team_id,
                              frozenset(), frozenset(), MappingProxyType({}), config)
        self.started = clock()
        self._last_tick = self.started
        self._ready = False
        self._requests = {}
        self._last_motion_frame = None
        self._last_seen_frame = None
        self._allow_motion_frame = None
        self._resume_after_frame = None
        self.start_pose = None
        self.displacement = 0.0
        self.done = self.armed = self.waiting = False
        self.state, self.reason = "STARTING", "WAIT_INPUT"
        self.last_motion, self.last_obs = ZERO, None
        self.lights = ()

    def _state(self, state, reason):
        if (state, reason) != (self.state, self.reason):
            self.state, self.reason = state, reason
            print("{}: {}".format(state, reason), flush=True)
            self.media.log_event({"event": "member_state", "state": state,
                                  "reason": reason, "armed": self.armed})

    def toggle_arm(self):
        if self.drive and not self.done and self._ready:
            self.armed = not self.armed
            self.io.stop_all()  # 切换键本身不发前进；必须等下一次检测和反馈检查。
            self.last_motion = ZERO
            self._state("ARMED" if self.armed else "PAUSED", "SPACE_KEY")

    def finish(self, reason):
        self.io.stop_all()
        self.last_motion = ZERO
        self.done, self.armed = True, False
        self._state("STOPPED", reason)
        return ZERO

    def _front(self, telemetry, now):
        channels = [(int(ch), mount) for ch, mount in self.config.tof_mounts.items()
                    if mount.get("direction") == "FRONT"]
        values = []
        for channel, mount in channels:
            sample = telemetry.ranges.get(channel)
            if not fresh(sample, now, self.config.range_max_age_s):
                return None
            if (isinstance(sample.value, bool) or not isinstance(sample.value, (int, float))
                    or not math.isfinite(sample.value)
                    or not mount["min_m"] <= sample.value <= mount["max_m"]):
                return None
            values.append(sample.value)
        return min(values) if values else None

    def _fault(self, frame, telemetry, now):
        c = self.config
        if self.io.fault or self.media.fault:
            return str(self.io.fault or self.media.fault)
        if not fresh(frame, now, c.frame_max_age_s):
            return "STALE_FRAME"
        for name in ("pose", "velocity", "gimbal"):
            if not fresh(getattr(telemetry, name), now, c.telemetry_max_age_s):
                return "STALE_" + name.upper()
        try:
            values = tuple(telemetry.pose.value) + tuple(telemetry.velocity.value)
            values += (telemetry.gimbal.value.pan_right_deg, telemetry.gimbal.value.tilt_up_deg)
            if len(telemetry.pose.value) != 3 or len(telemetry.velocity.value) != 3:
                return "BAD_TELEMETRY"
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                return "BAD_TELEMETRY"
        except (AttributeError, TypeError):
            return "BAD_TELEMETRY"
        if self.drive:
            front = self._front(telemetry, now)
            if front is None:
                return "STALE_FRONT_RANGE"
            if front <= c.stop_distance_m:
                return "FRONT_TOO_CLOSE"
        if self.start_pose is not None:
            x, y, yaw = telemetry.pose.value
            self.displacement = math.hypot(x-self.start_pose[0], y-self.start_pose[1])
            if self.displacement >= self.distance:
                return "DISTANCE_LIMIT"
            if abs((yaw-self.start_pose[2]+180) % 360-180) > 10.0:
                return "YAW_DRIFT_OVER_10_DEG"
        return None

    def _observation(self, frame, telemetry, now):
        bad = Meta("not_used_in_member_test", 0.0, None, 0, None)
        front = self._front(telemetry, now)
        # 未运行的其他组员检测明确为无效，绝不补造看见线/看见岔路的观测。
        obstacle = ObstacleObs(bad, None if front is None else front <= self.config.stop_distance_m,
                               front, None, None)
        return Observation(frame, LineObs(bad, False, None, None), (), self.lights, obstacle,
                           BranchObs(bad, "", False, ()), telemetry, now)

    def _poll(self):
        receipts = {}
        for original_id, submitted_id in self._requests.items():
            receipts[original_id] = dataclasses.replace(self.media.poll(submitted_id), request_id=original_id)
        self.ctx = dataclasses.replace(self.ctx, receipts=MappingProxyType(receipts))

    def _submit(self, evidence):
        if evidence is None or evidence.request_id in self._requests:
            return
        # 同一圆灯拿走后再次放入可仍有旧track_id；每次停车使用独立保存ID，避免幂等冲突。
        request_id = self.run_id + ":red_stop:" + uuid.uuid4().hex
        self._requests[evidence.request_id] = request_id
        self.media.submit(dataclasses.replace(evidence, request_id=request_id))

    def _apply(self, motion, frame):
        # 【不可删】检测耗时后必须用当前单调时钟重新检查，不能仅信step入口的now。
        now = self.clock()
        if now-self.started >= self.duration:
            return self.finish("DURATION_LIMIT")
        telemetry = self.io.latest_telemetry()
        fault = self._fault(frame, telemetry, now)
        if fault:
            return self.finish(fault)
        if motion != ZERO:
            key = (frame.frame_id, frame.received_at)
            if key != self._allow_motion_frame or key == self._last_motion_frame or key == self._resume_after_frame:
                motion = ZERO
                self._state("WAIT_FRAME", "WAIT_NEW_FRAME")
            else:
                self._last_motion_frame = key
                if self.start_pose is None:
                    self.start_pose = tuple(telemetry.pose.value)
        self.io.apply(motion, self.config.command_lease_s)
        self.last_motion = motion
        return motion

    def step(self, frame, telemetry, now=None):
        now = self.clock() if now is None else now
        if self.done:
            self.io.stop_all()
            return ZERO
        if now-self.started >= self.duration:
            return self.finish("DURATION_LIMIT")
        fault = self._fault(frame, telemetry, now)
        if fault:
            # 仅启动首次等流期间容许缺少输入；IO/媒体故障与过近距离立即退出。
            if (not self._ready and fault.startswith("STALE_")
                    and now-self.started <= self.config.startup_timeout_s):
                self.io.stop_all()
                self.last_motion = ZERO
                self._state("STARTING", fault)
                return ZERO
            return self.finish(fault)
        self._ready = True
        key = (frame.frame_id, frame.received_at)
        self._allow_motion_frame = None
        if self._last_seen_frame is None or (key[0] > self._last_seen_frame[0]
                                             and key[1] > self._last_seen_frame[1]):
            self._allow_motion_frame = key
        elif key != self._last_seen_frame:
            return self.finish("FRAME_ORDER_INVALID")
        self._last_seen_frame = key
        self.lights = self.traffic.detect(frame)
        obs = self._observation(frame, telemetry, now)
        self.last_obs = obs
        red_id = self.traffic.current_stop_light(obs)
        if red_id is not None:
            self.io.stop_all()  # 第一次看见即停车，优先于截图轮询与其它处理。
            self.last_motion = ZERO
            if not self.waiting:
                self._requests.clear()
                self.ctx = dataclasses.replace(self.ctx, receipts=MappingProxyType({}))
                self.traffic.start(obs, self.ctx, {"light_id": red_id})
                self.waiting = True
        dt = max(0.0, now-self._last_tick)
        self._last_tick = now
        if self.waiting:
            self._poll()
            result = self.traffic.tick(obs, self.ctx, dt)
            self._submit(result.evidence)
            if result.status == "FAILED":
                return self.finish("RED_TASK_" + result.reason)
            if result.status == "SUCCEEDED":
                self.media.log_event({"event": "member_red_release", "release_mode": "red_removed",
                                      "reason": result.reason, "red_stop_saved": self.traffic.red_saved})
                self.waiting = False
                self._resume_after_frame = (frame.frame_id, frame.received_at)
                self._state("RELEASED", result.reason)
            else:
                self._state("RED_STOP", result.reason)
            return self._apply(ZERO, frame)  # 撤灯成功当周期仍为零，下一新帧重新查红再恢复。
        motion = Motion(self.speed, 0.0, 0.0) if self.drive and self.armed else ZERO
        self._state("DRIVING" if motion != ZERO else ("PAUSED" if self.drive else "PREVIEW"),
                    "NO_RED" if motion != ZERO else "ZERO_COMMAND")
        return self._apply(motion, frame)


class PreviewToFDisplay:
    """【仅诊断】读取IO缓存，每秒显示一次；不修改会话、测距有效性或运动许可。"""
    def __init__(self):
        self._next_at = -math.inf
        self._hint_shown = False
        self.line = "TOF: waiting for diagnostic snapshot"

    @staticmethod
    def _print(text):
        # 诊断终端不可用也不能中断原地图像和红灯预览。
        try:
            print(text, flush=True)
        except Exception:
            pass

    def update(self, io, now, media=None):
        if now < self._next_at:
            return self.line
        self._next_at = now + 1.0
        try:
            getter = getattr(io, "latest_tof_diagnostics", None)
            if not callable(getter):
                self.line = "TOF: diagnostics unavailable"
                self._print("[ToF诊断] 当前IO没有诊断接口，原地图像和红灯预览继续。")
                return self.line
            report = getter()  # 只读已有SDK缓存；这里不订阅、不读相机、不发运动。
            if not isinstance(report, dict):
                raise ValueError("diagnostic snapshot must be a dict")
            if media is not None:
                try:
                    # 沿用唯一媒体服务写事件，离线保留纸板试验原值；不另开文件/线程。
                    media.log_event({"event": "tof_preview", "tof": report})
                except Exception as exc:
                    self._print("[ToF诊断] 日志写入失败（{}），原地图像和红灯预览继续。".format(type(exc).__name__))
            from tof_diagnostics import concise_tof_summary
            self._print("[ToF诊断] " + concise_tof_summary(report))
            raw = report.get("raw")
            text = "TOF {} | raw={}".format(report.get("status", "UNKNOWN"), repr(raw))
            self.line = text.encode("ascii", "backslashreplace").decode("ascii")[:100]
            values = raw if isinstance(raw, (tuple, list)) else (raw,)
            if not self._hint_shown and any(type(value) in (int, float) and value == 65534 for value in values):
                self._hint_shown = True
                self._print("[ToF诊断] 当前原始值含65534，不能据此判断前方无障碍。"
                            "请将哑光浅色纸板放在ToF传感器正前方0.5–1米，观察原值是否变化；"
                            "原地预览继续，底盘与云台保持零动作。")
        except Exception as exc:
            # getter/报告解析错误只影响这一行诊断，不给MemberSession设置fault或done。
            self.line = "TOF: diagnostic error ({})".format(type(exc).__name__)
            self._print("[ToF诊断] 读取诊断失败（{}），原地图像和红灯预览继续。".format(type(exc).__name__))
        return self.line


def _show(cv2, session, frame, tof_line=None):
    import numpy as np
    image = frame.image.copy() if frame is not None else np.zeros((360, 640, 3), dtype=np.uint8)
    if frame is not None:
        for light in session.lights:
            if light.meta.frame_id != frame.frame_id:
                continue
            b = light.bbox
            color = (0, 0, 255) if light.color == "RED" else (0, 255, 0)
            cv2.rectangle(image, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), color, 2)
            cv2.putText(image, light.color, (max(0, int(b.x1)), max(18, int(b.y1)-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    age = "none" if frame is None else "{} / {:.3f}s".format(frame.frame_id, session.clock()-frame.received_at)
    rows = ["{} | {}".format(session.state, session.reason), "Frame/age: " + age,
            "Command: {:.3f}m/s  distance: {:.3f}m".format(session.last_motion.forward_mps, session.displacement),
            "SPACE: ARM/PAUSE | Q/ESC: STOP" if session.drive else "PREVIEW: all commands ZERO | Q/ESC: STOP"]
    if not session.drive and tof_line:
        rows.append(tof_line)  # OpenCV只画ASCII；中文解释在每秒终端诊断中。
    for i, text in enumerate(rows):
        y = 23 + i*25
        cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 0, 0), 3)
        cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
    cv2.imshow("Member camera + red stop", image)


def run_test(config, *, drive=False, speed=0.05, distance=0.6, duration=120.0):
    member_preflight(config, drive, speed, distance, duration)
    import cv2
    io, media = RobotIO(), MediaService(config)
    session = None
    tof_display = None if drive else PreviewToFDisplay()
    try:
        # 【不可合并】预览通过硬件出口强制零动作，不能因误按键或算法改动而行驶。
        if drive:
            io.connect(config)
        else:
            io.connect_preview(config)
        config = io.effective_config
        session = MemberSession(config, io, media, drive=drive, speed=speed,
                                distance=distance, duration=duration)
        media.start(io.camera, session.run_id)
        print("输出目录：", str((Path(config.output_dir)/session.run_id).resolve()), flush=True)
        print("保持当前云台姿态；{}。Q/ESC/Ctrl+C结束。".format(
            "初始暂停，聚焦视频窗口后按空格才允许低速直行" if drive else "预览全程只发零动作"), flush=True)
        period = 1.0/config.control_hz
        while not session.done:
            began = time.monotonic()
            frame = media.latest(config.frame_max_age_s)
            session.step(frame, io.latest_telemetry())
            tof_line = tof_display.update(io, began, media=media) if tof_display is not None else None
            # GUI在动作检查/应用之后；若窗口或处理卡住，RobotIO租期看门狗会停车。
            _show(cv2, session, frame, tof_line=tof_line)
            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty("Member camera + red stop", cv2.WND_PROP_VISIBLE) < 1:
                session.finish("USER_STOP")
            elif key in (ord("q"), ord("Q"), 27):
                session.finish("USER_STOP")
            elif key == 32:
                session.toggle_arm()
            time.sleep(max(0.0, period-(time.monotonic()-began)))
        return session.reason
    except KeyboardInterrupt:
        if session is not None:
            session.finish("USER_STOP")
        return "USER_STOP"
    except Exception as exc:
        io.stop_all()
        if session is not None:
            session.finish("EXCEPTION_" + type(exc).__name__)
        raise
    finally:
        # 【不可调序】先停机器人，再关唯一读流/写盘服务，再断开SDK，最后关窗口。
        try:
            io.stop_all()
        finally:
            try:
                media.close()
            finally:
                try:
                    io.close()
                finally:
                    cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description="仅实测图像采集和临时红灯停车，不运行全赛道")
    parser.add_argument("--config", help="实测JSON配置")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write-config", metavar="PATH", help="生成小配置，不覆盖旧文件、不连接机器人")
    modes.add_argument("--preview", action="store_true", help="连接机器人预览；全程零动作")
    modes.add_argument("--drive", action="store_true", help="空格解锁的低速直行与红灯停车测试")
    parser.add_argument("--speed", type=_positive, default=0.05, help="前进m/s，默认0.05，最高0.10")
    parser.add_argument("--distance", type=_positive, default=0.6, help="首次前进起点到当前位置的XY位移上限m，默认0.6")
    parser.add_argument("--duration", type=_positive, default=120.0, help="会话总时长秒（含暂停/红停），默认120")
    args = parser.parse_args(argv)
    if args.write_config:
        write_member_config(args.write_config)
        print("已生成：", str(Path(args.write_config).resolve()))
        print("Wi-Fi直连AP；原地预览可直接使用，原装drive会自动确认ToF通道。")
        return 0
    if not args.preview and not args.drive:
        args.preview = True
    if args.preview and not args.config:
        # 【可改】默认测试参数只放member_test.json，不写入或读取全套course.json。
        source_dir = Path(__file__).resolve().parent
        os.chdir(str(source_dir))
        path = source_dir / "member_test.json"
        try:
            write_member_config(path)
        except FileExistsError:
            pass  # 【不可改为覆盖】保留用户已经调整的连接方式、HSV等参数。
        args.config = str(path)
        print("直接运行：原地图像采集 + 临时红灯识别；底盘与云台全程零动作。", flush=True)
        print("配置：", path, flush=True)
        print("使用Wi-Fi直连AP；电脑先连接机器人Wi-Fi，配置conn_type保持ap。", flush=True)
    if not args.config:
        parser.error("实测必须提供--config，不使用默认校准值")
    config = load_config(args.config)
    result = run_test(config, drive=args.drive, speed=args.speed, distance=args.distance, duration=args.duration)
    print("测试结束：", result)
    return 0 if result in {"USER_STOP", "DURATION_LIMIT", "DISTANCE_LIMIT"} else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        print("测试未完成：", exc)
        raise SystemExit(2)
    finally:
        if len(sys.argv) == 1 and sys.stdin is not None and sys.stdin.isatty():
            try:
                input("程序已结束，按回车关闭……")
            except (EOFError, KeyboardInterrupt):
                pass
