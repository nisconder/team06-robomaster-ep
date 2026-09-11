"""任务开始前的设备检查。读取已有服务的快照，检查期间每轮只发送停车。

【不可删】真实新帧/新速度反馈、停稳检查、非ToF故障超时和前向测距检查。
本模块不连接SDK、不读取相机、不创建总控，不把停车指令当作停车反馈。
调用方先连接RobotIO、开启MediaService，再传入io.effective_config。
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real
import time

import numpy as np

from contracts import Frame, GimbalPose, Sample, Telemetry


def _number(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)


def _fresh_time(stamp, now, maximum_age):
    return _number(stamp) and 0 <= now-stamp <= maximum_age


def _sample(sample, now, maximum_age, label, failures):
    if not isinstance(sample, Sample) or sample.valid is not True:
        failures.append(label + "_INVALID")
        return False
    if not _fresh_time(sample.received_at, now, maximum_age):
        failures.append(label + "_STALE")
        return False
    return True


def _vector(sample, now, maximum_age, label, failures):
    if not _sample(sample, now, maximum_age, label, failures):
        return None
    if (not isinstance(sample.value, (tuple, list)) or len(sample.value) != 3
            or not all(_number(value) for value in sample.value)):
        failures.append(label + "_BAD_VALUE")
        return None
    return [float(value) for value in sample.value]


def _snapshot(frame, telemetry, config, now):
    failures, front = [], []
    camera = pose = velocity = gimbal = None
    velocity_stamp = None
    if (not isinstance(frame, Frame) or type(frame.frame_id) is not int or frame.frame_id < 0
            or not _fresh_time(frame.received_at, now, config.frame_max_age_s)):
        failures.append("CAMERA_FRAME_INVALID_OR_STALE")
    elif (not isinstance(frame.image, np.ndarray) or frame.image.dtype != np.uint8
            or frame.image.ndim != 3 or frame.image.shape[2] != 3
            or frame.image.shape[0] <= 0 or frame.image.shape[1] <= 0):
        failures.append("CAMERA_NOT_BGR_UINT8")
    else:
        camera = {"frame_id": frame.frame_id, "received_at": float(frame.received_at),
                  "height": int(frame.image.shape[0]), "width": int(frame.image.shape[1]),
                  "channels": 3, "format": "BGR uint8"}
    if not isinstance(telemetry, Telemetry):
        failures.append("TELEMETRY_BAD_STRUCTURE")
        return failures, camera, pose, velocity, velocity_stamp, gimbal, front
    pose = _vector(telemetry.pose, now, config.telemetry_max_age_s, "CHASSIS_POSE", failures)
    velocity = _vector(telemetry.velocity, now, config.telemetry_max_age_s, "CHASSIS_VELOCITY", failures)
    if velocity is not None:
        velocity_stamp = float(telemetry.velocity.received_at)
        if (math.hypot(velocity[0], velocity[1]) > config.stop_velocity_mps
                or abs(velocity[2]) > config.stop_yaw_dps):
            failures.append("CHASSIS_NOT_STOPPED")
    if _sample(telemetry.gimbal, now, config.telemetry_max_age_s, "GIMBAL", failures):
        value = telemetry.gimbal.value
        if (not isinstance(value, GimbalPose) or not _number(value.pan_right_deg)
                or not _number(value.tilt_up_deg)):
            failures.append("GIMBAL_BAD_VALUE")
        else:
            gimbal = {"pan_right_deg": float(value.pan_right_deg),
                      "tilt_up_deg": float(value.tilt_up_deg),
                      "received_at": float(telemetry.gimbal.received_at)}
    mounts = [(int(channel), mount) for channel, mount in config.tof_mounts.items()
              if mount.get("direction") == "FRONT"]
    if not mounts:
        failures.append("FRONT_TOF_NOT_REGISTERED")
    elif not isinstance(telemetry.ranges, Mapping):
        failures.append("FRONT_TOF_BAD_STRUCTURE")
    else:
        for channel, mount in mounts:
            label = "FRONT_TOF_" + str(channel)
            sample = telemetry.ranges.get(channel)
            if not _sample(sample, now, config.range_max_age_s, label, failures):
                continue
            if (not _number(sample.value)
                    or not mount["min_m"] <= sample.value <= mount["max_m"]):
                failures.append(label + "_OUT_OF_RANGE")
                continue
            if sample.value <= config.emergency_distance_m:
                raise RuntimeError("DEVICE_CHECK_FRONT_TOO_CLOSE: channel={} distance_m={:.3f}".format(
                    channel, sample.value))
            front.append({"channel": channel, "distance_m": float(sample.value),
                          "received_at": float(sample.received_at)})
    return failures, camera, pose, velocity, velocity_stamp, gimbal, front


def check_devices(io, media, config, *, wait_for_tof=False, preview=False,
                  clock=time.monotonic, sleep=time.sleep):
    """默认保留严格超时；全套入口可选择只为新鲜的ToF待测量反馈延长停车等待。"""
    viewer = None
    try:
        if preview:
            from startup_preview import StartupPreview
            viewer = StartupPreview()
        return _check_devices(io, media, config, wait_for_tof, viewer, clock, sleep)
    finally:
        if viewer is not None:
            viewer.close()


def _fresh_tof_wait(diagnostics, config, awaiting_registration, now, read_at):
    """只允许真实新鲜、结构完整的数值反馈等待；断流/坏结构/歧义不是量程外回波。"""
    if not isinstance(diagnostics, Mapping):
        return False
    status = diagnostics.get("status")
    age, count = diagnostics.get("age_s"), diagnostics.get("callback_count")
    slots = diagnostics.get("slots")
    return (status == "NO_VALUE_IN_RANGE" or (status == "VALID_VALUE" and awaiting_registration)) and (
        _number(age) and 0 <= age + max(0., now-read_at) <= config.range_max_age_s
        and type(count) is int and count > 0
        and isinstance(slots, (tuple, list)) and len(slots) == 4
        and all(isinstance(slot, Mapping) and slot.get("status") in
                {"VALID", "NON_POSITIVE", "BELOW_MIN", "ABOVE_MAX"} for slot in slots))


def _check_devices(io, media, config, wait_for_tof, viewer, clock, sleep):
    for name in ("startup_timeout_s", "frame_max_age_s", "telemetry_max_age_s", "range_max_age_s"):
        if not _number(getattr(config, name)) or getattr(config, name) <= 0:
            raise ValueError("设备检查需要有限正数配置: " + name)
    if type(config.stop_stable_samples) is not int or config.stop_stable_samples <= 0:
        raise ValueError("设备检查需要正整数stop_stable_samples")
    for name in ("stop_velocity_mps", "stop_yaw_dps", "emergency_distance_m"):
        if not _number(getattr(config, name)) or getattr(config, name) < 0:
            raise ValueError("设备检查需要有限非负配置: " + name)
    started = clock()
    deadline = started + config.startup_timeout_s
    required_velocity = max(3, config.stop_stable_samples)
    frame_count = velocity_count = 0
    range_counts, last_ranges = {}, {}
    last_frame = last_velocity = None
    observed_frame = observed_velocity = None
    print("启动检查：保持停车，等待摄像头、底盘、云台和前向ToF的有效反馈……", flush=True)
    if wait_for_tof:
        print("当前底盘与云台保持零动作；有效距离稳定后将自动开始任务。Q/ESC或Ctrl+C停车。", flush=True)
    waiting_announced = False
    while True:
        try:
            io.stop_all()
            for source, service in (("IO", io), ("MEDIA", media)):
                if service.fault:
                    raise RuntimeError("DEVICE_CHECK_{}_FAULT: {}".format(source, service.fault))
            diagnostics, awaiting_registration = None, False
            diagnostics_at = clock()
            if wait_for_tof:
                # 显式处理注册状态；latest_telemetry仍只读取快照，不在读取方法里偷偷登记。
                io.poll_tof_registration()
                config = io.effective_config
                awaiting_registration = io.awaiting_tof_measurement
                diagnostics = io.latest_tof_diagnostics()
            elif viewer is not None:
                getter = getattr(io, "latest_tof_diagnostics", None)
                diagnostics = getter() if callable(getter) else None
            frame = media.latest(config.frame_max_age_s)
            telemetry = io.latest_telemetry()
        except Exception as exc:
            raise RuntimeError("DEVICE_CHECK_READ_FAILED: " + str(exc)) from exc
        now = clock()  # 读取耗时也算在数据年龄及总超时内。
        for source, service in (("IO", io), ("MEDIA", media)):
            if service.fault:
                raise RuntimeError("DEVICE_CHECK_{}_FAULT: {}".format(source, service.fault))
        failures, camera, pose, velocity, velocity_stamp, gimbal, front = _snapshot(
            frame, telemetry, config, now)
        if awaiting_registration:
            failures.append("FRONT_TOF_REGISTRATION_PENDING")
        if wait_for_tof:
            # 待测距期间也验证其余输入的时间顺序，不能被ToF失败掩盖相机/速度异常。
            if camera is not None:
                key = (camera["frame_id"], camera["received_at"])
                if (observed_frame is not None and key != observed_frame
                        and not (key[0] > observed_frame[0] and key[1] > observed_frame[1])):
                    failures.append("CAMERA_FRAME_ORDER_INVALID")
                else:
                    observed_frame = key
            if velocity_stamp is not None:
                if observed_velocity is not None and velocity_stamp < observed_velocity:
                    failures.append("VELOCITY_TIME_ORDER_INVALID")
                else:
                    observed_velocity = velocity_stamp
        tof_wait = (wait_for_tof and bool(failures)
                    and all(reason.startswith("FRONT_TOF_") and "BAD_STRUCTURE" not in reason
                            for reason in failures)
                    and _fresh_tof_wait(diagnostics, config, awaiting_registration, now, diagnostics_at))
        if tof_wait:
            # 只在其他设备确实正常时顺延；相机/底盘异常或ToF断流后仍有有界超时。
            deadline = now + config.startup_timeout_s
            if not waiting_announced:
                print("ToF有新鲜反馈但测量尚未就绪：保留相机并停车等待，不重新连接。", flush=True)
                waiting_announced = True
        if not failures:
            frame_key = (camera["frame_id"], camera["received_at"])
            if last_frame is not None and frame_key != last_frame and not (
                    frame_key[0] > last_frame[0] and frame_key[1] > last_frame[1]):
                failures.append("CAMERA_FRAME_ORDER_INVALID")
            if last_velocity is not None and velocity_stamp < last_velocity:
                failures.append("VELOCITY_TIME_ORDER_INVALID")
            if wait_for_tof:
                for item in front:
                    channel, stamp = item["channel"], item["received_at"]
                    if channel in last_ranges and stamp < last_ranges[channel]:
                        failures.append("FRONT_TOF_TIME_ORDER_INVALID")
            if not failures:
                if last_frame is None or frame_key != last_frame:
                    frame_count += 1
                    last_frame = frame_key
                if last_velocity is None or velocity_stamp > last_velocity:
                    velocity_count += 1
                    last_velocity = velocity_stamp
                if wait_for_tof:
                    for item in front:
                        channel, stamp = item["channel"], item["received_at"]
                        if channel not in last_ranges or stamp > last_ranges[channel]:
                            range_counts[channel] = range_counts.get(channel, 0) + 1
                            last_ranges[channel] = stamp
        if failures:
            frame_count = velocity_count = 0
            range_counts = {}
        ranges_ready = (not wait_for_tof or (bool(front)
                        and all(range_counts.get(item["channel"], 0) >= 3 for item in front)))
        ready = (not failures and frame_count >= 3 and velocity_count >= required_velocity
                 and ranges_ready and now <= deadline)
        if viewer is not None:
            state = ("PASSED" if ready else "WAIT_TOF_MEASUREMENT" if tof_wait
                     else "; ".join(failures) if failures else "CONFIRMING_NEW_SAMPLES")
            viewer.show(frame, diagnostics, state, now)
        if ready:
            report = {"status": "PASSED", "started_at": float(started), "completed_at": float(now),
                      "elapsed_s": float(now-started), "camera": camera,
                      "chassis_pose": pose, "chassis_velocity": velocity,
                      "velocity_received_at": velocity_stamp, "gimbal": gimbal,
                      "front_tof": front, "different_camera_frames": frame_count,
                      "different_stopped_velocity_samples": velocity_count}
            if wait_for_tof:
                report["different_valid_front_tof_samples"] = dict(range_counts)
            print("启动检查通过：图像 {}x{}，底盘停稳，云台反馈有效，前向ToF {}。".format(
                camera["width"], camera["height"],
                ", ".join("通道{}={:.3f}m".format(item["channel"], item["distance_m"]) for item in front)),
                flush=True)
            return report
        if not failures:
            failures = ["WAIT_NEW_CAMERA_FRAMES={}/3".format(frame_count),
                        "WAIT_NEW_STOPPED_VELOCITY_SAMPLES={}/{}".format(velocity_count, required_velocity)]
            if wait_for_tof:
                failures.append("WAIT_NEW_FRONT_TOF_SAMPLES=" + repr(range_counts))
        if now >= deadline:
            raise RuntimeError("DEVICE_CHECK_TIMEOUT: " + "; ".join(failures))
        sleep(min(.05, max(0.0, deadline-now)))
