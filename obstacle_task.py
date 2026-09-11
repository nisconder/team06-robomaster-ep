"""成员6：有证据的测距解释与麦克纳姆低速绕行。

【可以改】障碍图像算法、走廊规划、各阶段控制器；参数集中到config.py。
【不能改】未知不是畅通、单前向ToF不代表左右、原图只读、里程计投影、
完整生命周期、逐周期返回动作、重新接线成功且证据保存后才完成。
ToF反馈无效或可见走廊无法判断时停车；默认从当前画面判断走廊。
这里没有调用硬件或伪造无障碍数据。
"""
from __future__ import annotations

import math
import time
import numpy as np

from contracts import (EvidenceRequest, Frame, Meta, Motion, ObstacleObs,
                       TaskStep, ZERO, fresh)
from line_recovery import LineRecovery
from ground_vision import GroundVision
from vision_utils import hsv_mask


def _combine_clear(*values):
    # 已知障碍优先；没有任何有效证据时保留未知。
    if False in values:
        return False
    if True in values:
        return True
    return None


class ObstacleTask:
    def __init__(self, config):
        self.c = config
        self.recovery = LineRecovery(config)
        self.ground = GroundVision(config)
        self.reset()

    def _clear_task(self):
        self.side = None
        self.phase = "IDLE"
        self.after_stop = "SHIFT_OUT"
        self.bad = False
        self.started = 0.0
        self.paused_at = None
        self.origin = None
        self.last_pose = None
        self.pause_pose = None
        self.stop_count = 0
        self.last_velocity = None
        self.clear_count = 0
        self.last_clear_frame = None
        self.request = None
        self.request_at = 0.0
        self.attempt = 0

    def reset(self):
        self._detect_key = None
        self._seq = 0
        self._clear_task()
        self.recovery.reset()
        self.ground.reset()

    def _floor_clear(self, frame, roi):
        if frame is None:
            return None
        if self.c.obstacle_floor_hsv is None:
            return self.ground.clear(frame, roi)
        h, w = frame.image.shape[:2]
        left, top, right, bottom = roi
        crop = frame.image[int(top*h):int(bottom*h), int(left*w):int(right*w)]
        if crop.size == 0:
            return None
        # 【必须标定】floor HSV及ROI必须覆盖机器人整体走廊，含车宽和安全余量。
        ratio = np.count_nonzero(hsv_mask(crop, self.c.obstacle_floor_hsv)) / (crop.shape[0]*crop.shape[1])
        return bool(ratio >= self.c.obstacle_floor_clear_ratio)

    def detect(self, frame, telemetry):
        now = time.monotonic()
        distances = {"FRONT": [], "LEFT": [], "RIGHT": []}
        used_times, keys = [], []
        for channel, mount in self.c.tof_mounts.items():
            sample = telemetry.ranges.get(int(channel))
            if not fresh(sample, now, self.c.range_max_age_s):
                continue
            # 【不可二次换算】RobotIO已把SDK毫米转换成米；此处仅验证量程。
            value = sample.value
            if (not isinstance(value, (float, int)) or not math.isfinite(value) or
                    not mount["min_m"] <= value <= mount["max_m"]):
                continue
            direction = mount["direction"]
            if direction in distances:
                distances[direction].append(value)
                used_times.append(sample.received_at)
                keys.append((int(channel), sample.received_at))
        front = min(distances["FRONT"], default=None)
        left_range = min(distances["LEFT"], default=None)
        right_range = min(distances["RIGHT"], default=None)
        image_frame = frame if fresh(frame, now, self.c.frame_max_age_s) else None
        left_image = self._floor_clear(image_frame, self.c.obstacle_left_roi)
        right_image = self._floor_clear(image_frame, self.c.obstacle_right_roi)
        if left_image is not None or right_image is not None:
            used_times.append(image_frame.received_at)
            keys.append(("frame", image_frame.frame_id))
        key = tuple(keys)
        if key != self._detect_key:
            self._detect_key, self._seq = key, self._seq+1
        meta = Meta("local", min(used_times, default=now),
                    image_frame.frame_id if image_frame is not None else None, self._seq, None)
        return ObstacleObs(meta, None if front is None else front <= self.c.stop_distance_m, front,
                           _combine_clear(None if left_range is None else left_range >= self.c.side_clearance_m, left_image),
                           _combine_clear(None if right_range is None else right_range >= self.c.side_clearance_m, right_image))

    def start(self, obs, ctx, goal):
        self._clear_task()
        self.recovery.reset()
        self.started = obs.now
        self.bad = (not isinstance(goal, dict) or set(goal) != {"side"} or
                    goal.get("side") not in {"LEFT", "RIGHT"})
        if self.bad:
            return
        self.side, self.phase = goal["side"], "STOP"
        if fresh(obs.telemetry.pose, obs.now, self.c.telemetry_max_age_s):
            self.origin = obs.telemetry.pose.value
            self.last_pose = self.origin

    def pause(self, now):
        if self.paused_at is None:
            self.paused_at, self.pause_pose = now, self.last_pose
            self.recovery.pause(now)

    def resume(self, obs, now):
        if self.paused_at is not None:
            duration = now-self.paused_at
            self.started += duration
            self.request_at += duration
            self.paused_at = None
        self.recovery.resume(obs, now)
        # 重新确认停车样本及当前位置，然后恢复已验证的阶段；不按暂停计时盲走。
        if self.phase not in {"IDLE", "SAVE", "STOP"}:
            self.after_stop, self.phase = self.phase, "STOP"
        self.stop_count, self.last_velocity = 0, None

    def cancel(self, reason):
        self.recovery.cancel(reason)
        self._clear_task()

    def _progress(self, pose):
        """SDK坐标已由RobotIO转换；投影到本任务初始车体，不能用当前车头轴。"""
        dx, dy = pose[0]-self.origin[0], pose[1]-self.origin[1]
        angle = math.radians(self.origin[2])
        return dx*math.cos(angle)+dy*math.sin(angle), -dx*math.sin(angle)+dy*math.cos(angle)

    def _side_clear(self, obstacle, side):
        return obstacle.left_clear if side == "LEFT" else obstacle.right_clear

    def tick(self, obs, ctx, dt):
        if self.bad or self.side is None:
            return TaskStep("FAILED", ZERO, "BAD_INPUT")
        if self.paused_at is not None:
            return TaskStep("RUNNING", ZERO, "PAUSED")
        if obs.now-self.started > self.c.obstacle_timeout_s:
            return TaskStep("FAILED", ZERO, "TIMEOUT")
        if not fresh(obs.telemetry.pose, obs.now, self.c.telemetry_max_age_s):
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        pose = obs.telemetry.pose.value
        self.last_pose = pose
        if self.origin is None:
            self.origin = pose
        yaw_error = (pose[2]-self.origin[2]+180) % 360-180
        if self.phase not in {"REACQUIRE", "SAVE"} and abs(yaw_error) > self.c.obstacle_pose_drift_deg:
            return TaskStep("FAILED", ZERO, "NO_SAFE_PATH")
        if self.pause_pose is not None:
            if math.hypot(pose[0]-self.pause_pose[0], pose[1]-self.pause_pose[1]) > .05:
                return TaskStep("FAILED", ZERO, "NO_SAFE_PATH")
            self.pause_pose = None
        forward, right = self._progress(pose)
        sign = -1 if self.side == "LEFT" else 1
        outward = sign*right
        if self.phase == "SAVE":
            return self._save(obs, ctx, forward, right)
        obstacle = obs.obstacle
        if (not fresh(obstacle.meta, obs.now, self.c.range_max_age_s) or
                obs.frame is None or not fresh(obs.frame, obs.now, self.c.frame_max_age_s)):
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        if self.phase == "STOP":
            velocity = obs.telemetry.velocity
            if not fresh(velocity, obs.now, self.c.telemetry_max_age_s):
                self.stop_count = 0
                return TaskStep("RUNNING", ZERO, "STALE_INPUT")
            if velocity.received_at != self.last_velocity:
                self.last_velocity = velocity.received_at
                f, r, yaw = velocity.value
                stopped = abs(f) <= self.c.stop_velocity_mps and abs(r) <= self.c.stop_velocity_mps and abs(yaw) <= self.c.stop_yaw_dps
                self.stop_count = self.stop_count+1 if stopped else 0
            if self.stop_count < self.c.stop_stable_samples:
                return TaskStep("RUNNING", ZERO, "STOPPING_FOR_OBSTACLE")
            if self.after_stop == "SHIFT_OUT" and self._side_clear(obstacle, self.side) is not True:
                return TaskStep("RUNNING", ZERO, "NO_SAFE_PATH")
            self.phase = self.after_stop
            return TaskStep("RUNNING", ZERO, "OBSTACLE_STOP_CONFIRMED")
        if self.phase == "SHIFT_OUT":
            if outward >= self.c.obstacle_shift_m:
                self.phase = "PASS"
                return TaskStep("RUNNING", ZERO, "SHIFT_COMPLETE")
            if self._side_clear(obstacle, self.side) is not True:
                return TaskStep("RUNNING", ZERO, "NO_SAFE_PATH")
            return TaskStep("RUNNING", Motion(0.0, sign*self.c.obstacle_mps, 0.0), "SHIFT_OUT")
        if self.phase == "PASS":
            floor_clear = self._floor_clear(obs.frame, self.c.obstacle_pass_roi)
            if obs.frame.frame_id != self.last_clear_frame:
                self.last_clear_frame = obs.frame.frame_id
                self.clear_count = self.clear_count+1 if floor_clear is True else 0
            # 【不可删除任一条件】实测长度+当前原图走廊连续畅通，二者共同证明越过。
            if (forward >= self.c.obstacle_pass_m and
                    self.clear_count >= self.c.obstacle_clear_stable_frames and obstacle.ahead is False):
                self.phase = "RETURN"
                return TaskStep("RUNNING", ZERO, "OBSTACLE_PASSED_GEOMETRY")
            if obstacle.ahead is not False or floor_clear is not True:
                return TaskStep("RUNNING", ZERO, "NO_SAFE_PATH")
            return TaskStep("RUNNING", Motion(self.c.obstacle_mps, 0.0, 0.0), "PASS_OBSTACLE")
        if self.phase == "RETURN":
            line = obs.line
            if (fresh(line.meta, obs.now, self.c.vision_max_age_s) and line.visible
                    and line.error_x is not None and abs(line.error_x) <= self.c.line_reacquire_error):
                self.recovery.start(obs, ctx, {"cause": "REACQUIRE", "last_error_x": line.error_x})
                self.phase = "REACQUIRE"
                return TaskStep("RUNNING", ZERO, "REACQUIRE_AFTER_OBSTACLE")
            if outward <= .03:
                self.recovery.start(obs, ctx, {"cause": "REACQUIRE", "last_error_x": line.error_x if line.visible else None})
                self.phase = "REACQUIRE"
                return TaskStep("RUNNING", ZERO, "REACQUIRE_AFTER_OBSTACLE")
            inward = "RIGHT" if self.side == "LEFT" else "LEFT"
            if self._side_clear(obstacle, inward) is not True or obstacle.ahead is not False:
                return TaskStep("RUNNING", ZERO, "NO_SAFE_PATH")
            return TaskStep("RUNNING", Motion(0.0, -sign*self.c.obstacle_mps, 0.0), "RETURN_TO_LINE")
        if self.phase == "REACQUIRE":
            step = self.recovery.tick(obs, ctx, dt)
            if step.status == "SUCCEEDED":
                self.phase = "SAVE"
                return self._save(obs, ctx, forward, right)
            return step
        return TaskStep("FAILED", ZERO, "BAD_INPUT")

    def _save(self, obs, ctx, forward, right):
        if self.request is not None:
            receipt = ctx.receipts.get(self.request.request_id)
            if receipt is not None and receipt.status == "SAVED":
                return TaskStep("SUCCEEDED", ZERO, "OBSTACLE_AVOIDED")
            if receipt is not None and receipt.status == "FAILED":
                if self.attempt > self.c.evidence_save_retries:
                    return TaskStep("FAILED", ZERO, "SAVE_FAILED")
                self.request = None
            elif obs.now-self.request_at > self.c.save_timeout_s:
                return TaskStep("FAILED", ZERO, "TIMEOUT")
            else:
                return TaskStep("RUNNING", ZERO, "WAIT_SAVE")
        if obs.frame is None or not fresh(obs.frame, obs.now, self.c.frame_max_age_s):
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        self.attempt += 1
        frame = Frame(obs.frame.frame_id, obs.frame.received_at, obs.frame.image.copy())
        self.request = EvidenceRequest(
            "%s:obstacle_pass:%d:%d" % (ctx.run_id, int(self.started*1000), self.attempt),
            ctx.run_id, "obstacle_pass", frame, None, "Team %s avoided obstacle and recovered line" % ctx.team_id,
            {"side": self.side, "forward_m": forward, "right_m": right,
             "line_reacquired": True, "cause": "REACQUIRE"})
        self.request_at = obs.now
        return TaskStep("RUNNING", ZERO, "SAVE_OBSTACLE_PASS", self.request)
