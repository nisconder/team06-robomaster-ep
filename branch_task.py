"""成员7：两类岔路的检测、选路和通过。

【可以改】彩线扫描几何、灯与支路匹配、经过标定的拥堵识别、支路跟随控制器。
【不能改】不知道就返回None；选择后锁定fork_id/path_id；不能凭岔路出现次序选路；
通过并稳定接线才成功；失败/成功周期动作全零；不能直接调用SDK或修改ctx。
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from contracts import (BranchObs, BranchPath, EvidenceRequest, Frame, Meta,
                       Motion, TaskStep, ZERO, fresh, meta_key)
from vision_utils import hsv_mask
from ground_vision import GroundVision


def _runs(mask, row, min_pixels):
    """连续色带在扫描线的中心；先要求邻近三行有像素，避免单点噪声。"""
    row = max(1, min(mask.shape[0]-2, int(row)))
    present = np.count_nonzero(mask[row-1:row+2], axis=0) >= 2
    edges = np.diff(np.r_[False, present, False].astype(np.int8))
    return [(float(a+b-1)/2, int(b-a)) for a, b in
            zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if b-a >= min_pixels]


class BranchTask:
    def __init__(self, config):
        self.c = config
        self.ground = GroundVision(config)
        self.reset()

    def _clear_task(self):
        self.goal = None
        self.bad = False
        self.started = 0.0
        self.paused_at = None
        self.origin = None
        self.last_pose = None
        self.pause_pose = None
        self.track_gate_px = None
        self.last_aim = None
        self.last_seen = 0.0
        self.last_frame = None
        self.stable_count = 0
        self.clear_count = 0
        self.request = None
        self.request_at = 0.0
        self.attempt = 0

    def reset(self):
        self._fork_no = 0
        self._fork_id = ""
        self._retire_requested = False
        self._absent_frames = 0
        self._last_detect_frame = None
        self._last_detection = None
        self._light_stability = {}
        self._clear_task()

    def _congestion(self, frame, aim):
        h, w = frame.image.shape[:2]
        if self.c.branch_congestion_hsv is None:
            x, y = aim[0]/w, aim[1]/h
            half = self.c.branch_roi_halfwidth_ratio
            clear = self.ground.clear(frame, (x-half, max(.4, y-.08), x+half, min(.98, y+.12)))
            return None if clear is None else not clear
        # 【必须现场标定】框必须完整覆盖支路障碍所在区域；HSV只适用于已知拥堵物。
        half = self.c.branch_roi_halfwidth_ratio * w
        x, y = aim
        left, right = int(x-half), int(x+half)
        top, bottom = int(y-.24*h), int(y+.05*h)
        if left < 0 or right > w or top < 0 or bottom > h:
            return None
        crop = frame.image[top:bottom, left:right]
        if crop.size == 0:
            return None
        ratio = float(np.count_nonzero(hsv_mask(crop, self.c.branch_congestion_hsv))) / (crop.shape[0]*crop.shape[1])
        if ratio >= self.c.branch_congestion_blocked_ratio:
            return True
        if ratio <= self.c.branch_congestion_clear_ratio:
            return False
        return None

    def detect(self, frame, lights, obstacle):
        if frame is None:
            return BranchObs(Meta("local", 0.0, None, 0, None), self._fork_id, False, ())
        if frame.frame_id == self._last_detect_frame:
            return self._last_detection
        if self.c.branch_congestion_hsv is None:
            # 【可优化】主控只在驾驶视角调用本检测器；普通直线帧也要学习地面。
            # 宽Y形蓝线本身不满足地面模型的窄线参照条件，不能等到岔路才首次学习。
            # 只预热本任务自己的模型，不把此处返回值当作支路畅通；每条支路仍复核ROI。
            self.ground.clear(frame, (.10, .86, .90, .98))
        h, w = frame.image.shape[:2]
        meta = Meta("local", frame.received_at, frame.frame_id, frame.frame_id, None)
        mask = hsv_mask(frame.image, self.c.line_hsv_ranges)
        near = _runs(mask, self.c.branch_scan_y_near*h, self.c.branch_min_pixels)
        far = _runs(mask, self.c.branch_scan_y_far*h, self.c.branch_min_pixels)
        # 基线用于Y形/两路岔口；横排无连接彩块不能仅凭两个亮点当作岔路。
        pair = None
        if len(near) == 1 and len(far) == 2:
            a, b = sorted(far)
            if b[0]-a[0] >= self.c.branch_min_separation_ratio*w and a[0] < near[0][0] < b[0]:
                # 验证两段彩线在二维同一连通域里连接到车前色带。
                count, labels = cv2.connectedComponents(mask)
                ny, fy = int(self.c.branch_scan_y_near*h), int(self.c.branch_scan_y_far*h)
                component = labels[ny, int(near[0][0])]
                if component and all(labels[fy, int(p[0])] == component for p in (a, b)):
                    pair = (a, b)
        if pair is None:
            self._absent_frames += 1
            if self._retire_requested and self._absent_frames >= self.c.branch_clear_frames:
                self._fork_id = ""
                self._retire_requested = False
            result = BranchObs(meta, self._fork_id, False, ())
        else:
            self._absent_frames = 0
            if not self._fork_id:
                self._fork_no += 1
                self._fork_id = "fork-%04d" % self._fork_no
            aims = [(pair[0][0], self.c.branch_scan_y_far*h),
                    (pair[1][0], self.c.branch_scan_y_far*h)]
            assigned = [[], []]
            for light in lights:
                if not light.round or not fresh(light.meta, frame.received_at, self.c.vision_max_age_s):
                    continue
                if light.meta.frame_id != frame.frame_id:
                    continue
                distances = [abs(light.bbox.cx-aim[0])/w for aim in aims]
                best = min(range(2), key=distances.__getitem__)
                # 灯必须在引导点上方；两个支路等距时关联不明确，拒绝猜测。
                if (distances[best] <= self.c.branch_light_assoc_max_ratio and
                        abs(distances[0]-distances[1]) > .04 and
                        0 <= aims[best][1]-light.bbox.cy <= .65*h):
                    assigned[best].append(light.track_id)
            paths = tuple(BranchPath(self._fork_id+":"+side.lower(), side, aim,
                                     assigned[i][0] if len(assigned[i]) == 1 else None,
                                     self._congestion(frame, aim))
                          for i, (side, aim) in enumerate(zip(("LEFT", "RIGHT"), aims)))
            result = BranchObs(meta, self._fork_id, True, paths)
        self._last_detect_frame, self._last_detection = frame.frame_id, result
        return result

    def choose(self, obs, ctx):
        branch = obs.branch
        if (not branch.visible or len(branch.paths) != 2 or branch.fork_id in ctx.completed_fork_ids
                or not fresh(branch.meta, obs.now, self.c.vision_max_age_s)):
            return None
        lamps = {light.track_id: light for light in obs.lights
                 if light.round and fresh(light.meta, obs.now, self.c.vision_max_age_s)}
        self._light_stability = {key: value for key, value in self._light_stability.items()
                                 if key in lamps}
        for light_id, light in lamps.items():
            previous_key, previous_color, count = self._light_stability.get(light_id, (None, None, 0))
            if meta_key(light.meta) != previous_key:
                count = count+1 if light.color == previous_color else 1
                self._light_stability[light_id] = (meta_key(light.meta), light.color, count)
        mode = self.c.branch_mode
        if mode == "auto":
            # 有圆灯却关联不明时保持灯控不确定，不能降级到拥堵规则绕过红灯。
            mode = "light" if lamps or any(path.light_id is not None for path in branch.paths) else "congestion"
        if mode == "light":
            colors = []
            for path in branch.paths:
                light = lamps.get(path.light_id)
                if light is None:
                    return None
                colors.append(light.color)
            # 两绿、未知、关联到同一灯都不任意选。默认要求另一支明确为红。
            if len({p.light_id for p in branch.paths}) != 2 or sorted(colors) != ["GREEN", "RED"]:
                return None
            path = branch.paths[colors.index("GREEN")]
            if self._light_stability[path.light_id][2] >= self.c.green_stable_frames:
                return path.path_id
        elif mode == "congestion":
            states = [path.congested for path in branch.paths]
            if None not in states and states.count(False) == 1 and states.count(True) == 1:
                return branch.paths[states.index(False)].path_id
        return None

    def start(self, obs, ctx, goal):
        self._clear_task()
        self.started = self.last_seen = obs.now
        self.bad = (not isinstance(goal, dict) or set(goal) != {"fork_id", "path_id"} or
                    not all(isinstance(goal.get(key), str) for key in ("fork_id", "path_id")))
        if self.bad:
            return
        path = next((path for path in obs.branch.paths if path.path_id == goal["path_id"]), None)
        if (not obs.branch.visible or obs.branch.fork_id != goal["fork_id"] or path is None
                or goal["fork_id"] in ctx.completed_fork_ids):
            self.bad = True
            return
        self.goal, self.last_aim = dict(goal), path.aim
        others = [abs(p.aim[0]-path.aim[0]) for p in obs.branch.paths if p.path_id != path.path_id]
        self.track_gate_px = min(others)*.45 if others else None
        if fresh(obs.telemetry.pose, obs.now, self.c.telemetry_max_age_s):
            self.origin = obs.telemetry.pose.value
            self.last_pose = self.origin

    def pause(self, now):
        if self.paused_at is None:
            self.paused_at = now
            self.pause_pose = self.last_pose

    def resume(self, obs, now):
        if self.paused_at is not None:
            duration = now-self.paused_at
            self.started += duration
            self.request_at += duration
            self.last_seen += duration
            self.paused_at = None
        self.stable_count = self.clear_count = 0
        self.last_frame = None

    def cancel(self, reason):
        self._clear_task()

    def _distance(self, pose):
        dx, dy = pose[0]-self.origin[0], pose[1]-self.origin[1]
        return math.hypot(dx, dy)  # 通过距离不依赖转向后的车体坐标。

    def tick(self, obs, ctx, dt):
        if self.bad or self.goal is None:
            return TaskStep("FAILED", ZERO, "BAD_INPUT")
        if self.paused_at is not None:
            return TaskStep("RUNNING", ZERO, "PAUSED")
        if obs.now-self.started > self.c.branch_timeout_s:
            return TaskStep("FAILED", ZERO, "TIMEOUT")
        if not fresh(obs.telemetry.pose, obs.now, self.c.telemetry_max_age_s):
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        if self.origin is None:
            self.origin = obs.telemetry.pose.value
        pose = obs.telemetry.pose.value
        self.last_pose = pose
        if self.pause_pose is not None:
            delta = math.hypot(pose[0]-self.pause_pose[0], pose[1]-self.pause_pose[1])
            yaw_delta = abs((pose[2]-self.pause_pose[2]+180) % 360-180)
            # 【不可删除】停车中若被移动/朝向明显变化，旧支路像素目标不能继续使用。
            if delta > .05 or yaw_delta > self.c.obstacle_pose_drift_deg:
                return TaskStep("FAILED", ZERO, "TARGET_LOST")
            self.pause_pose = None
        if self.request is not None:
            receipt = ctx.receipts.get(self.request.request_id)
            if receipt is not None and receipt.status == "SAVED":
                if self._absent_frames >= self.c.branch_clear_frames:
                    self._fork_id = ""
                    self._retire_requested = False
                else:
                    self._retire_requested = True
                return TaskStep("SUCCEEDED", ZERO, "BRANCH_PASSED")
            if receipt is not None and receipt.status == "FAILED":
                if self.attempt > self.c.evidence_save_retries:
                    return TaskStep("FAILED", ZERO, "SAVE_FAILED")
                self.request = None
            elif obs.now-self.request_at > self.c.save_timeout_s:
                return TaskStep("FAILED", ZERO, "TIMEOUT")
            else:
                return TaskStep("RUNNING", ZERO, "WAIT_SAVE")
        if (obs.frame is None or not fresh(obs.frame, obs.now, self.c.frame_max_age_s) or
                not fresh(obs.branch.meta, obs.now, self.c.vision_max_age_s)):
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        h, w = obs.frame.image.shape[:2]
        aim = None
        if obs.branch.visible:
            if obs.branch.fork_id != self.goal["fork_id"]:
                return TaskStep("FAILED", ZERO, "TARGET_LOST")
            path = next((p for p in obs.branch.paths if p.path_id == self.goal["path_id"]), None)
            if path is not None:
                if path.light_id is not None:
                    lamp = next((item for item in obs.lights if item.track_id == path.light_id and
                                 fresh(item.meta, obs.now, self.c.vision_max_age_s)), None)
                    if lamp is None or lamp.color != "GREEN":
                        return TaskStep("RUNNING", ZERO, "WAIT_SELECTED_GREEN")
                aim = path.aim
                others = [abs(p.aim[0]-aim[0]) for p in obs.branch.paths if p.path_id != path.path_id]
                if others:
                    self.track_gate_px = min(others)*.45
        else:
            # 分叉退出画面后只接连续跟踪到的那一条，不能拿全局最近彩线偷换目标。
            mask = hsv_mask(obs.frame.image, self.c.line_hsv_ranges)
            points = _runs(mask, self.c.branch_scan_y_far*h, self.c.branch_min_pixels)
            if points:
                candidate = min(points, key=lambda p: abs(p[0]-self.last_aim[0]))
                gate = self.c.branch_entry_line_max_jump*w
                if self.track_gate_px is not None:
                    gate = min(gate, self.track_gate_px)
                if abs(candidate[0]-self.last_aim[0]) <= gate:
                    aim = (candidate[0], self.c.branch_scan_y_far*h)
        if aim is None:
            self.stable_count = self.clear_count = 0
            if obs.now-self.last_seen > self.c.branch_lost_timeout_s:
                return TaskStep("FAILED", ZERO, "TARGET_LOST")
            # 有限停车重找：让下一个新画面重建同一支路线，不盲目转向另一支。
            return TaskStep("RUNNING", ZERO, "TARGET_LOST")
        self.last_aim, self.last_seen = aim, obs.now
        error = (aim[0]-w/2)/(w/2)
        if obs.frame.frame_id != self.last_frame:
            self.last_frame = obs.frame.frame_id
            self.clear_count = 0 if obs.branch.visible else self.clear_count+1
            aligned = abs(error) <= self.c.line_reacquire_error
            self.stable_count = self.stable_count+1 if aligned else 0
        passed = (self._distance(obs.telemetry.pose.value) >= self.c.branch_commit_distance_m and
                  self.clear_count >= self.c.branch_clear_frames and
                  self.stable_count >= self.c.line_stable_frames)
        if passed:
            self.attempt += 1
            frame = Frame(obs.frame.frame_id, obs.frame.received_at, obs.frame.image.copy())
            self.request = EvidenceRequest(
                "%s:branch_pass:%s:%d" % (ctx.run_id, self.goal["fork_id"], self.attempt),
                ctx.run_id, "branch_pass", frame, None, "Team %s entered selected branch" % ctx.team_id,
                dict(self.goal, entered_distance_m=self._distance(obs.telemetry.pose.value)))
            self.request_at = obs.now
            return TaskStep("RUNNING", ZERO, "SAVE_BRANCH_PASS", self.request)
        obstacle = obs.obstacle
        if not fresh(obstacle.meta, obs.now, self.c.range_max_age_s) or obstacle.ahead is not False:
            return TaskStep("RUNNING", ZERO, "NO_SAFE_PATH")
        yaw = max(-self.c.max_yaw_right_dps, min(self.c.max_yaw_right_dps, self.c.branch_yaw_kp*error))
        speed = self.c.branch_forward_mps * max(.25, 1-min(abs(error), 1))
        return TaskStep("RUNNING", Motion(speed, 0.0, yaw), "ENTERING_BRANCH")
