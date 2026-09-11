"""你的任务之二：红灯停车（原分工第6项，沿用TrafficLight接口）。

你同时负责media_service.py的图像采集。本文件只消费主控传来的Frame，不能再读相机。
【可以改】HSV、圆度筛选、几何关联和跟踪算法；残片参数在下方常量，撤灯门槛在config.py。
【不能改】公共签名、未知不放行、只读输入、零动作等待、不同新样本累计次数。
已发出的截图须等回执；撤灯太快未拍到停车红灯帧时不伪造证据。不得调用SDK或改ctx。
v1.1：助教可从任意方向突然放入红灯。external模式全画面首次检测即停车，
仅排除主控此前已可靠登记的固定岔路灯，不用当前帧新关联吞掉突入红灯。
第6项规则补充：默认临时红灯持续消失后恢复；green模式仍按同灯变绿。
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from contracts import (BBox, EvidenceRequest, Frame, LightObs, Meta, TaskStep,
                       ZERO, fresh, meta_key)
from fixed_lights import FixedLightRegistry


# 【我的算法参数：可现场优化】只对已经看见过的临时红灯检查残片，不扩大首次停车范围。
# 只检查已确认红圆的原始框，不向外扩到邻近S1标签红边。
# 至少8像素且达到原框面积的5%，避免零星红噪声拖住车辆。
_RED_FRAGMENT_MIN_PIXELS = 8
_RED_FRAGMENT_AREA_RATIO = .05


class TrafficLight:
    def __init__(self, config):
        self.c = config
        self._fixed_registry = FixedLightRegistry(config.fixed_light_template_dir)
        self.reset()

    @property
    def fixed_template_ids(self):
        """课前登记的可信模板身份；主控启动时加入固定灯白名单。"""
        return self._fixed_registry.ids

    def _clear_task(self):
        self.target = None
        self.started = 0.0
        self.paused_at = None
        self.bad = False
        self.stop_count = 0
        self.green_count = 0
        self.last_velocity = None
        self.last_green = None
        self.request = None
        self.request_at = 0.0
        self.attempt = 0
        self.red_saved = False
        self._other_stop_ids = set()
        self._release_mode = "green"
        self._wait_pose = None
        self._red_watch_boxes = {}
        self._reset_absence()

    def _reset_absence(self):
        self._absent_count = 0
        self._absent_since = None
        self._last_clear_frame = None

    def reset(self):
        self._tracks = {}
        self._fixed_branch_light_ids = set()
        self._next_track = 1
        self._last_frame = None
        self._detected_frame_key = None
        self._raw_red_mask = None
        self._last_result = ()
        self._clear_task()

    def detect(self, frame):
        """【可优化】同一帧幂等；匹配仅使用几何，不把颜色写进灯ID。"""
        if frame is None:
            return ()
        if frame.frame_id == self._last_frame:
            return self._last_result
        image = frame.image
        h, w = image.shape[:2]
        # 【我的优化】一帧只转一次HSV，红/绿共用；不缩图，坐标仍对应原始像素。
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gate = None
        if self.c.traffic_mode != "external":
            x1, y1, x2, y2 = self.c.light_roi
            gate = np.zeros((h, w), np.uint8)
            gate[int(y1*h):int(y2*h), int(x1*w):int(x2*w)] = 255
        candidates = []
        raw_red_mask = None
        colors = {"RED": (((0, 100, 110), (10, 255, 255)),
                          ((170, 100, 110), (179, 255, 255))),
                  "GREEN": (((35, 85, 90), (90, 255, 255)),)}
        for color, ranges in colors.items():
            mask = np.zeros((h, w), np.uint8)
            for low, high in ranges:
                mask |= cv2.inRange(hsv, np.asarray(low, np.uint8), np.asarray(high, np.uint8))
            if color == "RED":
                # 原始颜色掩码留给撤灯复核，不能先用圆形/形态学筛选抹掉残片。
                raw_red_mask = mask
            if gate is not None:
                mask = cv2.bitwise_and(mask, gate)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            for contour in contours:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                if area < self.c.light_min_area_px or perimeter <= 0:
                    continue
                circularity = 4 * math.pi * area / (perimeter * perimeter)
                x, y, bw, bh = cv2.boundingRect(contour)
                _, radius = cv2.minEnclosingCircle(contour)
                circle_fill = area/(math.pi*radius*radius) if radius > 0 else 0
                # 方形的圆度约0.785，单靠圆度会把红方块误当灯；外接圆填充率排除它。
                if (circularity < self.c.light_min_circularity or circle_fill < .70
                        or not 0.65 <= bw / bh <= 1.55):
                    continue
                candidates.append((color, BBox(float(x), float(y), float(x+bw), float(y+bh))))
        self._tracks = {k: v for k, v in self._tracks.items()
                        if 0 <= frame.received_at-v[1] <= self.c.light_track_ttl_s}
        result = []
        max_distance = self.c.light_track_max_distance_ratio * math.hypot(w, h)
        candidates.sort(key=lambda item: item[1].cx)
        # 【第6项可优化区】先用同一份旧轨迹计算匹配，再一起更新。
        # 必须互为明确的最近对象；位置含糊就新建ID。green模式不能据新ID放行。
        # 不能按颜色分配ID，否则同一盏灯由红变绿后无法保持身份。
        by_candidate, by_track = {}, {}
        for index, (_, box) in enumerate(candidates):
            by_candidate[index] = []
            for key, previous in self._tracks.items():
                old_box = previous[0]
                distance = math.hypot(box.cx-old_box.cx, box.cy-old_box.cy)
                if (distance <= max_distance and .55 <= box.width/max(old_box.width, 1) <= 1.8
                        and .55 <= box.height/max(old_box.height, 1) <= 1.8):
                    by_candidate[index].append((distance, key))
                    by_track.setdefault(key, []).append((distance, index))
        matches = {}
        for index, (_, box) in enumerate(candidates):
            choices = sorted(by_candidate[index])
            if not choices:
                continue
            distance, key = choices[0]
            rivals = sorted(by_track[key])
            # 最优匹配至少比第二名好一小段距离，拒绝两灯等距/近等距串号。
            margin = max(3.0, .15*min(box.width, box.height))
            if (rivals[0][1] == index
                    and (len(choices) == 1 or choices[1][0]-distance > margin)
                    and (len(rivals) == 1 or rivals[1][0]-distance > margin)):
                matches[index] = key
        for index, (color, box) in enumerate(candidates):
            key = matches.get(index)
            if key is None:
                key = "light-%04d" % self._next_track
                self._next_track += 1
                previous_color, color_count = None, 0
            else:
                previous_color, color_count = self._tracks[key][2:]
            color_count = color_count + 1 if color == previous_color else 1
            self._tracks[key] = (box, frame.received_at, color, color_count)
            # 圆度是筛选指标，并非经过标定的概率；不虚构confidence。
            result.append(LightObs(Meta("local", frame.received_at, frame.frame_id,
                                        frame.frame_id, None), key, color, box, True))
        fixed = self._fixed_registry.identify(frame, [item.bbox for item in result])
        # 几何跟踪ID与模板固定身份分开；仅本帧模板复核成功才输出fixed身份。
        result = [LightObs(item.meta, fixed.get(index, item.track_id), item.color, item.bbox, item.round)
                  for index, item in enumerate(result)]
        self._last_frame, self._last_result = frame.frame_id, tuple(result)
        self._raw_red_mask = raw_red_mask
        # 【不可省略】成功检测且结果为空，才是“本帧没有灯”；未检测/失败不是空场景。
        self._detected_frame_key = (frame.frame_id, frame.received_at)
        return self._last_result

    def set_fixed_branch_light_ids(self, ids):
        """【主控调用】仅传先前可靠登记的固定灯ID，不能传当前帧临时关联结果。"""
        self._fixed_branch_light_ids = set(ids)

    def associated_road_lights(self, obs):
        """v1.1公开关联接口：external是非固定圆灯；road使用标定道路ROI。"""
        if obs.frame is None or not fresh(obs.frame, obs.now, self.c.frame_max_age_s):
            return []
        if self.c.traffic_mode == "external":
            return [light for light in obs.lights if light.round and
                    fresh(light.meta, obs.now, self.c.vision_max_age_s) and
                    light.track_id not in self._fixed_branch_light_ids]
        roi = self.c.current_road_light_roi
        if roi is None:
            return []  # 未标定空间关联不能声称属于当前道路。
        h, w = obs.frame.image.shape[:2]
        branch_ids = {path.light_id for path in obs.branch.paths} if obs.branch.visible else set()
        return [light for light in obs.lights if light.round and
                fresh(light.meta, obs.now, self.c.vision_max_age_s) and
                light.track_id not in branch_ids and
                roi[0] <= light.bbox.cx/w <= roi[2] and
                roi[1] <= light.bbox.cy/h <= roi[3]]

    def current_stop_light(self, obs):
        candidates = self.associated_road_lights(obs)
        if self.c.traffic_mode == "external":
            reds = [light for light in candidates if light.color == "RED"]
            if reds:
                # 任一新圆红灯立即停车；多个同时出现时锁定最大灯，其他仍由主控观察。
                return max(reds, key=lambda light: light.bbox.width*light.bbox.height).track_id
            return None
        if len(candidates) != 1 or candidates[0].color != "RED":
            return None
        light = candidates[0]
        track = self._tracks.get(light.track_id)
        # 可供替换检测器输出直接使用，但默认检测器要求连续不同帧确认红灯。
        if track is not None and track[3] < self.c.light_red_stable_frames:
            return None
        return light.track_id

    def ambiguous_current_light(self, obs):
        """有当前道路圆灯候选但不能唯一明确放行/停车时，主控停车观察。"""
        if self.c.traffic_mode == "external":
            # 已进入等待时由tick保持停车；外部红灯首次出现不依赖ROI标定。
            return any(light.color == "UNKNOWN" for light in self.associated_road_lights(obs))
        if self.c.current_road_light_roi is None:
            return True
        candidates = self.associated_road_lights(obs)
        if len(candidates) > 1:
            return True
        if len(candidates) == 1:
            light = candidates[0]
            if light.color == "UNKNOWN":
                return True
            if light.color == "RED" and self.current_stop_light(obs) is None:
                return True
        return False

    def start(self, obs, ctx, goal):
        self._clear_task()
        self.started = obs.now
        self.bad = (not isinstance(goal, dict) or set(goal) != {"light_id"} or
                    not isinstance(goal.get("light_id"), str) or not goal.get("light_id"))
        self.target = None if self.bad else goal["light_id"]
        # 开始时锁定规则；固定岔路红灯即使由主控抢占，也不能套用临时撤灯规则。
        if self.c.traffic_mode == "external" and self.target not in self._fixed_branch_light_ids:
            self._release_mode = self.c.external_light_release
        if fresh(obs.telemetry.gimbal, obs.now, self.c.telemetry_max_age_s):
            self._wait_pose = obs.telemetry.gimbal.value
        if self._release_mode == "red_removed":
            self._remember_reds([item for item in self.associated_road_lights(obs) if item.color == "RED"])

    def pause(self, now):
        if self.paused_at is None:
            self.paused_at = now

    def resume(self, obs, now):
        if self.paused_at is not None:
            duration = now-self.paused_at
            self.started += duration
            self.request_at += duration
            self.paused_at = None
        self.green_count = self.stop_count = 0
        self.last_green = self.last_velocity = None
        self._reset_absence()

    def cancel(self, reason):
        self._clear_task()

    def _remember_reds(self, reds):
        """已确认临时红灯才建立局部参考；ID变化但框明显重合时合并，保留多灯位置。"""
        for light in reds:
            b = light.bbox
            for key, old in tuple(self._red_watch_boxes.items()):
                overlap = (max(0., min(b.x2, old.x2)-max(b.x1, old.x1))
                           * max(0., min(b.y2, old.y2)-max(b.y1, old.y1)))
                if key != light.track_id and overlap > .5*min(b.width*b.height, old.width*old.height):
                    del self._red_watch_boxes[key]
            self._red_watch_boxes[light.track_id] = b

    def _red_fragment_visible(self):
        """【可优化】减少手指/边缘截断后非圆红灯被误判撤走；不能据残片伪造截图。"""
        mask = self._raw_red_mask
        if mask is None:
            return True  # 没有本帧颜色处理结果，不把它当作已撤灯。
        h, w = mask.shape
        for box in self._red_watch_boxes.values():
            # 临时灯之外的静态红标签不是灯的残片；移动后仍呈圆的灯由全画面detect发现。
            x1, x2 = max(0, math.floor(box.x1)), min(w, math.ceil(box.x2))
            y1, y2 = max(0, math.floor(box.y1)), min(h, math.ceil(box.y2))
            pixels = np.count_nonzero(mask[y1:y2, x1:x2])
            if pixels >= max(_RED_FRAGMENT_MIN_PIXELS, box.width*box.height*_RED_FRAGMENT_AREA_RATIO):
                return True
        return False

    def _red_evidence(self, obs, ctx, light):
        """【不可伪造】必须同一有效画面仍有红灯，且实测已停，才能申请停车截图。"""
        if (self.red_saved or self.request is not None or light is None or light.color != "RED"
                or self.stop_count < self.c.stop_stable_samples or obs.frame is None
                or not fresh(obs.frame, obs.now, self.c.frame_max_age_s)
                or light.meta.frame_id != obs.frame.frame_id):
            return None
        self.attempt += 1
        frame = Frame(obs.frame.frame_id, obs.frame.received_at, obs.frame.image.copy())
        velocity = obs.telemetry.velocity
        self.request = EvidenceRequest(
            "%s:red_stop:%s:%d" % (ctx.run_id, self.target, self.attempt), ctx.run_id,
            "red_stop", frame, None, "Team %s stopped at red light" % ctx.team_id,
            {"light_id": light.track_id, "trigger_light_id": self.target,
             "velocity_received_at": velocity.received_at,
             "velocity": list(velocity.value), "stopped_samples": self.stop_count})
        self.request_at = obs.now
        return self.request

    def _tick_red_removed(self, obs, ctx):
        """【第6项可优化区】保持公共tick接口；帧数和时长门槛只在config调整。

        不能用目标ID丢失直接放行：要检查整帧所有临时红灯/未知灯。
        单帧漏检、重复帧、断流、检测未运行、云台转走均不能当作撤灯。
        """
        frame = obs.frame
        pose = obs.telemetry.gimbal
        if (frame is None or not fresh(frame, obs.now, self.c.frame_max_age_s)
                or self._detected_frame_key != (frame.frame_id, frame.received_at)
                or tuple(obs.lights) != self._last_result
                or any(item.meta.frame_id != frame.frame_id
                       or not fresh(item.meta, obs.now, self.c.vision_max_age_s) for item in obs.lights)
                or not fresh(pose, obs.now, self.c.telemetry_max_age_s)):
            self._reset_absence()
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        lights = self.associated_road_lights(obs)
        reds = [item for item in lights if item.color == "RED"]
        if reds or any(item.color == "UNKNOWN" for item in lights):
            self._reset_absence()
            if reds:
                # 红灯仍可见时刷新视角；撤灯确认期不跟随云台新方向修改基准。
                self._wait_pose = pose.value
                self._remember_reds(reds)
                light = max(reds, key=lambda item: item.bbox.width*item.bbox.height)
                evidence = self._red_evidence(obs, ctx, light)
                return TaskStep("RUNNING", ZERO, "WAIT_RED_REMOVAL", evidence)
            return TaskStep("RUNNING", ZERO, "UNKNOWN_LIGHT")
        if self.attempt > 0 and not self.red_saved and self.request is None:
            # 已尝试保存但收到FAILED，灯又被撤走，无当前红灯帧可重试；明确报告保存失败。
            return TaskStep("FAILED", ZERO, "SAVE_FAILED")
        if (self._wait_pose is None
                or abs(pose.value.pan_right_deg-self._wait_pose.pan_right_deg) > self.c.gimbal_pose_tolerance_deg
                or abs(pose.value.tilt_up_deg-self._wait_pose.tilt_up_deg) > self.c.gimbal_pose_tolerance_deg):
            self._reset_absence()
            return TaskStep("RUNNING", ZERO, "VIEW_CHANGED")
        if self._red_fragment_visible():
            self._reset_absence()
            return TaskStep("RUNNING", ZERO, "RED_PARTIALLY_VISIBLE")
        if self.stop_count < self.c.stop_stable_samples:
            self._reset_absence()
            return TaskStep("RUNNING", ZERO, "STOPPING_FOR_RED")
        key = (frame.frame_id, frame.received_at)
        if self._last_clear_frame is not None:
            old_id, old_at = self._last_clear_frame
            if key == self._last_clear_frame:
                return TaskStep("RUNNING", ZERO, "WAIT_NEW_FRAME")
            if key[0] <= old_id or key[1] <= old_at:
                self._reset_absence()
                return TaskStep("RUNNING", ZERO, "STALE_INPUT")
            if key[1]-old_at > self.c.frame_max_age_s:
                self._reset_absence()
        self._last_clear_frame = key
        if self._absent_since is None:
            self._absent_since = frame.received_at
        self._absent_count += 1
        if (self._absent_count >= self.c.red_absent_stable_frames
                and frame.received_at-self._absent_since >= self.c.red_absent_min_s):
            if self.request is not None and not self.red_saved:
                return TaskStep("RUNNING", ZERO, "WAIT_SAVE")
            # 过快撤灯可能没有停车红灯图；主控明确记录red_stop_saved，不冒记绿灯得分。
            return TaskStep("SUCCEEDED", ZERO, "RED_REMOVED")
        return TaskStep("RUNNING", ZERO, "CONFIRM_RED_REMOVED")

    def tick(self, obs, ctx, dt):
        if self.bad or self.target is None:
            return TaskStep("FAILED", ZERO, "BAD_INPUT")
        if self.paused_at is not None:
            return TaskStep("RUNNING", ZERO, "PAUSED")
        if obs.now-self.started > self.c.traffic_timeout_s:
            return TaskStep("FAILED", ZERO, "TIMEOUT")
        light = next((item for item in obs.lights if item.track_id == self.target and item.round
                      and fresh(item.meta, obs.now, self.c.vision_max_age_s)), None)
        velocity = obs.telemetry.velocity
        if not fresh(velocity, obs.now, self.c.telemetry_max_age_s):
            self.stop_count = self.green_count = 0
            self._reset_absence()
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        if velocity.received_at != self.last_velocity:
            self.last_velocity = velocity.received_at
            f, r, yaw = velocity.value
            stopped = abs(f) <= self.c.stop_velocity_mps and abs(r) <= self.c.stop_velocity_mps and abs(yaw) <= self.c.stop_yaw_dps
            self.stop_count = self.stop_count+1 if stopped else 0
        if self.request is not None and not self.red_saved:
            receipt = ctx.receipts.get(self.request.request_id)
            if receipt is not None and receipt.status == "SAVED":
                self.red_saved = True
            elif receipt is not None and receipt.status == "FAILED":
                self.request = None
                if self.attempt > self.c.evidence_save_retries:
                    return TaskStep("FAILED", ZERO, "SAVE_FAILED")
            elif obs.now-self.request_at > self.c.save_timeout_s:
                # PENDING可能稍后落盘，不能以新ID重发造成重复证据。
                return TaskStep("FAILED", ZERO, "TIMEOUT")
        if self._release_mode == "red_removed":
            return self._tick_red_removed(obs, ctx)
        road_lights = {item.track_id: item for item in self.associated_road_lights(obs)}
        self._other_stop_ids.update(key for key, item in road_lights.items()
                                    if key != self.target and item.color in {"RED", "UNKNOWN"})
        if light is None:
            self.green_count = 0
            return TaskStep("RUNNING", ZERO, "TARGET_LOST")
        evidence = self._red_evidence(obs, ctx, light)
        # 【仅green旧规则】等待中出现的其他临时红灯也要记住；移出画面不等于变绿。
        # 当前本地detect返回同一新帧的全部灯，所有已见停车灯都绿后才累计稳定帧。
        if light.color == "GREEN" and any(
                key not in road_lights or road_lights[key].color != "GREEN"
                or road_lights[key].meta.frame_id != obs.frame.frame_id
                for key in self._other_stop_ids):
            self.green_count = 0
            self.last_green = meta_key(light.meta)
            return TaskStep("RUNNING", ZERO, "OTHER_STOP_LIGHT", evidence)
        key = meta_key(light.meta)
        if key != self.last_green:
            self.last_green = key
            self.green_count = self.green_count+1 if light.color == "GREEN" else 0
        if (self.red_saved and self.green_count >= self.c.green_stable_frames and
                self.stop_count >= self.c.stop_stable_samples):
            return TaskStep("SUCCEEDED", ZERO, "GREEN_CONFIRMED")
        return TaskStep("RUNNING", ZERO, "WAIT_GREEN" if self.red_saved else "STOPPING_FOR_RED", evidence)
