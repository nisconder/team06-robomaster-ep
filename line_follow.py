"""成员2：基础循线。

【可修改】detect 的本地分割/前瞻算法、tick 内 P/PD 控制；参数放 config.py。
【不可修改】公开签名、LineObs 坐标/Meta 语义、唯一来源、完整动作与失线停车。
禁止调用 SDK/摄像头/写文件；路线不可见时 error_x 必须为 None。
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from contracts import LineObs, Meta, Motion, TaskStep, ZERO
from vision_utils import (SDKSequence, clip, frame_meta, fresh, hsv_mask,
                          observation_key)


class LineFollower:
    def __init__(self, config):
        self.config = config
        self._sdk_sequence = SDKSequence()
        self.reset()

    def reset(self):
        self._last_error = None
        self._last_key = None
        self._last_observed_at = None
        self._lost_s = 0.0
        self._near_x_ratio = 0.5

    def detect(self, frame, sdk_line):
        # 【不可修改】配置固定识别来源；SDK无数据时不能偷偷改用另一来源。
        if self.config.line_source == "sdk":
            meta = self._sdk_sequence.meta(sdk_line)
            if not sdk_line.valid or sdk_line.value is None:
                return LineObs(Meta("sdk", 0.0, None, meta.seq, None), False, None, None)
            payload = sdk_line.value.get("data") if isinstance(sdk_line.value, dict) else sdk_line.value
            return self._detect_sdk(meta, payload)
        if self.config.line_source != "local":
            raise ValueError("UNSUPPORTED line_source")
        if frame is None:
            return LineObs(Meta("local", 0.0, None, 0, None), False, None, None)
        return self._detect_local(frame)

    def _detect_sdk(self, meta, payload):
        # 官方 SDK line 消息首项为路线类型，后续点为(x,y,theta,c)。
        # 不直接使用theta/c：用已知的归一化点几何计算原接口的航向语义。
        points = []
        try:
            for item in payload[1:]:
                x, y = float(item[0]), float(item[1])
                if math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1:
                    points.append((x, y))
        except (TypeError, ValueError, IndexError):
            return LineObs(meta, False, None, None)
        if not points:
            return LineObs(meta, False, None, None)
        near = min(points, key=lambda p: abs(p[1] - self.config.line_near_row_ratio))
        far = min(points, key=lambda p: abs(p[1] - self.config.line_far_row_ratio))
        # SDK点只给归一化值，未知相机宽高时不伪造以像素度量的航向角。
        heading = None
        return LineObs(meta, True, clip((near[0] - 0.5) * 2, -1, 1), heading)

    def _detect_local(self, frame):
        # ===== 成员2可优化区：色彩分割、连通域、近远扫描线 =====
        image = frame.image
        height, width = image.shape[:2]
        mask = hsv_mask(image, self.config.line_hsv_ranges)
        roi_top = int(height * self.config.line_roi_top_ratio)
        mask[:roi_top] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        near_y = min(height - 1, int(height * self.config.line_near_row_ratio))
        far_y = max(roi_top, int(height * self.config.line_far_row_ratio))
        half = max(1, int(height * self.config.line_scan_half_height_ratio))
        candidates = []
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < height * width * self.config.line_min_area_ratio:
                continue
            band = labels[max(roi_top, near_y-half):min(height, near_y+half+1)]
            xs = np.where(band == label)[1]
            if xs.size:
                x = float(np.median(xs))
                # 临近上次跟踪位置优先，降低路边同色杂物干扰。
                score = abs(x / width - self._near_x_ratio)
                candidates.append((score, -int(stats[label, cv2.CC_STAT_AREA]), label, x))
        if not candidates:
            return LineObs(frame_meta(frame), False, None, None)
        _, _, label, near_x = min(candidates)
        self._near_x_ratio = near_x / width
        far_band = labels[max(roi_top, far_y-half):min(height, far_y+half+1)]
        far_xs = np.where(far_band == label)[1]
        heading = None
        if far_xs.size and near_y > far_y:
            heading = math.degrees(math.atan2(float(np.median(far_xs))-near_x, near_y-far_y))
        return LineObs(frame_meta(frame), True,
                       clip((near_x-width/2)/(width/2), -1, 1), heading)
        # ===== 成员2可优化区结束 =====

    def tick(self, obs, ctx, dt):
        # 【不可修改】失效输入必须零速度，不能用旧居中值继续前进。
        line = obs.line
        if not fresh(line.meta, obs.now, self.config.vision_max_age_s):
            self._lost_s += max(0.0, dt)
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        if not line.visible or line.error_x is None:
            self._lost_s += max(0.0, dt)
            self._last_error = None
            code = "LINE_LOST" if self._lost_s >= self.config.line_lost_confirm_s else "LINE_UNCERTAIN"
            return TaskStep("RUNNING", ZERO, code)
        if not math.isfinite(line.error_x):
            return TaskStep("FAILED", ZERO, "BAD_INPUT")
        self._lost_s = 0.0
        error = clip(line.error_x, -1, 1)
        derivative = 0.0
        key = observation_key(line.meta)
        if key != self._last_key:
            if self._last_error is not None and self._last_observed_at is not None:
                elapsed = line.meta.received_at - self._last_observed_at
                if elapsed > 1e-4:
                    derivative = (error-self._last_error) / elapsed
            self._last_key = key
            self._last_error = error
            self._last_observed_at = line.meta.received_at
        heading = line.heading_deg if line.heading_deg is not None and math.isfinite(line.heading_deg) else 0.0
        yaw = clip(self.config.line_kp*error + self.config.line_kd*derivative
                   + self.config.line_heading_gain*heading,
                   -self.config.max_yaw_right_dps, self.config.max_yaw_right_dps)
        forward = min(self.config.line_base_speed_mps, self.config.max_forward_mps)
        forward *= max(0.25, 1.0-abs(error)*0.75)
        return TaskStep("RUNNING", Motion(forward, 0.0, yaw), "FOLLOWING")
