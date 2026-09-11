"""【组员可优化】从当前蓝线附近学习地面外观，辅助原装ToF判断左右可见走廊。

不输出距离，不代替ToF；无可靠地面参照返回None。只使用原装相机BGR图。
同色障碍、反光和相机盲区仍是颜色分割的局限，需要实车优化。
"""
from __future__ import annotations

import cv2
import numpy as np


class GroundVision:
    def __init__(self, config):
        self.c = config
        self.reset()

    def reset(self):
        self._key = None
        self._latest_id = -1
        self._latest_time = -1.0
        self._model = None
        self._model_at = 0.0
        self._mask = None

    def _inspect(self, frame):
        if frame is None:
            return False
        key = (frame.frame_id, frame.received_at)
        if key == self._key:
            return self._mask is not None
        if key[0] <= self._latest_id or not np.isfinite(key[1]) or key[1] <= self._latest_time:
            return False
        self._key = key
        self._latest_id, self._latest_time = key
        self._mask = None
        image = frame.image
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 40):
            return False
        if image.shape[1] > 480:
            image = cv2.resize(image, (480, round(image.shape[0]*480/image.shape[1])))
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        blue = np.zeros((h, w), np.uint8)
        for lower, upper in self.c.line_hsv_ranges:
            blue |= cv2.inRange(hsv, np.asarray(lower, np.uint8), np.asarray(upper, np.uint8))
        anchor = any(y+bh >= .9*h and bh >= .18*h and .008*w <= bw <= .30*w
                     for x, y, bw, bh in (cv2.boundingRect(contour) for contour in
                         cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]))
        seed = np.zeros((h, w), bool)
        seed[int(.86*h):int(.98*h), int(.10*w):int(.90*w)] = True
        seed &= (blue == 0) & (hsv[:, :, 2] >= 45)
        if np.count_nonzero(seed) < .035*h*w:
            return False
        current = np.median(lab[seed], axis=0)
        if anchor:
            model = current
        elif self._model is not None and frame.received_at-self._model_at <= self.c.obstacle_timeout_s:
            model = self._model
        else:
            return False
        delta = lab-model
        floor = (np.abs(delta[:, :, 0]) <= 30) & (np.linalg.norm(delta[:, :, 1:], axis=2) <= 15)
        if np.count_nonzero(floor & seed) < .75*np.count_nonzero(seed):
            return False
        surface = (floor | (blue != 0)).astype(np.uint8)
        surface[:int(.4*h)] = 0
        _, labels = cv2.connectedComponents(surface)
        ids = np.unique(labels[seed & floor])
        ids = ids[ids != 0]
        if not ids.size:
            return False
        self._mask = np.isin(labels, ids)
        if anchor:
            self._model, self._model_at = model.copy(), frame.received_at
        return True

    def clear(self, frame, roi):
        if not self._inspect(frame):
            return None
        h, w = self._mask.shape
        left, top, right, bottom = roi
        if not (0 <= left < right <= 1 and .4 <= top < bottom <= 1):
            return None
        mask = self._mask[int(top*h):int(bottom*h), int(left*w):int(right*w)]
        if not mask.size:
            return None
        fraction = float(mask.mean())
        if fraction >= self.c.obstacle_floor_clear_ratio:
            return True
        if fraction <= .75:
            return False
        return None
