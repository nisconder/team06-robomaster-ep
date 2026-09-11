"""共享的本地图像小工具。

【不可修改】BGR 输入、原图坐标、只读原图、Meta 时间/序号语义。
【可修改】增加纯图像算法；更改公开函数签名前通知所有调用者。
业务算法不能在这里访问机器人、摄像头或写截图。
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from contracts import BBox, Meta


def clip(value, lower, upper):
    return min(upper, max(lower, value))


def fresh(meta, now, max_age):
    """将未来时间、非有限时间及超龄观测都视作未知。"""
    return (meta is not None and math.isfinite(meta.received_at)
            and 0.0 <= now - meta.received_at <= max_age)


def sample_fresh(sample, now, max_age):
    return (sample is not None and sample.valid and sample.value is not None
            and math.isfinite(sample.received_at)
            and 0.0 <= now - sample.received_at <= max_age)


def frame_meta(frame, confidence=None):
    # 【不可修改】本地图像算法才可以携带确切 frame_id。
    return Meta(source="local", received_at=frame.received_at,
                frame_id=frame.frame_id, seq=frame.frame_id,
                confidence=confidence)


def hsv_mask(image, ranges):
    """ranges=((HSV下界, HSV上界), ...)，支持跨0的红色双区间。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, np.asarray(low, np.uint8), np.asarray(high, np.uint8))
    return mask


def contours(mask):
    result = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(result[-2])


def bbox_from_contour(contour):
    x, y, w, h = cv2.boundingRect(contour)
    return BBox(float(x), float(y), float(x + w), float(y + h))


def valid_bbox(bbox, width, height):
    values = (bbox.x1, bbox.y1, bbox.x2, bbox.y2)
    return (all(math.isfinite(v) for v in values)
            and 0 <= bbox.x1 < bbox.x2 <= width
            and 0 <= bbox.y1 < bbox.y2 <= height)


def bbox_center_size(bbox):
    return ((bbox.x1 + bbox.x2) / 2, (bbox.y1 + bbox.y2) / 2,
            bbox.x2 - bbox.x1, bbox.y2 - bbox.y1)


def observation_key(meta):
    """【不可修改】重复读取同一来源同一序号不得累计稳定次数。"""
    return (meta.source, meta.seq, meta.frame_id)


def normalized_sdk_bbox(values, width, height):
    """SDK已验证的(cx,cy,w,h)归一化框转原图；畸形值直接拒绝。"""
    try:
        cx, cy, bw, bh = (float(v) for v in values)
    except (ValueError, TypeError):
        return None
    if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
        return None
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
        return None
    bbox = BBox(clip((cx-bw/2)*width, 0, width), clip((cy-bh/2)*height, 0, height),
                clip((cx+bw/2)*width, 0, width), clip((cy+bh/2)*height, 0, height))
    return bbox if valid_bbox(bbox, width, height) else None


class SDKSequence:
    """同一缓存时间戳重复读取仍保留同一seq；回调只复制，解析在主线程。"""
    def __init__(self):
        self.last_received_at = None
        self.seq = 0

    def meta(self, sample):
        # RobotIO回调序号优先：时间戳相同的两个回调也不混为一次。
        if isinstance(sample.value, dict) and "seq" in sample.value:
            return Meta(source="sdk", received_at=sample.received_at,
                        frame_id=None, seq=int(sample.value["seq"]), confidence=None)
        if sample.received_at != self.last_received_at:
            self.last_received_at = sample.received_at
            self.seq += 1
        return Meta(source="sdk", received_at=sample.received_at,
                    frame_id=None, seq=self.seq, confidence=None)
