"""v1.1 固定岔路灯身份：课前采集灯架纹理，绝不靠临时支路几何豁免红灯。

【可改】ORB/RANSAC匹配算法和严格程度；【不能改】必须使用当前原图复核，
模板特征排除发光圆面，匹配不充分返回空，不能给未知红灯贴上fixed身份。
manifest.json是列表：[{"id":"forkA-left","image":"forkA-left.png",
                         "lamp_bbox":[120,70,160,110]}]。
图像须含足够独特的固定灯架/背景纹理；纯红绿圆形模板无效。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

from contracts import BBox


def _iou(a, b):
    width = max(0.0, min(a.x2, b.x2)-max(a.x1, b.x1))
    height = max(0.0, min(a.y2, b.y2)-max(a.y1, b.y1))
    intersection = width*height
    return intersection / max(1.0, a.width*a.height+b.width*b.height-intersection)


class FixedLightRegistry:
    def __init__(self, directory):
        self._templates = []
        self._orb = cv2.ORB_create(nfeatures=1800, edgeThreshold=12, fastThreshold=12)
        if not directory:
            return
        root = Path(directory).resolve()
        manifest_path = root / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ValueError("固定灯模板manifest无法读取: %s" % manifest_path) from exc
        if not isinstance(manifest, list) or not manifest:
            raise ValueError("固定灯manifest必须是非空列表")
        seen = set()
        for item in manifest:
            if not isinstance(item, dict) or set(item) != {"id", "image", "lamp_bbox"}:
                raise ValueError("固定灯条目仅允许id/image/lamp_bbox")
            template_id = item["id"]
            if not isinstance(template_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", template_id):
                raise ValueError("固定灯id只允许字母数字、下划线、点和连字符")
            if template_id in seen:
                raise ValueError("重复固定灯id: " + template_id)
            seen.add(template_id)
            path = (root / item["image"]).resolve()
            try:
                path.relative_to(root)
            except ValueError:
                raise ValueError("固定灯图像必须位于模板目录内")
            try:
                image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            except OSError as exc:
                raise ValueError("固定灯模板图像无法读取: %s" % path) from exc
            if image is None:
                raise ValueError("固定灯模板不是可读取图像: %s" % path)
            h, w = image.shape[:2]
            values = item["lamp_bbox"]
            if not isinstance(values, list) or len(values) != 4 or not np.isfinite(values).all():
                raise ValueError("lamp_bbox必须为四个有限像素坐标")
            x1, y1, x2, y2 = map(float, values)
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError("lamp_bbox超出固定灯模板图像")
            mask = np.full((h, w), 255, np.uint8)
            # 排除光圈外扩后的区域；灯变色不能改变它的固定身份特征。
            margin = max(32, int(max(x2-x1, y2-y1)*.15)+3)
            mask[max(0, int(y1)-margin):min(h, int(y2)+margin),
                 max(0, int(x1)-margin):min(w, int(x2)+margin)] = 0
            keypoints, descriptors = self._orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
            if descriptors is None or len(keypoints) < 30:
                raise ValueError("固定灯%s周边独特纹理不足；不能使用纯圆灯模板" % template_id)
            self._templates.append(("fixed:"+template_id, (w, h), BBox(x1, y1, x2, y2), keypoints, descriptors))

    @property
    def ids(self):
        return frozenset(item[0] for item in self._templates)

    def identify(self, frame, boxes):
        """返回候选序号->预登记身份；匹配竞争或不充分时不豁免该候选。"""
        if not self._templates or frame is None or not boxes:
            return {}
        h, w = frame.image.shape[:2]
        points, descriptors = self._orb.detectAndCompute(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY), None)
        if descriptors is None or len(points) < 12:
            return {}
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        proposals = {}
        for template_id, (tw, th), lamp_box, reference_points, reference_descriptors in self._templates:
            nearest = matcher.knnMatch(reference_descriptors, descriptors, k=2)
            good = [pair[0] for pair in nearest if len(pair) == 2 and pair[0].distance < .70*pair[1].distance]
            if len(good) < 12:
                continue
            source = np.float32([reference_points[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            target = np.float32([points[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
            if matrix is None or inliers is None or not np.isfinite(matrix).all():
                continue
            if int(inliers.sum()) < 10 or float(inliers.mean()) < .65:
                continue
            support = source.reshape(-1, 2)[inliers.ravel().astype(bool)]
            support_min, support_max = support.min(axis=0), support.max(axis=0)
            if not (support_min[0] < lamp_box.cx < support_max[0] and
                    support_min[1] < lamp_box.cy < support_max[1] and
                    support_max[0]-support_min[0] > tw*.35 and
                    support_max[1]-support_min[1] > th*.35):
                continue
            corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
            projected = cv2.perspectiveTransform(corners, matrix).reshape(4, 2)
            if not np.isfinite(projected).all() or not cv2.isContourConvex(projected.reshape(-1, 1, 2)):
                continue
            area = abs(cv2.contourArea(projected))
            if area < 400 or area > w*h*1.2:
                continue
            source_lamp = np.float32([[lamp_box.x1, lamp_box.y1], [lamp_box.x2, lamp_box.y1],
                                      [lamp_box.x2, lamp_box.y2], [lamp_box.x1, lamp_box.y2]]).reshape(-1, 1, 2)
            transformed = cv2.perspectiveTransform(source_lamp, matrix).reshape(4, 2)
            if not np.isfinite(transformed).all():
                continue
            x1, y1 = transformed.min(axis=0)
            x2, y2 = transformed.max(axis=0)
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                continue
            expected = BBox(float(x1), float(y1), float(x2), float(y2))
            candidates = [index for index, box in enumerate(boxes)
                          if _iou(box, expected) >= .45 and
                          np.hypot(box.cx-expected.cx, box.cy-expected.cy) <= .3*min(expected.width, expected.height)]
            if len(candidates) == 1:
                proposals.setdefault(candidates[0], []).append(template_id)
        # 一个灯同时像两张不同固定模板就不能可靠定身份。
        return {index: ids[0] for index, ids in proposals.items() if len(ids) == 1}
