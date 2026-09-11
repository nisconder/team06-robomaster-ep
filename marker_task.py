"""成员4：标记识别、停车、云台瞄准、原图复核及保存回执。

【可修改】FrameMarkerVerifier 的本地算法、瞄准增益及重找策略。
【不可修改】goal/API、1..5去重/严格宽度门槛、停车次序、原图ID复核、回执语义。
组员可替换验证器的 detect(frame)，但必须真实读取该原图辨认 ID；
禁止把异步SDK框/时间接近当成同帧证据；禁止自行写文件、操纵硬件或改ctx。
"""
from __future__ import annotations

import math
from pathlib import Path
import uuid

import cv2
import numpy as np

from contracts import (BBox, EvidenceRequest, Frame, GimbalPose, MarkerObs,
                       MarkerProof, Motion, TaskStep, ZERO)
from gimbal_control import GimbalController
from vision_utils import (SDKSequence, bbox_center_size, clip, frame_meta, fresh,
                          normalized_sdk_bbox, observation_key, sample_fresh,
                          valid_bbox)


class FrameMarkerVerifier:
    """S1 网格/真实图片模板/明确选择的 ArUco；独立于异步 SDK 结果。

    s1_grid 使用组员提供的 7x7 文本模板，直接分析媒体层给出的同一张原图。
    【可优化】识别算法和阈值；【不可修改】原图只读、同帧元数据和歧义拒绝。
    template目录放实际标记的正视紧裁图，文件名为真实整数ID，如1.png。
    必须拍摄/取得实际课程标记；目录为空/模板无足够纹理时不可支持该目标。
    ArUco仅用于现场确认就是该字典的标记，不能假设DJI标记就是ArUco。
    """
    def __init__(self, config):
        self.config = config
        self.templates = {}
        self.dictionary = None
        self.grid_core = None
        self.grid_templates = {}
        self.error = None
        self._cache_key = None
        self._cache = ()
        self.orb = cv2.ORB_create(nfeatures=1800, edgeThreshold=10, fastThreshold=7)
        if config.marker_verifier == "aruco":
            aruco = getattr(cv2, "aruco", None)
            dictionary_id = getattr(aruco, config.marker_aruco_dictionary, None)
            if aruco is None or dictionary_id is None:
                self.error = "UNSUPPORTED_ARUCO_DICTIONARY"
            else:
                self.dictionary = aruco.getPredefinedDictionary(dictionary_id)
        elif config.marker_verifier == "template":
            self._load_templates()
        elif config.marker_verifier == "s1_grid":
            self._load_grid_templates()
        else:
            self.error = "UNSUPPORTED_VERIFIER"

    @property
    def available(self):
        return (self.dictionary is not None or bool(self.templates)
                or any(str(i) in self.grid_templates for i in range(1, 6)))

    def available_for(self, marker_id):
        return (self.dictionary is not None or marker_id in self.templates
                or (type(marker_id) is int and marker_id in {1, 2, 3, 4, 5}
                    and str(marker_id) in self.grid_templates))

    def _load_grid_templates(self):
        # 仅导入纯图像核心。vision_final 的连接、读相机、运动逻辑不得接入总控。
        try:
            from team_vision import vision_core
            self.grid_core = vision_core
            directory = (getattr(self.config, "marker_grid_template_dir", "")
                         or vision_core.TEMPLATE_DIR)
            self.grid_templates = vision_core.load_templates(directory)
        except (ImportError, OSError, ValueError):
            self.error = "INVALID_S1_GRID_TEMPLATES"
            return
        if not any(str(i) in self.grid_templates for i in range(1, 6)):
            self.error = "MISSING_S1_GRID_TEMPLATES"

    def _load_templates(self):
        if not self.config.marker_template_dir:
            self.error = "MISSING_REAL_MARKER_TEMPLATES"
            return
        directory = Path(self.config.marker_template_dir)
        if not directory.is_dir():
            self.error = "MISSING_REAL_MARKER_TEMPLATES"
            return
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            try:
                marker_id = int(path.stem)
                image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            except (ValueError, OSError, cv2.error):
                continue
            if image is None or min(image.shape[:2]) < 20:
                continue
            keypoints, descriptors = self.orb.detectAndCompute(image, None)
            if descriptors is not None and len(keypoints) >= self.config.marker_template_min_matches:
                self.templates[marker_id] = (image.shape[:2], keypoints, descriptors)
        if not self.templates:
            self.error = "TEMPLATES_HAVE_INSUFFICIENT_FEATURES"

    def detect(self, frame):
        if frame is None or not self.available:
            return ()
        key = (frame.frame_id, frame.received_at)
        if key == self._cache_key:
            return self._cache
        if self.grid_core is not None:
            try:
                detected = self._s1_grid(frame)
                if self.error == "S1_GRID_DETECTION_FAILED":
                    self.error = None
            except (cv2.error, TypeError, ValueError, IndexError, KeyError,
                    ArithmeticError, RuntimeError):
                # 本帧出错只产生空结果，不能沿用上一帧的成功识别作为截图证据。
                detected = ()
                self.error = "S1_GRID_DETECTION_FAILED"
        else:
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            detected = self._aruco(frame, gray) if self.dictionary is not None else self._template(frame, gray)
        # 同一图形被两个ID模板同时解释时宁可未知；不能只挑一个高分就伪称已验证。
        ambiguous = set()
        for index, first in enumerate(detected):
            for other_index, second in enumerate(detected[index+1:], index+1):
                if first.marker_id == second.marker_id:
                    continue
                a, b = first.bbox, second.bbox
                intersection = max(0, min(a.x2, b.x2)-max(a.x1, b.x1)) * max(0, min(a.y2, b.y2)-max(a.y1, b.y1))
                union = a.width*a.height + b.width*b.height - intersection
                if union > 0 and intersection/union > .6:
                    ambiguous.update((index, other_index))
        self._cache = tuple(marker for i, marker in enumerate(detected) if i not in ambiguous)
        self._cache_key = key
        return self._cache

    def _s1_grid(self, frame):
        threshold = max(float(getattr(self.config, "marker_grid_min_score", .85)),
                        self.grid_core.MATCH_THRESHOLD)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            return ()
        result = []
        # 不读取相机、不改图、不缩放全帧；只将组员字典转成公共 MarkerObs。
        # 保留完整模板库参与匹配，避免把 0/6..9/字母强行解释为 1..5。
        for item in self.grid_core.recognize_all(frame.image, self.grid_templates):
            marker_id = item.get("id")
            label = item.get("label")
            if (type(marker_id) is not int or marker_id not in {1, 2, 3, 4, 5}
                    or label != str(marker_id)):
                continue
            score = float(item["score"])
            points = np.asarray(item["corners"], dtype=np.float32)
            if (not math.isfinite(score) or not threshold <= score <= 1
                    or not self.grid_core.valid_tag_quad(points, frame.image.shape)):
                continue
            box = BBox(float(points[:, 0].min()), float(points[:, 1].min()),
                       float(points[:, 0].max()), float(points[:, 1].max()))
            result.append(MarkerObs(frame_meta(frame, score), marker_id, box))
        return tuple(result)

    def _aruco(self, frame, gray):
        aruco = cv2.aruco
        if hasattr(aruco, "ArucoDetector"):
            corners, ids, _ = aruco.ArucoDetector(self.dictionary).detectMarkers(gray)
        else:
            corners, ids, _ = aruco.detectMarkers(gray, self.dictionary)
        result = []
        if ids is None:
            return ()
        height, width = gray.shape
        for polygon, marker_id in zip(corners, ids.reshape(-1)):
            points = polygon.reshape(-1, 2)
            box = BBox(float(points[:, 0].min()), float(points[:, 1].min()),
                       float(points[:, 0].max()), float(points[:, 1].max()))
            if valid_bbox(box, width, height):
                result.append(MarkerObs(frame_meta(frame), int(marker_id), box))
        return tuple(result)

    def _template(self, frame, gray):
        # ===== 成员4可优化区：ORB特征 + RANSAC单应矩阵 + 几何/覆盖面积校验 =====
        kp_frame, desc_frame = self.orb.detectAndCompute(gray, None)
        if desc_frame is None or len(kp_frame) < 4:
            return ()
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        height, width = gray.shape
        result = []
        for marker_id, (shape, keypoints, descriptors) in self.templates.items():
            raw_matches = matcher.knnMatch(descriptors, desc_frame, k=2)
            good = [pair[0] for pair in raw_matches if len(pair) == 2 and pair[0].distance < .7*pair[1].distance]
            # 同一帧特征只能使用一次，避免重复纹理伪造足量对应点。
            used = set()
            unique = []
            for match in sorted(good, key=lambda m: m.distance):
                if match.trainIdx not in used:
                    used.add(match.trainIdx)
                    unique.append(match)
            if len(unique) < self.config.marker_template_min_matches:
                continue
            src = np.float32([keypoints[m.queryIdx].pt for m in unique]).reshape(-1, 1, 2)
            dst = np.float32([kp_frame[m.trainIdx].pt for m in unique]).reshape(-1, 1, 2)
            homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC,
                                                        self.config.marker_template_reprojection_px)
            if homography is None or inlier_mask is None:
                continue
            inliers = inlier_mask.reshape(-1).astype(bool)
            ratio = float(inliers.mean())
            if (int(inliers.sum()) < self.config.marker_template_min_inliers
                    or ratio < self.config.marker_template_min_inlier_ratio):
                continue
            th, tw = shape
            hull = cv2.convexHull(src[inliers].reshape(-1, 2))
            if cv2.contourArea(hull) < .15 * th * tw:
                continue
            original = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
            polygon = cv2.perspectiveTransform(original, homography).reshape(-1, 2)
            if not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon.reshape(-1, 1, 2)):
                continue
            signed_area = cv2.contourArea(polygon.reshape(-1, 1, 2), oriented=True)
            if not .001*height*width < signed_area < .95*height*width:
                continue
            edges = np.linalg.norm(polygon-np.roll(polygon, 1, axis=0), axis=1)
            if edges.min() < 8 or edges.max()/edges.min() > 6:
                continue
            box = BBox(float(polygon[:, 0].min()), float(polygon[:, 1].min()),
                       float(polygon[:, 0].max()), float(polygon[:, 1].max()))
            if valid_bbox(box, width, height):
                result.append(MarkerObs(frame_meta(frame, ratio), marker_id, box))
        return tuple(result)
        # ===== 成员4可优化区结束 =====


class MarkerTask:
    def __init__(self, config, gimbal_controller=None):
        self.config = config
        self.gimbal_controller = gimbal_controller or GimbalController(config)
        self.verifier = FrameMarkerVerifier(config)
        self._sdk_sequence = SDKSequence()
        self.reset()

    def detect(self, frame, sdk_markers):
        if self.config.marker_source == "local":
            return self.verifier.detect(frame)
        if self.config.marker_source != "sdk":
            raise ValueError("UNSUPPORTED marker_source")
        if frame is None or not sdk_markers.valid or sdk_markers.value is None:
            return ()
        meta = self._sdk_sequence.meta(sdk_markers)
        height, width = frame.image.shape[:2]
        result = []
        payload = sdk_markers.value.get("data", ()) if isinstance(sdk_markers.value, dict) else sdk_markers.value
        if not isinstance(payload, (tuple, list)):
            return ()
        for item in payload:
            try:
                if len(item) != 5:
                    continue
                # int('1.2')不应被截断为1；原始数字1.2也不进入列表。
                marker_id = int(str(item[4]).strip())
                box = normalized_sdk_bbox(item[:4], width, height)
            except (ValueError, TypeError, IndexError):
                continue
            if box is not None:
                result.append(MarkerObs(meta, marker_id, box))
        return tuple(result)

    def select(self, obs, ctx):
        if obs.frame is None or not fresh(obs.frame, obs.now, self.config.frame_max_age_s):
            return None
        height, width = obs.frame.image.shape[:2]
        candidates = [m for m in obs.markers if m.marker_id in {1, 2, 3, 4, 5}
                      and m.marker_id not in ctx.completed_marker_ids
                      and fresh(m.meta, obs.now, self.config.vision_max_age_s)
                      and valid_bbox(m.bbox, width, height)
                      and m.bbox.width > width*self.config.marker_min_width_ratio]
        return min(candidates, key=lambda m: (-m.bbox.width, m.marker_id)).marker_id if candidates else None

    def reset(self):
        self.active = False
        self._invalid = False
        self._paused = False
        self._skip_dt = False
        self._phase = "STOP"
        self.marker_id = None
        self._elapsed = self._lost_s = self._save_s = 0.0
        self._stop_count = self._align_count = self._proof_count = 0
        self._stop_key = self._align_key = self._proof_key = None
        self._request = None
        self._saved = False
        self._save_retries = 0
        self._terminal = None
        self._cancelled = False
        self.gimbal_controller.reset()

    def start(self, obs, ctx, goal):
        self.reset()
        self.active = True
        if (not isinstance(goal, dict) or set(goal) != {"marker_id"}
                or isinstance(goal["marker_id"], bool) or not isinstance(goal["marker_id"], int)
                or goal["marker_id"] not in {1, 2, 3, 4, 5}
                or goal["marker_id"] in ctx.completed_marker_ids):
            self._invalid = True
            return
        self.marker_id = goal["marker_id"]

    def pause(self, now):
        self._paused = True

    def resume(self, obs, now):
        self._paused = False
        self._skip_dt = True
        self._stop_count = self._align_count = self._proof_count = 0
        self._stop_key = self._align_key = self._proof_key = None
        self.gimbal_controller.reset()
        # 已提交保存请求不能丢失，否则可能重复保存；已成功则只恢复视角。
        if self._saved:
            self._phase = "RESTORE"
        elif self._request is not None:
            self._phase = "WAIT_SAVE"
        else:
            self._phase = "STOP"

    def cancel(self, reason):
        self.active = False
        self._cancelled = True
        self._phase = "CANCELLED"
        self._terminal = None

    def _finish(self, status, reason):
        self._terminal = TaskStep(status, ZERO, reason)
        return self._terminal

    def _stopped(self, obs):
        sample = obs.telemetry.velocity
        if not sample_fresh(sample, obs.now, self.config.telemetry_max_age_s):
            return None
        forward, right, yaw = sample.value
        return (all(math.isfinite(x) for x in (forward, right, yaw))
                and math.hypot(forward, right) <= self.config.marker_stop_speed_mps
                and abs(yaw) <= self.config.marker_stop_yaw_dps)

    def _aligned(self, marker, frame):
        height, width = frame.image.shape[:2]
        cx, cy, bw, bh = bbox_center_size(marker.bbox)
        ratio = self.config.marker_center_half_ratio
        return (valid_bbox(marker.bbox, width, height)
                and bw > width*self.config.marker_min_width_ratio
                and abs(cx-width/2) <= ratio*bw and abs(cy-height/2) <= ratio*bh)

    def _aim_motion(self, marker, obs):
        height, width = obs.frame.image.shape[:2]
        cx, cy, _, _ = bbox_center_size(marker.bbox)
        pan = clip(self.config.marker_kp_pan*(cx-width/2)/(width/2),
                   -self.config.max_gimbal_dps, self.config.max_gimbal_dps)
        tilt = clip(self.config.marker_kp_tilt*(height/2-cy)/(height/2),
                    -self.config.max_gimbal_dps, self.config.max_gimbal_dps)
        pose = obs.telemetry.gimbal.value
        if ((pose.pan_right_deg >= self.config.gimbal_pan_max_deg and pan > 0)
                or (pose.pan_right_deg <= self.config.gimbal_pan_min_deg and pan < 0)
                or (pose.tilt_up_deg >= self.config.gimbal_tilt_max_deg and tilt > 0)
                or (pose.tilt_up_deg <= self.config.gimbal_tilt_min_deg and tilt < 0)):
            return None
        return Motion(0.0, 0.0, 0.0, pan, tilt)

    def tick(self, obs, ctx, dt):
        if self._terminal is not None:
            return self._terminal
        if self._invalid:
            return self._finish("FAILED", "BAD_INPUT")
        if not self.active:
            return self._finish("FAILED", "CANCELLED" if self._cancelled else "BAD_INPUT")
        if self._paused:
            return TaskStep("RUNNING", ZERO, "PAUSED", gimbal_owner="TASK")
        if not self.verifier.available_for(self.marker_id):
            return self._finish("FAILED", "UNSUPPORTED")
        dt = 0.0 if self._skip_dt else max(0.0, dt)
        self._skip_dt = False
        self._elapsed += dt
        if self._elapsed > self.config.marker_timeout_s:
            return self._finish("FAILED", "TIMEOUT")
        if self._phase == "WAIT_SAVE":
            return self._wait_save(obs, ctx, dt)
        stopped = self._stopped(obs)
        if stopped is None:
            self._stop_count = self._align_count = self._proof_count = 0
            return TaskStep("RUNNING", ZERO, "STALE_INPUT", gimbal_owner="TASK")
        if not stopped:
            self._phase = "STOP"
            self._stop_count = self._align_count = self._proof_count = 0
            return TaskStep("RUNNING", ZERO, "STOPPING", gimbal_owner="TASK")
        if self._phase == "STOP":
            stamp = obs.telemetry.velocity.received_at
            if stamp != self._stop_key:
                self._stop_key = stamp
                self._stop_count += 1
            if self._stop_count >= self.config.marker_stop_stable_frames:
                self._phase = "RESTORE" if self._saved else "AIM"
            return TaskStep("RUNNING", ZERO, "STOP_STABILIZING", gimbal_owner="TASK")
        if not sample_fresh(obs.telemetry.gimbal, obs.now, self.config.telemetry_max_age_s):
            self._align_count = self._proof_count = 0
            return TaskStep("RUNNING", ZERO, "STALE_INPUT", gimbal_owner="TASK")
        if self._phase == "RESTORE":
            target = GimbalPose(self.config.drive_pan_right_deg, self.config.drive_tilt_up_deg)
            pan, tilt = self.gimbal_controller.hold(obs.telemetry, target, dt)
            if self.gimbal_controller.ready(obs.telemetry, target):
                return self._finish("SUCCEEDED", "MARKER_SAVED_AND_RESTORED")
            return TaskStep("RUNNING", Motion(0.0, 0.0, 0.0, pan, tilt),
                            "RESTORING_VIEW", gimbal_owner="TASK")
        frame = obs.frame
        if frame is None or not fresh(frame, obs.now, self.config.frame_max_age_s):
            self._align_count = self._proof_count = 0
            return TaskStep("RUNNING", ZERO, "STALE_INPUT", gimbal_owner="TASK")
        height, width = frame.image.shape[:2]
        markers = self.verifier.detect(frame) if self._phase == "VERIFY" else obs.markers
        candidates = [m for m in markers if m.marker_id == self.marker_id
                      and fresh(m.meta, obs.now, self.config.vision_max_age_s)
                      and valid_bbox(m.bbox, width, height)
                      and m.bbox.width > width*self.config.marker_min_width_ratio]
        if not candidates:
            self._lost_s += dt
            self._align_count = self._proof_count = 0
            if self._lost_s > self.config.marker_target_lost_s:
                return self._finish("FAILED", "TARGET_LOST")
            return TaskStep("RUNNING", ZERO, "TARGET_LOST", gimbal_owner="TASK")
        self._lost_s = 0.0
        marker = max(candidates, key=lambda m: m.bbox.width)
        aligned = self._aligned(marker, frame)
        key = observation_key(marker.meta)
        if self._phase == "AIM":
            if key != self._align_key:
                self._align_key = key
                self._align_count = self._align_count+1 if aligned else 0
            if self._align_count >= self.config.marker_stable_frames:
                self._phase = "VERIFY"
                self._proof_key = frame.frame_id
                self._proof_count = 0
                return TaskStep("RUNNING", ZERO, "VERIFYING_FRAME", gimbal_owner="TASK")
        else:
            # 【不可修改】VERIFY只累计当前原图ID检测；保存帧必须再满足宽度和居中。
            if marker.meta.frame_id != frame.frame_id or marker.meta.source != "local":
                return self._finish("FAILED", "UNSUPPORTED")
            if frame.frame_id != self._proof_key:
                self._proof_key = frame.frame_id
                self._proof_count = self._proof_count+1 if aligned else 0
            if self._proof_count >= self.config.marker_stable_frames:
                copied = frame.image.copy()
                copied.setflags(write=False)
                proof = MarkerProof(self.marker_id, marker.bbox, frame.frame_id, True)
                self._request = EvidenceRequest(str(uuid.uuid4()), ctx.run_id, "marker",
                    Frame(frame.frame_id, frame.received_at, copied), proof,
                    f"Team {ctx.team_id} detects a marker with ID of {self.marker_id}",
                    {"marker_id": self.marker_id, "team_id": ctx.team_id,
                     "verifier": self.config.marker_verifier})
                self._phase, self._save_s = "WAIT_SAVE", 0.0
                return TaskStep("RUNNING", ZERO, "SAVE_REQUESTED", self._request, "TASK")
        if aligned:
            return TaskStep("RUNNING", ZERO, "MARKER_STABILIZING", gimbal_owner="TASK")
        motion = self._aim_motion(marker, obs)
        if motion is None:
            return self._finish("FAILED", "ALIGN_UNREACHABLE")
        return TaskStep("RUNNING", motion, "AIMING", gimbal_owner="TASK")

    def _wait_save(self, obs, ctx, dt):
        receipt = ctx.receipts.get(self._request.request_id)
        if receipt is not None and receipt.status == "SAVED":
            self._saved = True
            self._phase = "RESTORE"
            self.gimbal_controller.reset()
            return TaskStep("RUNNING", ZERO, "SAVE_CONFIRMED", gimbal_owner="TASK")
        self._save_s += dt
        failed = receipt is not None and receipt.status == "FAILED"
        if failed:
            if self._save_retries < self.config.marker_save_retries:
                self._save_retries += 1
                self._request = None
                self._phase = "STOP"
                self._stop_count = self._align_count = self._proof_count = 0
                self._stop_key = self._align_key = self._proof_key = None
                return TaskStep("RUNNING", ZERO, "SAVE_RETRY", gimbal_owner="TASK")
            return self._finish("FAILED", "SAVE_FAILED")
        # 未知/PENDING超时不能新发请求：原请求仍可能成功，避免重复计分截图。
        if self._save_s > self.config.marker_save_timeout_s:
            return self._finish("FAILED", "TIMEOUT")
        return TaskStep("RUNNING", ZERO, "WAITING_SAVE", gimbal_owner="TASK")
