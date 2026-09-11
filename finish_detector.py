"""【可改：成员1与老师确认后】终点检测；【不可改】未确认不能结束比赛。"""
from contracts import fresh, meta_key
from vision_utils import hsv_mask


class FinishDetector:
    def __init__(self, config):
        self.c = config
        self.count = 0
        self.last = None

    def reached(self, obs, elapsed_s):
        c = self.c
        if not c.finish_rule_confirmed or elapsed_s < c.finish_min_run_s:
            return False
        if obs.frame is None or not fresh(obs.frame, obs.now, c.frame_max_age_s):
            self.count = 0
            return False
        key = obs.frame.frame_id
        present = False
        if c.finish_mode == "marker":
            candidates = [m for m in obs.markers if m.marker_id == c.finish_marker_id
                          and fresh(m.meta, obs.now, c.vision_max_age_s)
                          and m.bbox.width > obs.frame.image.shape[1]*c.finish_min_width_ratio]
            present = bool(candidates)
            if present:
                key = meta_key(candidates[0].meta)
        else:
            # 横向黄色终点线基线：大跨度且矩形带内有足够黄像素，不是任意黄色点。
            import cv2
            h, w = obs.frame.image.shape[:2]
            x1, y1, x2, y2 = c.finish_roi
            roi = hsv_mask(obs.frame.image, c.finish_yellow_hsv)[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]
            for contour in cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
                x, y, bw, bh = cv2.boundingRect(contour)
                if (bw >= w*c.finish_yellow_min_span_ratio and bw >= 3*bh
                        and cv2.countNonZero(roi[y:y+bh, x:x+bw])/(bw*bh) >= c.finish_yellow_min_fill_ratio):
                    present = True
                    break
        if key != self.last:
            self.last = key
            self.count = self.count+1 if present else 0
        if not present:
            self.count = 0
        return self.count >= c.finish_stable_frames
