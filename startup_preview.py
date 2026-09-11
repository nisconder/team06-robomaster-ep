"""全套任务启动窗口：只画已有帧副本，不读取相机、不连接SDK、不发动作。"""
from __future__ import annotations

import math
import numpy as np

from contracts import Frame
from tof_diagnostics import concise_tof_summary


class StartupPreview:
    """【不可误导】这里有效测量稳定后会自动开跑，不是永久静止的组员预览。"""
    def __init__(self, cv2_module=None):
        if cv2_module is None:
            import cv2 as cv2_module
        self.cv2 = cv2_module
        self.window = "RoboMaster startup - AUTO START after checks pass"
        self.opened = False
        self.next_print_at = -math.inf

    def show(self, frame, diagnostics, status, now):
        valid_image = (isinstance(frame, Frame) and isinstance(frame.image, np.ndarray)
                       and frame.image.dtype == np.uint8 and frame.image.ndim == 3
                       and frame.image.shape[2] == 3 and all(frame.image.shape[:2]))
        image = frame.image.copy() if valid_image else np.zeros((360, 800, 3), np.uint8)
        report = diagnostics if isinstance(diagnostics, dict) else {}
        frame_text = ("id={} age={:.3f}s".format(frame.frame_id, now-frame.received_at)
                      if valid_image and isinstance(frame.received_at, (int, float))
                      else "NO VALID CAMERA IMAGE")
        rows = ["STARTUP: " + status, "Commands: ALL ZERO | AUTO START after checks pass",
                "Frame: " + frame_text,
                "TOF: {} raw={}".format(report.get("status", "UNKNOWN"), repr(report.get("raw"))),
                "TOF callback={} age={}s".format(report.get("callback_count", "?"), report.get("age_s", "?")),
                "Q / ESC: STOP and close"]
        for index, row in enumerate(rows):
            text = row.encode("ascii", "backslashreplace").decode("ascii")[:145]
            point = (8, 24 + index*25)
            self.cv2.putText(image, text, point, self.cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 0, 0), 3)
            self.cv2.putText(image, text, point, self.cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
        self.opened = True  # 即使imshow中途失败，finally也尝试释放这个窗口。
        self.cv2.imshow(self.window, image)
        if now >= self.next_print_at:
            self.next_print_at = now + 1.0
            print("[启动停车等待] " + concise_tof_summary(report), flush=True)
        if self.cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            raise KeyboardInterrupt("USER_STOP_DURING_STARTUP")

    def close(self):
        if self.opened:
            self.opened = False
            try:
                self.cv2.destroyWindow(self.window)
            except Exception:
                pass  # 关闭窗口失败不能遮盖原始设备错误/用户停车。
