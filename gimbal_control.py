"""【成员1维护/不可各自复制改符号】文档11.3的公共云台姿态控制器。"""
import time
from contracts import fresh


class GimbalController:
    def __init__(self, config, clock=time.monotonic):
        self.config = config
        self.clock = clock
        self.reset()

    def reset(self):
        self._last = None
        self._count = 0
        self._target = None

    def hold(self, telemetry, target, dt):
        c = self.config
        s = telemetry.gimbal
        if not fresh(s, self.clock(), c.telemetry_max_age_s):
            self.reset()
            return 0.0, 0.0
        def clip(x):
            return max(-c.max_gimbal_dps, min(c.max_gimbal_dps, x))
        pan = clip((target.pan_right_deg - s.value.pan_right_deg) * c.gimbal_hold_kp)
        tilt = clip((target.tilt_up_deg - s.value.tilt_up_deg) * c.gimbal_hold_kp)
        # 【不可移除】真实限位处不再向外驱动。
        if (s.value.pan_right_deg <= c.gimbal_pan_min_deg and pan < 0 or
                s.value.pan_right_deg >= c.gimbal_pan_max_deg and pan > 0):
            pan = 0.0
        if (s.value.tilt_up_deg <= c.gimbal_tilt_min_deg and tilt < 0 or
                s.value.tilt_up_deg >= c.gimbal_tilt_max_deg and tilt > 0):
            tilt = 0.0
        return pan, tilt

    def ready(self, telemetry, target):
        c, s = self.config, telemetry.gimbal
        if self._target != target:
            self.reset()
            self._target = target
        if not fresh(s, self.clock(), c.telemetry_max_age_s):
            self._count = 0
            return False
        within = (abs(target.pan_right_deg - s.value.pan_right_deg) <= c.gimbal_pose_tolerance_deg
                  and abs(target.tilt_up_deg - s.value.tilt_up_deg) <= c.gimbal_pose_tolerance_deg)
        if not within:
            self._count = 0
        if s.received_at != self._last:
            self._last = s.received_at
            self._count = self._count + 1 if within else 0
        return within and self._count >= c.pose_stable_frames
