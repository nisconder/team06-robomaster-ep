"""成员3：有界断线恢复/重新接线。

【可修改】CONFIRM/PROBE/SEARCH 的搜索策略与控制增益。
【不可修改】goal键、暂停冻结、距离未知停车、不同新观测稳定、终态零动作。
只有 BROKEN_LINE 可以产生断线计分候选；REACQUIRE 不重复计分。
"""
from __future__ import annotations

import math
import uuid

from contracts import EvidenceRequest, Frame, Motion, TaskStep, ZERO
from vision_utils import clip, fresh, observation_key


class LineRecovery:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.active = False
        self._paused = False
        self._skip_dt = False
        self._invalid = False
        self._cancelled = None
        self._elapsed = self._phase_s = 0.0
        self._phase = "CONFIRM"
        self._stable = 0
        self._last_key = None
        self._last_error_x = None
        self._cause = None
        self._terminal = None

    def start(self, obs, ctx, goal):
        self.reset()
        self.active = True
        if (not isinstance(goal, dict) or set(goal) != {"cause", "last_error_x"}
                or goal["cause"] not in ("BROKEN_LINE", "REACQUIRE")):
            self._invalid = True
            return
        value = goal["last_error_x"]
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or abs(value) > 1):
            self._invalid = True
            return
        self._last_error_x = value
        self._cause = goal["cause"]

    def pause(self, now):
        self._paused = True

    def resume(self, obs, now):
        self._paused = False
        self._skip_dt = True
        # 【不可修改】暂停后不延续旧运动计时/稳定帧，重新观察与规划。
        self._phase = "CONFIRM"
        self._phase_s = 0.0
        self._stable = 0
        self._last_key = observation_key(obs.line.meta)

    def cancel(self, reason):
        self.active = False
        self._cancelled = reason
        self._phase = "CANCELLED"
        self._terminal = None

    def _safe_front(self, obs):
        obstacle = obs.obstacle
        return (fresh(obstacle.meta, obs.now, self.config.range_max_age_s)
                and obstacle.ahead is False and obstacle.front_m is not None
                and math.isfinite(obstacle.front_m)
                and self.config.stop_distance_m is not None
                and obstacle.front_m > self.config.stop_distance_m)

    def _finish(self, status, reason, evidence=None):
        self._terminal = TaskStep(status, ZERO, reason, evidence)
        return self._terminal

    def tick(self, obs, ctx, dt):
        if self._terminal is not None:
            # 同一terminal复读不再反复提交证据。
            return TaskStep(self._terminal.status, ZERO, self._terminal.reason)
        if self._invalid:
            return self._finish("FAILED", "BAD_INPUT")
        if not self.active:
            return self._finish("FAILED", "CANCELLED" if self._cancelled else "BAD_INPUT")
        if self._paused:
            return TaskStep("RUNNING", ZERO, "PAUSED")
        dt = 0.0 if self._skip_dt else max(0.0, dt)
        self._skip_dt = False
        self._elapsed += dt
        if self._elapsed > self.config.recovery_timeout_s:
            return self._finish("FAILED", "TIMEOUT")
        line = obs.line
        if not fresh(line.meta, obs.now, self.config.vision_max_age_s):
            self._stable = 0
            return TaskStep("RUNNING", ZERO, "STALE_INPUT")
        key = observation_key(line.meta)
        good = (line.visible and line.error_x is not None and math.isfinite(line.error_x)
                and abs(line.error_x) <= self.config.line_reacquire_error)
        if key != self._last_key:
            self._last_key = key
            self._stable = self._stable+1 if good else 0
        if self._stable >= self.config.line_stable_frames:
            evidence = None
            if self._cause == "BROKEN_LINE":
                frame = obs.frame
                if frame is None or not fresh(frame, obs.now, self.config.frame_max_age_s):
                    return TaskStep("RUNNING", ZERO, "STALE_INPUT")
                copied = frame.image.copy()
                copied.setflags(write=False)
                evidence = EvidenceRequest(str(uuid.uuid4()), ctx.run_id,
                    "broken_line_recovered", Frame(frame.frame_id, frame.received_at, copied), None,
                    "Broken line recovered", {"cause": "BROKEN_LINE", "candidate": True})
            return self._finish("SUCCEEDED", "LINE_RECOVERED", evidence)
        if good:
            return TaskStep("RUNNING", ZERO, "LINE_STABILIZING")
        if line.visible and line.error_x is not None and math.isfinite(line.error_x):
            self._last_error_x = clip(line.error_x, -1, 1)
            if not self._safe_front(obs):
                return TaskStep("RUNNING", ZERO, "NO_SAFE_PATH")
            yaw = clip(self.config.line_kp*line.error_x, -self.config.recovery_search_yaw_dps,
                       self.config.recovery_search_yaw_dps)
            return TaskStep("RUNNING", Motion(0.0, 0.0, yaw), "RECOVERY_CENTERING")
        # ===== 成员3可优化区：有界前探与左右交替搜索 =====
        if self._last_error_x is None:
            return TaskStep("RUNNING", ZERO, "TARGET_LOST")
        if self._phase == "CONFIRM":
            self._phase_s += dt
            if self._phase_s >= self.config.recovery_confirm_s:
                self._phase, self._phase_s = "PROBE", 0.0
            return TaskStep("RUNNING", ZERO, "LOSS_CONFIRMING")
        if not self._safe_front(obs):
            return TaskStep("RUNNING", ZERO, "NO_SAFE_PATH")
        self._phase_s += dt
        if self._phase == "PROBE":
            if self._phase_s < self.config.recovery_probe_s:
                return TaskStep("RUNNING", Motion(self.config.recovery_probe_mps, 0.0, 0.0),
                                "RECOVERY_PROBE")
            self._phase, self._phase_s = "SEARCH", 0.0
            return TaskStep("RUNNING", ZERO, "RECOVERY_SEARCH_START")
        # + - - + 使转角相对开始朝向往复，不单向持续打转。
        leg = int(self._phase_s / self.config.recovery_search_leg_s) % 4
        direction = (1, -1, -1, 1)[leg] * (1 if self._last_error_x >= 0 else -1)
        return TaskStep("RUNNING", Motion(0.0, 0.0, direction*self.config.recovery_search_yaw_dps),
                        "RECOVERY_SEARCH")
        # ===== 成员3可优化区结束 =====
