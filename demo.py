"""全流程离线演示：合成场景 + 理想运动反馈 + 原Controller + 真正图片落盘。

【不可误用】这里没有连接机器人；输出始终带 SIMULATION 水印与simulation=True。
合成ArUco只测试保存流程，不代表课程S1原生标记，也不修改任何真机配置。
【可以改】增加可重复的合成场景/故障；生产代码不能导入FakeRobotIO控制实车。
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np

from contracts import (BBox, BranchObs, BranchPath, GimbalPose, LightObs, LineObs,
                       Meta, Motion, Observation, ObstacleObs, Sample, Telemetry, ZERO)
from media_service import MediaService


class FakeRobotIO:
    """仅演示：下发速度成为下周期反馈，以小步积分出理想里程计/云台角度。"""
    def __init__(self, config, clock):
        self.c, self.clock = config, clock
        self.motion = ZERO
        self.pose = [0.0, 0.0, 0.0]
        self.gimbal = [config.drive_pan_right_deg, config.drive_tilt_up_deg]
        self.history = []
        self.fault = None

    def apply(self, motion, lease_s):
        if not isinstance(motion, Motion):
            raise TypeError("BAD_DEMO_MOTION")
        self.motion = motion
        self.history.append(motion)

    def stop_all(self):
        self.motion = ZERO

    def close(self):
        self.stop_all()

    def advance(self, dt):
        m = self.motion
        yaw = math.radians(self.pose[2])
        self.pose[0] += (m.forward_mps*math.cos(yaw)-m.right_mps*math.sin(yaw))*dt
        self.pose[1] += (m.forward_mps*math.sin(yaw)+m.right_mps*math.cos(yaw))*dt
        self.pose[2] += m.yaw_right_dps*dt
        self.gimbal[0] = min(self.c.gimbal_pan_max_deg, max(self.c.gimbal_pan_min_deg,
                                                        self.gimbal[0]+m.pan_right_dps*dt))
        self.gimbal[1] = min(self.c.gimbal_tilt_max_deg, max(self.c.gimbal_tilt_min_deg,
                                                         self.gimbal[1]+m.tilt_up_dps*dt))

    def latest_telemetry(self):
        now = self.clock()
        m = self.motion
        return Telemetry({}, Sample(tuple(self.pose), now, True),
            Sample((m.forward_mps, m.right_mps, m.yaw_right_dps), now, True),
            Sample(GimbalPose(*self.gimbal), now, True))


class DemoMediaService(MediaService):
    """复用正式保存与校验；每张图片和事件明确说明是模拟素材。"""
    def submit(self, req):
        super().submit(dataclasses.replace(req, metadata=dict(req.metadata, simulation=True)))

    def log_event(self, event):
        super().log_event(dict(event, simulation=True))


def _aruco_image(marker_id, size):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    return cv2.aruco.drawMarker(dictionary, marker_id, size)


class DemoCourse:
    def __init__(self, controller, media, io, clock):
        self.controller, self.media, self.io, self.clock = controller, media, io, clock
        self.stages = ("warmup", "marker_1", "marker_2", "marker_3", "marker_4", "marker_5",
                       "broken_line", "external_light", "obstacle", "fork_light", "fork_jam", "finish")
        self.index = 0
        self.entered_at = clock()
        self.visited = []
        self.scene_ticks = 0
        self.fid = 0
        self._red_saved_at = None
        self._aruco = {i: _aruco_image(i, 192) for i in range(1, 6)}
        self._mark_stage()

    @property
    def stage(self):
        return self.stages[self.index]

    def _mark_stage(self):
        self.visited.append(self.stage)
        self.media.log_event({"event": "demo_scene", "scene": self.stage})

    def saved(self, kind):
        return sum(1 for request_id, receipt in self.controller.receipts.items()
                   if receipt.status == "SAVED"
                   and self.controller.request_records[request_id][0].kind == kind)

    def _cruising(self):
        c = self.controller
        return c.active is None and not c.need_reacquire and c.state == "FOLLOW"

    def update(self):
        c = self.controller
        elapsed = self.clock()-self.entered_at
        stage = self.stage
        ready = False
        if stage == "warmup":
            ready = self._cruising() and elapsed >= .3
        elif stage.startswith("marker_"):
            ready = int(stage[-1]) in c.ctx.completed_marker_ids and self._cruising()
        elif stage == "broken_line":
            ready = self.saved("broken_line_recovered") >= 1 and self._cruising()
        elif stage == "external_light":
            ready = self.saved("red_stop") >= 1 and self.saved("green_go") >= 1 and self._cruising()
        elif stage == "obstacle":
            ready = self.saved("obstacle_pass") >= 1 and self._cruising()
        elif stage.startswith("fork_"):
            ready = "demo_"+stage in c.ctx.completed_fork_ids and self._cruising()
        if ready and self.index < len(self.stages)-1:
            self.index += 1
            self.entered_at = self.clock()
            self.scene_ticks = 0
            self._mark_stage()

    def observation(self):
        c, stage, now = self.controller, self.stage, self.clock()
        elapsed = now-self.entered_at
        self.fid += 1
        self.scene_ticks += 1
        image = np.full((480, 640, 3), 225, np.uint8)
        cv2.line(image, (320, 479), (320, 245), (255, 0, 0), 18)
        lights = ()
        front, ahead = 2.0, False
        line_visible = True
        paths = ()
        fork_id, fork_visible = "", False
        meta = Meta("local", now, self.fid, self.fid, None)
        if stage.startswith("marker_"):
            marker_id = int(stage[-1])
            # 标签在蓝线两侧；画面偏移由模拟云台反馈决定，真正的瞄准算法须消除误差。
            offset = 42 if marker_id % 2 else -42
            center_x = int(320+offset-self.io.gimbal[0]*6)
            center_y = int(240+18+self.io.gimbal[1]*6)
            x, y = center_x-96, center_y-96
            cv2.rectangle(image, (x-12, y-12), (x+204, y+204), (255, 255, 255), -1)
            image[y:y+192, x:x+192] = cv2.cvtColor(self._aruco[marker_id], cv2.COLOR_GRAY2BGR)
        elif stage == "broken_line":
            line_visible = elapsed > 1.4
            if not line_visible:
                image[245:, :] = 225
        elif stage == "external_light":
            if self.saved("red_stop") and self._red_saved_at is None:
                self._red_saved_at = now
            color = "GREEN" if self._red_saved_at is not None and now-self._red_saved_at > .25 else "RED"
            cv2.circle(image, (475, 140), 28, (0, 220, 0) if color == "GREEN" else (0, 0, 240), -1)
            # 使用真的圆灯像素算法，track_id跨红绿改变由TrafficLight维护。
        elif stage == "obstacle":
            phase = c.obstacle.phase if c.active_state == "AVOID" else "STOP"
            front = .30 if phase in {"STOP", "SHIFT_OUT"} and not self.saved("obstacle_pass") else 2.0
            ahead = front <= c.c.stop_distance_m
            if ahead:
                cv2.rectangle(image, (280, 275), (360, 350), (80, 80, 80), -1)
            if c.active_state == "AVOID":
                # 同一个场景的路线要等回到起始横向走廊才重新可见。
                outward = abs(c.obstacle._progress(tuple(self.io.pose))[1])
                line_visible = phase in {"STOP", "SAVE"} or outward < .035
        elif stage.startswith("fork_"):
            fork_id = "demo_"+stage
            progress = c.branch._distance(tuple(self.io.pose)) if c.active_state == "BRANCH" and c.branch.origin else 0.0
            already_done = fork_id in c.ctx.completed_fork_ids
            fork_visible = not already_done and progress < .075
            target_x = 240+80*min(1, progress/.075)
            if fork_visible:
                cv2.line(image, (320, 430), (int(target_x), 220), (255, 0, 0), 16)
                cv2.line(image, (320, 430), (430, 220), (255, 0, 0), 16)
                if stage == "fork_light":
                    lights = (LightObs(meta, "demo_fixed_left", "GREEN", BBox(215, 150, 265, 200), True),
                              LightObs(meta, "demo_fixed_right", "RED", BBox(405, 150, 455, 200), True))
                    cv2.circle(image, (240, 175), 25, (0, 220, 0), -1)
                    cv2.circle(image, (430, 175), 25, (0, 0, 240), -1)
                    # 已在测试场地登记为固定岔路灯；不把临时外部灯登记进去。
                    c.traffic.set_fixed_branch_light_ids({"demo_fixed_left", "demo_fixed_right"})
                else:
                    cv2.rectangle(image, (395, 170), (465, 245), (30, 30, 170), -1)
                paths = (BranchPath(fork_id+":left", "LEFT", (target_x, 278),
                                    "demo_fixed_left" if stage == "fork_light" else None,
                                    None if stage == "fork_light" else False),
                         BranchPath(fork_id+":right", "RIGHT", (430, 278),
                                    "demo_fixed_right" if stage == "fork_light" else None,
                                    None if stage == "fork_light" else True))
        elif stage == "finish":
            cv2.rectangle(image, (40, 360), (600, 384), (0, 255, 255), -1)
        cv2.putText(image, "SIMULATION - NOT REAL ROBOT EVIDENCE", (14, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 170), 1, cv2.LINE_AA)
        cv2.putText(image, stage, (14, 45), cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 40, 40), 1)
        frame = self.media.publish_frame(image, received_at=now, frame_id=self.fid)
        if stage == "external_light":
            lights = c.traffic.detect(frame)
        marker_obs = c.marker.detect(frame, Sample(None, now, False))
        # 普通路段使用实际蓝线像素检测；遮挡/绕障阶段由已知合成几何明确给可见性。
        line = c.line.detect(frame, Sample(None, now, False))
        if not line_visible:
            line = LineObs(meta, False, None, None)
        elif stage.startswith("fork_") and fork_visible:
            line = LineObs(meta, True, 0.0, 0.0)
        obstacle = ObstacleObs(meta, ahead, front, True, True)
        return Observation(frame, line, marker_obs, lights, obstacle,
                           BranchObs(meta, fork_id, fork_visible, paths), self.io.latest_telemetry(), now)


def run_demo(config):
    from main import Controller
    # 【不可泄漏到实车】所有覆盖仅在这个新frozen Config实例生效。
    demo_config = dataclasses.replace(config, marker_source="local", marker_verifier="aruco",
        marker_aruco_dictionary="DICT_4X4_50", marker_template_dir="", line_source="local",
        line_hsv_ranges=(((90, 80, 50), (135, 255, 255)),), traffic_mode="external",
        external_light_release="green",  # 历史全流程演示含红转绿；今年撤灯规则另有专项测试。
        drive_pan_right_deg=0.0, drive_tilt_up_deg=0.0,
        obstacle_image_calibrated=True, obstacle_floor_hsv=(((0, 0, 150), (179, 70, 255)),),
        obstacle_floor_clear_ratio=.78, obstacle_shift_m=.10, obstacle_pass_m=.12,
        branch_mode="auto", branch_layout_calibrated=True, branch_commit_distance_m=.12,
        branch_congestion_calibrated=True, finish_rule_confirmed=True, finish_mode="yellow_line",
        finish_min_run_s=.1, recovery_probe_s=.3, recovery_search_leg_s=.2,
        run_timeout_s=240.0, marker_timeout_s=35.0)
    now = [100.0]
    clock = lambda: now[0]
    io = FakeRobotIO(demo_config, clock)
    media = DemoMediaService(demo_config, clock=clock)
    run_id = "SIMULATION_"+uuid.uuid4().hex[:12]
    controller = Controller(demo_config, io, media, clock, run_id=run_id)
    report = None
    try:
        media.start(None, run_id)
        course = DemoCourse(controller, media, io, clock)
        for _ in range(4800):
            dt = .05
            io.advance(dt)
            now[0] += dt
            obs = course.observation()
            controller.tick(obs)
            # 演示用屏障：等待真实文件写入，避免加速模拟时钟跑过异步硬盘线程。
            # 不在Controller/任务tick内阻塞，不影响正式控制回路。
            deadline = time.monotonic()+3.0
            while any(media.poll(key).status == "PENDING" for key in controller.pending):
                if time.monotonic() >= deadline:
                    controller.error("DEMO_DISK_TIMEOUT")
                    break
                time.sleep(.002)
            if controller.state in {"FINISHED", "ERROR"}:
                break
            course.update()
        else:
            controller.error("DEMO_SCENE_TIMEOUT")
        report = dict(controller.report(), simulation=True,
            explanation="合成场景与理想反馈验证程序集成，不是实车验收或比赛计分证据。",
            marker_format="ArUco for offline demo only; robot default remains native SDK + real template verifier",
            simulated_branch_light_identity=["demo_fixed_left", "demo_fixed_right"],
            scenes=course.visited, simulated_elapsed_s=round(now[0]-100, 2),
            evidence_count=sum(r.status == "SAVED" for r in controller.receipts.values()),
            final_motion=dataclasses.asdict(io.motion))
    finally:
        io.stop_all()
        media.close()
        io.close()
    if report is not None:
        path = Path(demo_config.output_dir) / run_id / "simulation_report.json"
        report["report_path"] = str(path.resolve())
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
