"""成员1 总入口与唯一调度器。

【不可自行修改】安全优先级、单一动作出口、epoch、截图回执去重、终态零动作。
【可扩展】在 _select 中接入新增策略；必须经过成员1统一联调。
成员2–8只改自己的模块可优化区，不向其他模块发送机器人指令。

【直接运行】编辑器中打开本文件，选择课程 Python 3.8，点击“运行”。
不带参数时自动读取本文件旁的 course.json，检查通过后启动全套实车任务。
首次缺少配置时生成原装EP默认配置并启动；ToF须通过真实回调确认。终端 Ctrl+C 停车。

python main.py                       # 同编辑器直接运行：全套实车入口
python main.py --write-config course.json
python main.py --config course.json --check
python main.py --config course.json --robot
python main.py --demo                 # 合成观测+模拟反馈，绝不连接实车
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
import uuid
from pathlib import Path
from types import MappingProxyType

from config import Config, load_config, preflight, write_example
from contracts import (BranchObs, EvidenceRequest, GimbalPose, Motion, Observation,
                       RunContext, TaskStep, ZERO, fresh)
from gimbal_control import GimbalController
from finish_detector import FinishDetector
from line_follow import LineFollower
from line_recovery import LineRecovery
from marker_task import MarkerTask
from traffic_light import TrafficLight
from obstacle_task import ObstacleTask
from branch_task import BranchTask
from media_service import MediaService
from robot_io import RobotIO
from startup_check import check_devices
from connection_startup import connect_checked


class Controller:
    """可注入RobotIO/媒体/时钟/Observation，离线测试复用与实车完全相同的调度逻辑。"""

    def __init__(self, config, io, media, clock=time.monotonic, run_id=None):
        self.c, self.io, self.media, self.clock = config, io, media, clock
        self.ctx = RunContext(run_id or uuid.uuid4().hex, config.attempt_no, config.team_id,
                              frozenset(), frozenset(), MappingProxyType({}), config)
        self.gimbal = GimbalController(config, clock)
        self.drive_pose = GimbalPose(config.drive_pan_right_deg, config.drive_tilt_up_deg)
        self.line = LineFollower(config)
        self.recovery = LineRecovery(config)
        self.marker = MarkerTask(config, gimbal_controller=GimbalController(config, clock))
        self.traffic = TrafficLight(config)
        self.traffic.set_fixed_branch_light_ids(self.traffic.fixed_template_ids)
        self.obstacle = ObstacleTask(config)
        self.branch = BranchTask(config)
        self.finish = FinishDetector(config)
        self.state = "INIT"
        self.reason = "STARTUP"
        self.active = None
        self.active_state = None
        self.active_light_id = None
        self.goal = None
        self.epoch = 0
        self.valid_epochs = set()
        self.pending = {}
        self.receipts = {}
        self.request_records = {}
        self.successful_forks = set()
        self.retry_counts = {}
        self.waiting_light = False
        self.resume_pending = False
        self.green_pending = None
        self.known_road_lights = set()
        self.last_error = None
        self.last_applied = ZERO
        self.started_at = clock()
        self.last_tick_at = self.started_at
        self.line_lost_at = None
        self.uncertain_at = None
        self.uncertain_key = None
        self.need_reacquire = False
        self.finish_pending = False
        self.transitions = []

    def _state(self, name, reason):
        if name != self.state or reason != self.reason:
            self.media.log_event({"event": "state", "from": self.state, "to": name,
                                  "reason": reason, "epoch": self.epoch})
            if name != self.state:
                self.transitions.append(name)
        self.state, self.reason = name, reason

    def _cancel(self, reason):
        if self.active is not None:
            self.active.cancel(reason)
            self.valid_epochs.discard(self.epoch)
        self.active = None
        self.active_state = None
        self.active_light_id = None
        self.goal = None
        self.epoch += 1  # 【不可删除】取消后旧TaskStep不能作用到新任务。
        self.line.reset()

    def error(self, reason):
        self.io.stop_all()
        self.last_applied = ZERO
        self._cancel(reason)
        if self.waiting_light:
            self.traffic.cancel(reason)
        self.waiting_light = False
        self._state("ERROR", reason)

    def _submit(self, request, epoch):
        if request is None or request.request_id in self.request_records:
            return
        if request.run_id != self.ctx.run_id:
            raise ValueError("WRONG_RUN_EVIDENCE")
        self.request_records[request.request_id] = (request, epoch)
        self.pending[request.request_id] = self.clock()
        self.media.submit(request)

    def _poll_receipts(self):
        # 【不可改】所有记录变更在主控线程串行，成员得到MappingProxy快照。
        for request_id in tuple(self.pending):
            receipt = self.media.poll(request_id)
            request, epoch = self.request_records[request_id]
            if receipt.status == "PENDING":
                if self.clock()-self.pending[request_id] > self.c.save_timeout_s * (self.c.evidence_save_retries+2):
                    self.error("SAVE_TIMEOUT")
                continue
            self.pending.pop(request_id)
            self.receipts[request_id] = receipt
            if epoch not in self.valid_epochs:
                self.media.log_event({"event": "ignored_cancelled_receipt", "request_id": request_id})
                continue
            if receipt.status == "SAVED":
                if request.kind == "marker":
                    marker_id = request.proof.marker_id
                    self.ctx = dataclasses.replace(self.ctx,
                        completed_marker_ids=self.ctx.completed_marker_ids | {marker_id})
                if request.kind == "branch_pass":
                    fork_id = request.metadata.get("fork_id")
                    if fork_id in self.successful_forks:
                        self.ctx = dataclasses.replace(self.ctx,
                            completed_fork_ids=self.ctx.completed_fork_ids | {fork_id})
            elif request.kind in {"green_go", "broken_line_recovered"}:
                # 这两类由主控承担保存重试，任务已结束；其他由责任任务处理回执。
                retry = int(request.metadata.get("save_retry", 0))
                if retry >= self.c.evidence_save_retries:
                    self.error("SAVE_FAILED")
                else:
                    new_req = dataclasses.replace(request, request_id=uuid.uuid4().hex,
                        metadata=dict(request.metadata, save_retry=retry+1))
                    self._submit(new_req, epoch)
        self.ctx = dataclasses.replace(self.ctx, receipts=MappingProxyType(dict(self.receipts)))

    def _front_fresh(self, obs):
        o = obs.obstacle
        return (fresh(o.meta, obs.now, self.c.range_max_age_s) and o.front_m is not None
                and math.isfinite(o.front_m) and o.front_m > 0)

    def _hard_fault(self, obs):
        if getattr(self.io, "fault", None):
            return "SDK_FAULT"
        if getattr(self.media, "fault", None):
            return "MEDIA_FAULT"
        if not fresh(obs.frame, obs.now, self.c.frame_max_age_s):
            return "STALE_FRAME"
        for name in ("gimbal", "velocity", "pose"):
            if not fresh(getattr(obs.telemetry, name), obs.now, self.c.telemetry_max_age_s):
                return "STALE_" + name.upper()
        if not self._front_fresh(obs):
            return "STALE_RANGE"
        if obs.obstacle.front_m <= self.c.emergency_distance_m:
            return "OBSTACLE_TOO_CLOSE"
        return None

    def _apply(self, motion):
        self.io.apply(motion, lease_s=self.c.command_lease_s)
        self.last_applied = motion

    def _hold_pose(self, obs, dt):
        pan, tilt = self.gimbal.hold(obs.telemetry, self.drive_pose, dt)
        self._apply(Motion(0, 0, 0, pan, tilt))

    def _start(self, task, state, obs, goal):
        self.line.reset()
        self.epoch += 1
        self.valid_epochs.add(self.epoch)
        self.active, self.active_state, self.goal = task, state, dict(goal)
        self.active_light_id = (next((p.light_id for p in obs.branch.paths
                                     if p.path_id == goal["path_id"]), None) if state == "BRANCH" else None)
        task.start(obs, self.ctx, goal)
        self._state(state, "TASK_STARTED")

    def _uncertain(self, key, obs):
        if self.uncertain_key != key:
            self.uncertain_key, self.uncertain_at = key, obs.now
        self._apply(ZERO)
        if obs.now-self.uncertain_at > self.c.uncertainty_timeout_s:
            self.error(key)
        else:
            self._state(self.state, key)

    def _select(self, obs):
        # 【不可随意改优先级】障碍 > 岔路 > 标记 > 断线 > 循线。
        if obs.obstacle.ahead is True and obs.obstacle.front_m <= self.c.stop_distance_m:
            choices = [s for s, clear in (("LEFT", obs.obstacle.left_clear), ("RIGHT", obs.obstacle.right_clear)) if clear is True]
            if not choices:
                self._uncertain("NO_SAFE_PATH", obs)
                return False
            side = self.c.obstacle_default_side if self.c.obstacle_default_side in choices else choices[0]
            self._start(self.obstacle, "AVOID", obs, {"side": side})
        elif obs.branch.visible and obs.branch.fork_id not in self.ctx.completed_fork_ids:
            path = self.branch.choose(obs, self.ctx)
            if path is None:
                self._uncertain("BRANCH_UNCERTAIN", obs)
                return False
            self._start(self.branch, "BRANCH", obs, {"fork_id": obs.branch.fork_id, "path_id": path})
        elif (target := self.marker.select(obs, self.ctx)) is not None:
            self._start(self.marker, "MARKER", obs, {"marker_id": target})
        elif self.need_reacquire:
            self.need_reacquire = False
            self._start(self.recovery, "RECOVER", obs, {"cause": "REACQUIRE", "last_error_x": self.last_error})
        elif not obs.line.visible:
            if self.line_lost_at is None:
                self.line_lost_at = obs.now
            if obs.now-self.line_lost_at < self.c.line_lost_confirm_s:
                self._apply(ZERO)
                return False
            self._start(self.recovery, "RECOVER", obs, {"cause": "BROKEN_LINE", "last_error_x": self.last_error})
        else:
            self.line_lost_at = None
            self._state("FOLLOW", "FOLLOWING")
        self.uncertain_key = self.uncertain_at = None
        return True

    def _red_light(self, obs, pose_ready):
        if self.active_state == "BRANCH":
            path = next((p for p in obs.branch.paths if p.path_id == self.goal["path_id"]), None)
            if path is not None and path.light_id is not None:
                self.active_light_id = path.light_id
            if self.active_light_id is not None:
                red = next((l for l in obs.lights if l.track_id == self.active_light_id and l.round and
                            l.color == "RED" and fresh(l.meta, obs.now, self.c.vision_max_age_s)), None)
                if red is not None:
                    return red.track_id
        if self.c.traffic_mode == "external":
            # v1.1【不可删除】助教可在任意任务/云台视角突然放入红灯。
            # 首个有效圆红灯即抢占，不等待重新回到驾驶姿态，也不先完成瞄准。
            return self.traffic.current_stop_light(obs)
        if pose_ready:
            # 当前道路几何只有行驶视角有效；已关联的ID可在任务期间继续跟踪。
            candidates = self.traffic.associated_road_lights(obs)
            self.known_road_lights = {l.track_id for l in candidates} if len(candidates) == 1 else set()
            return self.traffic.current_stop_light(obs)
        return next((l.track_id for l in obs.lights if l.track_id in self.known_road_lights
                     and l.round and l.color == "RED" and fresh(l.meta, obs.now, self.c.vision_max_age_s)), None)

    def _green_evidence(self, obs):
        if self.green_pending is None or self.waiting_light:
            return
        light_id, green_at, epoch = self.green_pending
        s = obs.telemetry.velocity
        # 【不可改】看见绿灯只允许起步；有新鲜实测速度并确实下发前进指令才记green_go。
        if (s.received_at > green_at and fresh(s, obs.now, self.c.telemetry_max_age_s)
                and s.value[0] > self.c.stop_velocity_mps
                and self.last_applied.forward_mps > 0):
            request = EvidenceRequest(uuid.uuid4().hex, self.ctx.run_id, "green_go", obs.frame,
                None, "Team %s goes after green light" % self.ctx.team_id,
                {"light_id": light_id, "green_confirmed_at": green_at,
                 "velocity_received_at": s.received_at, "velocity": list(s.value)})
            self._submit(request, epoch)
            self.green_pending = None

    def _terminal(self, step, obs):
        if step.status == "FAILED":
            key = (self.active_state, repr(self.goal))
            retries = self.retry_counts.get(key, 0)
            # 重试只能回到当前观测重新select，不能从旧位移/旧阶段继续开车。
            if step.reason in {"TARGET_LOST", "NO_SAFE_PATH"} and retries < self.c.max_task_retries:
                self.retry_counts[key] = retries+1
                self._cancel(step.reason)
                self.need_reacquire = True
                self._state("INIT", "REPLAN")
            else:
                self.error(step.reason)
            return
        state = self.active_state
        if state == "BRANCH":
            fork_id = self.goal["fork_id"]
            self.successful_forks.add(fork_id)
            if any(req.kind == "branch_pass" and req.metadata.get("fork_id") == fork_id
                   and self.receipts.get(rid) is not None and self.receipts[rid].status == "SAVED"
                   for rid, (req, ep) in self.request_records.items() if ep in self.valid_epochs):
                self.ctx = dataclasses.replace(self.ctx, completed_fork_ids=self.ctx.completed_fork_ids | {fork_id})
        self.active = self.active_state = self.goal = None
        self.active_light_id = None
        self.line.reset()
        self.line_lost_at = None
        self.need_reacquire = state in {"MARKER", "BRANCH", "AVOID"}
        self._state("INIT", "TASK_COMPLETE")

    def tick(self, obs):
        """推进一个周期，不阻塞、不sleep；只允许本函数将单个任务动作送到IO。"""
        if self.state in {"ERROR", "FINISHED"}:
            self.io.stop_all()
            return
        dt = max(0.0, obs.now-self.last_tick_at)
        self.last_tick_at = obs.now
        self._poll_receipts()
        if self.state == "ERROR":
            return
        if obs.now-self.started_at > self.c.run_timeout_s:
            self.error("RUN_TIMEOUT")
            return
        fault = self._hard_fault(obs)
        if fault:
            if self.state == "INIT" and obs.now-self.started_at < self.c.startup_timeout_s and fault.startswith("STALE_"):
                self._apply(ZERO)
            else:
                self.error(fault)
            return
        pose_ready = self.gimbal.ready(obs.telemetry, self.drive_pose)
        if self.finish_pending:
            self._apply(ZERO)
            if not self.pending:
                self._state("FINISHED", "CONFIRMED_FINISH")
            return
        red = self._red_light(obs, pose_ready)
        if red is not None and not self.waiting_light:
            if self.active is not None:
                self.active.pause(obs.now)
            else:
                self.epoch += 1
                self.valid_epochs.add(self.epoch)
            self.line.reset()
            self.traffic.start(obs, self.ctx, {"light_id": red})
            self.waiting_light = True
            self._state("WAIT_LIGHT", "RED_HOLD")
        if self.waiting_light:
            step = self.traffic.tick(obs, self.ctx, dt)
            self._submit(step.evidence, self.epoch)
            self._apply(ZERO)  # 红灯等待不叠加云台保持动作。
            if step.status == "FAILED":
                self.error(step.reason)
            elif step.status == "SUCCEEDED":
                # 【第6项必要交接】撤灯恢复不能记成green_go；当周期仍ZERO，下周期重查红灯。
                removed = step.reason == "RED_REMOVED"
                self.green_pending = None if removed else (self.traffic.target, obs.now, self.epoch)
                self.media.log_event({"event": "light_release", "light_id": self.traffic.target,
                                      "release_mode": "red_removed" if removed else "green",
                                      "red_stop_saved": self.traffic.red_saved, "epoch": self.epoch})
                self.waiting_light = False
                self.resume_pending = True
                self.gimbal.reset()
                self._state("INIT", "RED_REMOVED_RELEASE" if removed else "GREEN_RELEASE")
            return
        if self.resume_pending:
            if self.active_state != "MARKER" and not pose_ready:
                self._hold_pose(obs, dt)
                return
            if self.active is not None:
                self.active.resume(obs, obs.now)
                self._state(self.active_state, "RESUMED")
            self.resume_pending = False
        if (pose_ready or self.c.traffic_mode == "external") and self.traffic.ambiguous_current_light(obs):
            self._uncertain("LIGHT_ASSOCIATION_UNCERTAIN", obs)
            return
        if self.active_state != "MARKER" and not pose_ready:
            self._hold_pose(obs, dt)
            return
        if self.active is None and self.finish.reached(obs, obs.now-self.started_at):
            self.finish_pending = True
            self._apply(ZERO)
            if not self.pending:
                self._state("FINISHED", "CONFIRMED_FINISH")
            return
        if self.active is None and not self._select(obs):
            return
        if fresh(obs.line.meta, obs.now, self.c.vision_max_age_s) and obs.line.visible and pose_ready:
            self.last_error = obs.line.error_x
        task_epoch = self.epoch
        step = self.active.tick(obs, self.ctx, dt) if self.active is not None else self.line.tick(obs, self.ctx, dt)
        # 本地标签复核等算法也可能耗时；发送前重新检查年龄，不能续发基于过期输入的动作。
        send_fault = self._hard_fault(dataclasses.replace(obs, now=self.clock()))
        if send_fault:
            self.error(send_fault)
            return
        if task_epoch != self.epoch:  # 同步实现仍保留epoch门槛，未来异步优化不能删除。
            self._apply(ZERO)
            return
        if step.status not in {"RUNNING", "SUCCEEDED", "FAILED"} or step.gimbal_owner not in {"HOLD", "TASK"}:
            self.error("BAD_TASK_STEP")
            return
        if not all(math.isfinite(x) for x in dataclasses.astuple(step.motion)):
            self.error("NONFINITE_MOTION")
            return
        if step.status != "RUNNING" and step.motion != ZERO:
            self.error("NONZERO_TERMINAL_MOTION")
            return
        if self.active_state == "MARKER" and any(dataclasses.astuple(step.motion)[:3]):
            self.error("MARKER_CHASSIS_VIOLATION")
            return
        self._submit(step.evidence, task_epoch)
        if step.status != "RUNNING":
            self._apply(ZERO)
            if self.active is not None:
                self._terminal(step, obs)
            else:
                self.error(step.reason)
            return
        motion = step.motion
        if step.gimbal_owner == "HOLD":
            if motion.pan_right_dps != 0 or motion.tilt_up_dps != 0:
                self.error("GIMBAL_OWNERSHIP_VIOLATION")
                return
            pan, tilt = self.gimbal.hold(obs.telemetry, self.drive_pose, dt)
            motion = dataclasses.replace(motion, pan_right_dps=pan, tilt_up_dps=tilt)
        self._apply(motion)
        self._green_evidence(obs)

    def build_observation(self):
        now = self.clock()
        frame = self.media.latest(self.c.frame_max_age_s)
        telemetry = self.io.latest_telemetry()
        line = self.line.detect(frame, self.io.latest_sdk_line())
        markers = self.marker.detect(frame, self.io.latest_sdk_markers())
        lights = self.traffic.detect(frame)
        pose_ok = (fresh(telemetry.gimbal, self.clock(), self.c.telemetry_max_age_s)
                   and abs(telemetry.gimbal.value.pan_right_deg-self.drive_pose.pan_right_deg) <= self.c.gimbal_pose_tolerance_deg
                   and abs(telemetry.gimbal.value.tilt_up_deg-self.drive_pose.tilt_up_deg) <= self.c.gimbal_pose_tolerance_deg)
        # 原装ToF持续使用；侧向瞄准的图像不用于更新行驶地面模型。
        obstacle = self.obstacle.detect(frame if pose_ok else None, telemetry)
        if pose_ok:
            branch = self.branch.detect(frame, lights, obstacle)
        else:
            branch = BranchObs(line.meta, "", False, ())
        # 视觉计算耗时不能延长旧数据有效期，最终快照使用计算完成后的单调时间。
        return Observation(frame, line, markers, lights, obstacle, branch, telemetry, self.clock())

    def report(self):
        return {"run_id": self.ctx.run_id, "attempt_no": self.ctx.attempt_no,
                "team_id": self.ctx.team_id, "state": self.state, "reason": self.reason,
                "completed_marker_ids": sorted(self.ctx.completed_marker_ids),
                "completed_fork_ids": sorted(self.ctx.completed_fork_ids),
                "saved_kinds": sorted({self.request_records[rid][0].kind for rid, receipt in self.receipts.items()
                                       if receipt.status == "SAVED"}), "transitions": self.transitions}


def run_robot(config):
    preflight(config)
    io = RobotIO()
    media = MediaService(config)
    controller = None
    try:
        print("[设备检查] 正在AP直连，读取原装ToF及底盘/云台反馈……", flush=True)
        capabilities = connect_checked(io, config, wait_for_measurement=True)
        # 只接收从真实回调确认的原装ToF通道；不把未知距离/标定标志写成有效。
        config = io.effective_config
        if not capabilities.has_gimbal:
            raise RuntimeError("UNSUPPORTED: 本接口需要有实测反馈的云台")
        run_id = uuid.uuid4().hex
        media.start(io.camera, run_id)
        device_report = check_devices(io, media, config, wait_for_tof=True, preview=True)
        # 自动通道可能在相机开启后的等待期才确认；必须读取最终实际配置。
        config = io.effective_config
        media.log_event({"event": "startup_devices_verified", "devices": device_report})
        # 【不可调序】全部检查通过后才创建任务调度器，检查期间不巡线/瞄准。
        controller = Controller(config, io, media, run_id=run_id)
        print("[设备检查] 通过，开始任务。Ctrl+C停车。", flush=True)
        period = 1/config.control_hz
        while controller.state not in {"ERROR", "FINISHED"}:
            tick_at = time.monotonic()
            controller.tick(controller.build_observation())
            time.sleep(max(0, period-(time.monotonic()-tick_at)))
        return controller.report()
    except KeyboardInterrupt:
        if controller:
            controller.error("USER_STOP")
            return controller.report()
        raise
    except Exception as exc:
        if controller is not None:
            controller.error("EXCEPTION_" + type(exc).__name__)
        raise
    finally:
        # 【不可删/不可调序】无论初始化、识别、保存或SDK哪一步异常，都执行清理。
        try:
            io.stop_all()
        finally:
            try:
                media.close()
            finally:
                io.close()


def main(argv=None):
    import json
    parser = argparse.ArgumentParser(description="06队 RoboMaster EP 全任务总控")
    parser.add_argument("--config")
    # 【可改：启动便利性】无模式参数时等同直接运行全套；任务算法不在这里修改。
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write-config", metavar="PATH")
    modes.add_argument("--check", action="store_true", help="只校验配置，不连接机器人")
    modes.add_argument("--robot", action="store_true", help="连接实车并自动执行")
    modes.add_argument("--demo", action="store_true", help="离线合成流程演示")
    args = parser.parse_args(argv)
    if not any((args.write_config, args.check, args.robot, args.demo)):
        # 【不可删除】固定相对路径基准，编辑器从其他目录启动也能找到同一套素材。
        source_dir = Path(__file__).resolve().parent
        config_path = (Path(args.config).resolve() if args.config
                       else source_dir / "course.json")
        os.chdir(str(source_dir))
        args.config = str(config_path)
        args.robot = True
        print("全套直接运行入口；Python：", sys.executable, flush=True)
        print("读取配置：", config_path, flush=True)
        try:
            # 【不可改为覆盖写入】保留组员已经填好的参数，不自动确认任何标定项。
            with config_path.open("x", encoding="utf-8") as handle:
                json.dump(dataclasses.asdict(Config()), handle, ensure_ascii=False, indent=2)
        except FileExistsError:
            pass
        else:
            print("已生成原装EP默认配置，继续启动；原装ToF将通过真实回调确认。")
        print("将自动检查摄像头、底盘、云台和原装ToF；通过后开始任务。Ctrl+C停车。", flush=True)
    if args.write_config:
        write_example(args.write_config)
        print("已生成配置，请按现场数据填写：", args.write_config)
        return 0
    config = load_config(args.config)
    if args.check:
        preflight(config)
        print("软件配置检查通过。未连接机器人；实际运行时还会自动检查设备。")
        return 0
    if args.demo:
        from demo import run_demo
        report = run_demo(config)
    else:
        print("原装EP / AP直连；标签后端：", config.marker_verifier, flush=True)
        if not config.finish_rule_confirmed:
            print("终点规则尚未确认：不自动宣称到达正式终点；Ctrl+C可结束本次实测。", flush=True)
        report = run_robot(config)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["state"] == "FINISHED" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        print("运行终止：", exc)
        raise SystemExit(2)
    finally:
        # 直接打开 .py 时保留结果；带参数命令/测试/重定向输入不等待。
        if len(sys.argv) == 1 and sys.stdin is not None and sys.stdin.isatty():
            try:
                input("程序已结束，按回车关闭……")
            except (EOFError, KeyboardInterrupt):
                pass
