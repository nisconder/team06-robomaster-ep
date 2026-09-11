"""集中配置。【可改】现场标定值；【不可自行改】字段名称、单位、加载校验语义。

这里只是低速起始参数，不是实机验证结论。实车使用 course.json 覆盖；
默认原装EP、AP直连、随源码附带的S1模板；ToF通道由真实反馈自动确认。
现场阈值可优化，未知终点规则不冒充已确认；无需预先填写赛道布局。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Config:
    # 【可改：成员1】运行与真机接入参数。禁止绕过 preflight 伪称已校准。
    team_id: str = "06"
    attempt_no: int = 1
    conn_type: str = "ap"  # 用户已确认：全部Wi-Fi直连，无需路由器sta模式。
    output_dir: str = "runs"
    hardware_profile: str = "stock_ep"  # 原装EP；custom才要求自定义装配轴验证。
    axes_verified: bool = False
    course_calibrated: bool = False
    capability_timeout_s: float = 5.0
    control_hz: float = 20.0
    command_lease_s: float = 0.3
    run_timeout_s: float = 600.0
    startup_timeout_s: float = 8.0
    uncertainty_timeout_s: float = 12.0
    save_timeout_s: float = 4.0
    evidence_save_retries: int = 1
    max_task_retries: int = 1
    frame_max_age_s: float = 0.3
    vision_max_age_s: float = 0.3
    range_max_age_s: float = 0.3
    telemetry_max_age_s: float = 0.3
    max_forward_mps: float = 0.2
    max_right_mps: float = 0.15
    max_yaw_right_dps: float = 30.0
    max_gimbal_dps: float = 30.0
    sdk_forward_sign: int = 1
    sdk_right_sign: int = 1
    sdk_yaw_sign: int = 1
    sdk_pan_sign: int = 1
    sdk_tilt_sign: int = 1
    odom_y_sign: int = 1
    odom_yaw_sign: int = 1
    gimbal_pose_pan_sign: int = 1
    gimbal_pose_tilt_sign: int = 1
    # 【原装ToF】默认自动确认有效通道；自定义装配才手动登记，不要求加装。
    # SDK distance原值为mm；仅RobotIO按scale转成米。编号不是安装方向。
    tof_mounts: dict = field(default_factory=dict)
    tof_auto_front: bool = True  # 原装前向ToF：从连续真实回调确认唯一有效通道。
    tof_auto_min_m: float = 0.05
    tof_auto_max_m: float = 10.0
    tof_auto_stable_samples: int = 3
    tof_frequency_hz: int = 20  # 首次20Hz；仅启动失败时由连接层有界重试10Hz。

    # 【可改：成员1与2共同标定】相对底盘的云台行驶姿态和真实可达角度。
    drive_pan_right_deg: float = 0.0
    drive_tilt_up_deg: float = -15.0
    gimbal_pose_tolerance_deg: float = 2.0
    pose_stable_frames: int = 3
    gimbal_hold_kp: float = 3.0
    gimbal_pan_min_deg: float = -90.0
    gimbal_pan_max_deg: float = 90.0
    gimbal_tilt_min_deg: float = -25.0
    gimbal_tilt_max_deg: float = 30.0

    # 【可改：成员2】HSV范围可多个，红色通常跨0/180需两段。
    line_source: str = "local"
    line_color: str = "blue"
    line_hsv_ranges: tuple = (((90, 80, 50), (135, 255, 255)),)
    line_roi_top_ratio: float = 0.55
    line_near_row_ratio: float = 0.85
    line_far_row_ratio: float = 0.62
    line_min_area_ratio: float = 0.0008
    line_scan_half_height_ratio: float = 0.02
    line_base_speed_mps: float = 0.12
    line_kp: float = 22.0
    line_kd: float = 2.0
    line_heading_gain: float = 0.35
    line_lost_confirm_s: float = 0.2

    # 【可改：成员3】前探和每次左右搜索均有上界，未知测距不前探。
    line_stable_frames: int = 3
    line_reacquire_error: float = 0.2
    recovery_confirm_s: float = 0.2
    recovery_probe_s: float = 0.6
    recovery_probe_mps: float = 0.06
    recovery_search_leg_s: float = 0.8
    recovery_search_yaw_dps: float = 12.0
    recovery_timeout_s: float = 12.0

    # 【可改：成员4】默认s1_grid在共享采集帧识别；保留template/aruco扩展。
    marker_source: str = "local"
    marker_verifier: str = "s1_grid"
    marker_template_dir: str = ""
    marker_grid_template_dir: str = ""  # 空值使用随源码附带的组员7x7模板。
    marker_grid_min_score: float = 0.85
    marker_aruco_dictionary: str = "DICT_4X4_50"
    marker_template_min_matches: int = 10
    marker_template_min_inlier_ratio: float = 0.65
    marker_template_min_inliers: int = 8
    marker_template_reprojection_px: float = 3.0
    marker_min_width_ratio: float = 0.2  # 【不可放宽】严格大于画面1/5
    marker_center_half_ratio: float = 0.05  # 中心总宽高0.1解释，须向老师核实
    marker_stable_frames: int = 3
    marker_stop_stable_frames: int = 3
    marker_stop_speed_mps: float = 0.015
    marker_stop_yaw_dps: float = 1.0
    marker_kp_pan: float = 25.0
    marker_kp_tilt: float = 25.0
    marker_timeout_s: float = 25.0
    marker_target_lost_s: float = 3.0
    marker_save_retries: int = 1
    marker_save_timeout_s: float = 3.0

    # 【可改：成员5】ROI=(left,top,right,bottom)，均为原图归一化比例。
    traffic_mode: str = "external"  # v1.1：助教随时放入圆形红灯，优先暂停全部动作
    # 【可改：新分工第6项】暂按今年“撤走红灯即恢复”；green保留旧规则。
    external_light_release: str = "red_removed"  # 仅临时灯；固定岔路灯不受此项影响
    red_absent_stable_frames: int = 3  # 【不可绕过】不同有效新帧，重复tick不累计
    red_absent_min_s: float = 0.2  # 连续无红最短时间，按帧时间计算；现场可调
    fixed_light_template_dir: str = ""  # 含manifest.json及固定灯架周边纹理模板
    light_roi: tuple = (0.0, 0.0, 1.0, 1.0)
    current_road_light_roi: Optional[tuple] = None
    light_min_area_px: float = 35.0
    light_min_circularity: float = 0.65
    light_track_max_distance_ratio: float = 0.12
    light_track_ttl_s: float = 1.0
    green_stable_frames: int = 3
    light_red_stable_frames: int = 2
    stop_stable_samples: int = 3
    stop_velocity_mps: float = 0.025
    stop_yaw_dps: float = 2.0
    traffic_timeout_s: float = 90.0
    task_timeout_s: float = 30.0

    # 【可改：成员6】floor ROI必须覆盖实际运动走廊，不能只凭单个前向ToF横移。
    stop_distance_m: float = 0.35
    emergency_distance_m: float = 0.15
    side_clearance_m: float = 0.45
    obstacle_default_side: str = "LEFT"
    obstacle_image_calibrated: bool = False
    obstacle_floor_hsv: Optional[tuple] = None
    obstacle_left_roi: tuple = (0.05, 0.65, 0.30, 0.98)
    obstacle_right_roi: tuple = (0.70, 0.65, 0.95, 0.98)
    obstacle_pass_roi: tuple = (0.25, 0.55, 0.75, 0.85)
    obstacle_floor_clear_ratio: float = 0.9
    obstacle_shift_m: float = 0.45
    obstacle_pass_m: float = 0.7
    obstacle_clear_stable_frames: int = 3
    obstacle_mps: float = 0.1
    obstacle_pose_drift_deg: float = 8.0
    obstacle_timeout_s: float = 30.0

    # 【可改：成员7】auto看当前观测类型，绝不使用固定“第几个岔路”。
    branch_mode: str = "auto"
    branch_layout_calibrated: bool = False
    branch_scan_y_near: float = 0.85
    branch_scan_y_far: float = 0.58
    branch_min_separation_ratio: float = 0.18
    branch_min_pixels: int = 8
    branch_light_assoc_max_ratio: float = 0.28
    branch_roi_halfwidth_ratio: float = 0.12
    branch_congestion_hsv: Optional[tuple] = None
    branch_congestion_clear_ratio: float = 0.015
    branch_congestion_blocked_ratio: float = 0.08
    branch_congestion_calibrated: bool = False
    branch_forward_mps: float = 0.1
    branch_yaw_kp: float = 20.0
    branch_commit_distance_m: float = 0.5
    branch_timeout_s: float = 20.0
    branch_lost_timeout_s: float = 2.0
    branch_entry_line_max_jump: float = 0.28
    branch_clear_frames: int = 3

    # 【现场确认】用户说终点可能黄线，所以默认检测黄线但禁止据此擅自结束。
    finish_mode: str = "yellow_line"
    finish_marker_id: Optional[int] = None
    finish_rule_confirmed: bool = False
    finish_min_width_ratio: float = 0.15
    finish_stable_frames: int = 3
    finish_yellow_hsv: tuple = (((18, 100, 90), (38, 255, 255)),)
    finish_roi: tuple = (0.05, 0.65, 0.95, 0.95)
    finish_yellow_min_span_ratio: float = 0.65
    finish_yellow_min_fill_ratio: float = 0.45
    finish_min_run_s: float = 10.0


def load_config(path=None) -> Config:
    """【不可改】不认识的配置键报错，防止组员拼错后悄悄使用默认值。"""
    data = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8-sig"))
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError("未知配置字段: " + ", ".join(sorted(unknown)))
    if "tof_mounts" in data:
        data["tof_mounts"] = {int(k): v for k, v in data["tof_mounts"].items()}
    # 兼容之前由main自动生成的空图片模板占位配置。真实图片路径非空时保留原算法。
    if data.get("marker_verifier") == "template" and not data.get("marker_template_dir"):
        data["marker_verifier"] = "s1_grid"
        data["marker_source"] = "local"
    cfg = Config(**data)
    validate_config(cfg)
    return cfg


def validate_config(c: Config) -> None:
    if c.conn_type != "ap":
        raise ValueError("本组已确认全部Wi-Fi直连：conn_type请使用ap")
    if c.hardware_profile not in {"stock_ep", "custom"}:
        raise ValueError("hardware_profile只允许stock_ep/custom")
    if type(c.tof_frequency_hz) is not int or c.tof_frequency_hz not in {1, 5, 10, 20, 50}:
        raise ValueError("tof_frequency_hz须为SDK支持的1/5/10/20/50")
    if (type(c.tof_auto_front) is not bool or type(c.tof_auto_stable_samples) is not int
            or c.tof_auto_stable_samples < 3 or not 0 < c.tof_auto_min_m < c.tof_auto_max_m):
        raise ValueError("ToF自动确认需要有效量程和至少3个新样本")
    if not 0.60 <= c.marker_grid_min_score <= 1.0:
        raise ValueError("marker_grid_min_score应在0.60至1.0之间")
    for f in fields(c):
        value = getattr(c, f.name)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("非有限配置值: " + f.name)
        if f.name.endswith(("_s", "_hz", "_frames", "_samples")) and isinstance(value, (float, int)) and value <= 0:
            raise ValueError("配置必须大于0: " + f.name)
    if c.line_source not in {"local", "sdk"} or c.marker_source not in {"local", "sdk"}:
        raise ValueError("识别source只允许 local/sdk")
    if c.line_source == c.marker_source == "sdk":
        raise ValueError("当前SDK同一视觉推送不能同时由line和marker占用；至少一个选择local")
    if c.traffic_mode not in {"external", "road"}:
        raise ValueError("traffic_mode只允许external/road")
    if c.external_light_release not in {"red_removed", "green"}:
        raise ValueError("external_light_release只允许red_removed/green")
    if (type(c.red_absent_stable_frames) is not int or c.red_absent_stable_frames < 2
            or isinstance(c.red_absent_min_s, bool)
            or not isinstance(c.red_absent_min_s, (int, float)) or c.red_absent_min_s <= 0):
        raise ValueError("撤灯确认至少2个不同新帧，且持续时间必须大于0")
    if c.marker_verifier not in {"template", "aruco", "s1_grid"}:
        raise ValueError("marker_verifier只允许s1_grid/template/aruco")
    if c.branch_mode not in {"auto", "light", "congestion"}:
        raise ValueError("非法branch_mode")
    if not 0 < c.emergency_distance_m < c.stop_distance_m:
        raise ValueError("必须满足 0 < emergency_distance_m < stop_distance_m")
    if c.command_lease_s <= 1 / c.control_hz:
        raise ValueError("指令租期须大于一个控制周期")
    if c.marker_min_width_ratio < 0.2 or not 0 < c.marker_center_half_ratio <= 0.05:
        raise ValueError("不能放宽课件的标记宽度和居中门槛")
    if c.finish_mode not in {"yellow_line", "marker"}:
        raise ValueError("finish_mode只允许yellow_line/marker")
    if c.finish_marker_id in {1, 2, 3, 4, 5}:
        raise ValueError("终点必须采用独立标记，不能与计分目标混淆")
    for f in fields(c):
        value = getattr(c, f.name)
        if f.name.endswith("_sign") and value not in (-1, 1):
            raise ValueError("轴符号只能为±1: " + f.name)
        if f.name.endswith("_roi") and value is not None:
            if len(value) != 4 or not (0 <= value[0] < value[2] <= 1 and 0 <= value[1] < value[3] <= 1):
                raise ValueError("ROI须为归一化(l,t,r,b): " + f.name)
    for channel, mount in c.tof_mounts.items():
        if int(channel) not in range(4) or mount.get("direction") not in {"FRONT", "LEFT", "RIGHT", "BACK"}:
            raise ValueError("ToF通道使用SDK数组0基索引0..3及真实安装方向")
        if mount.get("scale_to_m", 0) <= 0 or not 0 <= mount.get("min_m", -1) < mount.get("max_m", -1):
            raise ValueError("ToF必须填写scale_to_m/min_m/max_m")


def preflight(c: Config) -> None:
    """只校验可执行参数/所选识别器；硬件通过实际连接反馈确认，未知布局现场判断。

    旧course/branch/obstacle_calibrated字段保留以兼容配置，不作为全程开跑门槛。
    """
    validate_config(c)
    missing = []
    if c.hardware_profile == "custom" and not c.axes_verified:
        missing.append("自定义装配的axes_verified")
    if c.team_id == "CHANGE_ME" or not c.team_id.strip():
        missing.append("team_id")
    if c.traffic_mode != "external" and c.current_road_light_roi is None:
        missing.append("current_road_light_roi")
    auto_front = c.hardware_profile == "stock_ep" and c.tof_auto_front and not c.tof_mounts
    if not auto_front and not any(m.get("direction") == "FRONT" for m in c.tof_mounts.values()):
        missing.append("启用原装ToF自动确认，或登记已有FRONT通道")
    if c.finish_mode == "marker" and c.finish_marker_id is None:
        missing.append("finish_marker_id（或由成员1实现经老师确认的其他终点检测）")
    if c.marker_verifier == "template" and not c.marker_template_dir:
        missing.append("marker_template_dir，含1..5的S1真实标签模板")
    if missing:
        raise ValueError("实车配置尚未完整: " + "; ".join(missing))
    # 【不可删除】确认目录有真实可用素材，不能等开车遇到标签才发现模板缺失。
    from marker_task import FrameMarkerVerifier
    verifier = FrameMarkerVerifier(c)
    expected = {1, 2, 3, 4, 5}
    if c.finish_mode == "marker" and c.marker_source == "local":
        expected.add(c.finish_marker_id)
    missing_ids = sorted(i for i in expected if not verifier.available_for(i))
    if missing_ids:
        raise ValueError("缺少可用的原帧标记验证素材，ID: " + str(missing_ids))
    if c.fixed_light_template_dir:
        from fixed_lights import FixedLightRegistry
        if not FixedLightRegistry(c.fixed_light_template_dir).ids:
            raise ValueError("没有可用的固定岔路灯身份模板")


def write_example(path):
    Path(path).write_text(json.dumps(asdict(Config()), ensure_ascii=False, indent=2), encoding="utf-8")
