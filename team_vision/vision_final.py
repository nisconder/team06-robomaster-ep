# -*- coding: utf-8 -*-
"""RoboMaster 小车视觉主程序：7x7 标签识别 + 标签处理（就近 -> 瞄准 -> 拍照）。

识别算法都在 vision_core.py；本文件只管小车硬件（相机 / 云台 / 底盘 / 拍照）与命令行入口。

【集成边界，不可删】这是组员独立实测程序，会独占连接、相机、底盘和云台。
全套 main.py 只使用 vision_core 的识别算法，禁止同时运行本文件的 robot_demo /
handle_marker；总控必须继续逐帧检查突发红灯，由 MediaService 唯一采集图像。

用法：
  python vision_final.py [--camera pc|robot]   # 不带参数时直接连接小车
  python vision_final.py --camera robot        # 小车：识别 + 就近处理 ID 1~5（停车->瞄准->拍照）
  python vision_final.py --webcam 0            # 电脑摄像头实时识别（只识别）
  python vision_final.py 图片.png              # 单图识别
  python vision_final.py --selftest            # 合成标签自测
  python vision_final.py --register 图.png --label 3
  python vision_final.py --register-dir 模板图目录
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np

# RoboMaster SDK 原生库加载修复（libmedia_codec 依赖 FFmpeg DLL）
_dll = os.path.join(os.environ.get("APPDATA", ""), "Python", "lib", "site-packages")
if os.path.isdir(_dll):
    try:
        os.add_dll_directory(_dll)
    except (AttributeError, OSError):
        pass

# 包导入供离线检查；直接运行 .py 时仍可从同目录导入。只在 open() 时加载 SDK。
if __package__:
    from .vision_core import (
        MATCH_THRESHOLD, TEMPLATE_DIR, clamp, imread_u, imwrite_u,
        load_templates, recognize_all, recognize_frame,
        register_dir, register_template, selftest, show_grid, webcam_demo,
    )
else:
    from vision_core import (
        MATCH_THRESHOLD, TEMPLATE_DIR, clamp, imread_u, imwrite_u,
        load_templates, recognize_all, recognize_frame,
        register_dir, register_template, selftest, show_grid, webcam_demo,
    )

# 让 Windows 控制台正确显示中文
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---- 云台跟随标靶 ----
GIMBAL_TRACK_ENABLED = True
GIMBAL_PITCH_DEG = -20.0        # 初始俯角（朝下看地面标签）
GIMBAL_YAW_KP = 250.0           # 横向偏差 -> yaw 角速度增益（deg/s / 归一化偏差）
GIMBAL_YAW_MAX_SPEED = 90.0     # yaw 最大角速度（deg/s）
GIMBAL_YAW_DEADBAND = 0.03      # 横向死区（归一化，≈画面宽 3%）
GIMBAL_YAW_SIGN = 1.0           # 转向方向反了改成 -1.0
GIMBAL_PITCH_KP = 80.0          # 纵向偏差 -> pitch 角速度增益
GIMBAL_PITCH_MAX_SPEED = 40.0   # pitch 最大角速度（deg/s）
GIMBAL_PITCH_DEADBAND = 0.05    # 纵向死区（归一化）
GIMBAL_PITCH_SIGN = 1.0         # 俯仰方向反了改成 -1.0
GIMBAL_SEARCH_ENABLED = False   # 丢失标签后小幅度左右扫找（S5：关闭，避免多目标时来回甩动画面）
GIMBAL_SEARCH_DELAY = 0.6       # 丢失多久后开始扫找（秒）
GIMBAL_SEARCH_SPEED = 25.0      # 扫找角速度（deg/s）
GIMBAL_SEARCH_HALF_PERIOD = 0.6 # 左右各扫多久（秒）

# ---- 标签处理（就近识别 / 瞄准 / 拍照）----
MARKER_IDS = {1, 2, 3, 4, 5}   # 只处理这些 ID，其他忽略
AREA_NEAR_TOLERANCE = 0.05     # 面积差 <5% 视为距离相近，改用画面更靠下者
AIM_TOLERANCE = 20             # 【可调小】像素容差上限；还必须满足标签宽/高的 5%
MARKER_MIN_WIDTH_RATIO = 0.2   # 【不可放宽】标签宽度必须严格大于画面宽度 1/5
MARKER_CENTER_HALF_RATIO = .05 # 【不可放宽】中心 1/10 区域的半宽/半高
AIM_TIMEOUT = 2.0              # 瞄准超时（秒）
AIM_KP = 0.3                   # P 控制增益：像素偏差 -> 云台角速度 (deg/s)
AIM_MIN_SPEED = 8.0            # 角速度下限：保证大偏差也能在超时内收敛
AIM_MAX_SPEED = 60.0           # 云台角速度限幅 (deg/s)
AIM_YAW_SIGN = 1.0             # 偏航方向；越瞄越偏改成 -1.0
AIM_PITCH_SIGN = -1.0          # 俯仰方向；标签在画面下方时应低头，故默认 -1.0
AIM_LOOP_DELAY = 0.05          # 每次云台调整后的间隔（秒）
AIM_LOST_FRAMES = 8            # S2：连续多少帧没检出才判定丢失（容忍偶发漏检）

# ---- S4 目标锁定：选中后一段时间内只认它，不因面积变化切换 ----
TARGET_LOCK_SECONDS = 5.0      # 锁定持续时间（秒）
TARGET_LOCK_LOST_SECONDS = 1.5 # 锁定目标连续多久没检出 -> 视为离开画面，提前解锁
MARKER_PHOTO_DIR = os.path.join(  # 所有照片统一存这个文件夹（文件名 marker_<ID>.jpg）
    os.path.dirname(os.path.abspath(__file__)), "marker_photos")


class RobotCamera:
    """RoboMaster EP 相机取帧。"""

    def __init__(self):
        self.ep = None

    def open(self, conn_type: str = "ap", resolution: str = "360p") -> bool:
        from robomaster import robot

        self.ep = robot.Robot()
        try:
            ok = self.ep.initialize(conn_type=conn_type)
        except Exception as exc:
            print("机器人连接失败：%s" % exc)
            print("请确认电脑已连接小车 WiFi 热点，再重试。")
            return False
        if not ok:
            print("机器人连接失败（initialize 返回 False），请检查热点连接。")
            return False
        try:
            self.ep.set_robot_mode("chassis_lead")
        except Exception:
            pass
        try:
            self.ep.camera.start_video_stream(display=False, resolution=resolution)
        except Exception:
            try:
                self.ep.camera.start_video_stream(display=False)
            except Exception as exc:
                print("视频流启动失败：%s" % exc)
                return False
        for _ in range(30):                      # 等首帧
            if self.read() is not None:
                break
        return True

    def read(self) -> Optional[np.ndarray]:
        try:
            return self.ep.camera.read_cv2_image(timeout=0.3, strategy="newest")
        except Exception:
            return None

    def close(self) -> None:
        for stop in (self.ep.camera.stop_video_stream, self.ep.close):
            try:
                stop()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 标签处理：就近识别 -> 停车 -> 瞄准 -> 拍照 -> 打印 -> 记录 -> 恢复云台
# ---------------------------------------------------------------------------
detected_ids: set[int] = set()   # 已处理过的标签 ID，后续帧不再处理


def marker_geometry(marker: Optional[dict], frame: Optional[np.ndarray]) -> Optional[tuple]:
    """【不可放宽】以当前原帧复核 ID、置信度、完整框及严格的 1/5 宽度门槛。"""
    if marker is None or frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    try:
        if marker["id"] not in MARKER_IDS or not np.isfinite(marker["score"]) or marker["score"] < MATCH_THRESHOLD:
            return None
        corners = np.asarray(marker["corners"], dtype=float)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            return None
        x0, y0 = corners.min(axis=0)
        x1, y1 = corners.max(axis=0)
        height, width = frame.shape[:2]
        bw, bh = x1 - x0, y1 - y0
        if not (0 <= x0 < x1 < width and 0 <= y0 < y1 < height
                and bw > width * max(.2, MARKER_MIN_WIDTH_RATIO)):
            return None
        return (float((x0 + x1) / 2), float((y0 + y1) / 2), float(bw), float(bh))
    except (KeyError, TypeError, ValueError):
        return None


def marker_aligned(marker: Optional[dict], frame: Optional[np.ndarray],
                   tolerance: float = AIM_TOLERANCE) -> bool:
    """【不可放宽】只有当前原帧的标签框中心落在中央 1/10 区域内才允许拍照。"""
    geometry = marker_geometry(marker, frame)
    if geometry is None or not np.isfinite(tolerance) or tolerance <= 0:
        return False
    cx, cy, bw, bh = geometry
    ratio = min(.05, MARKER_CENTER_HALF_RATIO)
    return (abs(cx - frame.shape[1] / 2) <= min(tolerance, ratio * bw)
            and abs(cy - frame.shape[0] / 2) <= min(tolerance, ratio * bh))


def select_nearest_marker(detections: list, detected_ids: set,
                          frame: Optional[np.ndarray] = None) -> Optional[dict]:
    """从未处理过的有效标签里选最近的一个。

    距离判据：面积越大越近；面积差 <AREA_NEAR_TOLERANCE 时取画面更靠下（y 更大）者。
    必须传入当前原帧；未传时无法证明宽度门槛，不选择目标。
    """
    candidates = [d for d in detections
                  if marker_geometry(d, frame) is not None
                  and d["id"] not in detected_ids]
    if not candidates:
        return None
    biggest = max(d["area"] for d in candidates)
    near = [d for d in candidates if d["area"] >= biggest * (1.0 - AREA_NEAR_TOLERANCE)]
    return max(near, key=lambda d: d["center"][1])


def select_target(detections: list, detected_ids: set, lock: dict,
                  frame: Optional[np.ndarray] = None) -> Optional[dict]:
    """S4：带锁定的目标选择。

    锁定期间只认锁定的那个 ID（不因面积变化切到别的 marker）；
    目标已拍过 / 锁过期 / 连续一段时间没检出（视为离开画面）才解锁，重新就近选择。
    """
    now = time.monotonic()
    locked = lock.get("id")
    if locked is not None:
        expired = (locked in detected_ids
                   or now > lock.get("until", 0.0)
                   or now - lock.get("seen", now) > TARGET_LOCK_LOST_SECONDS)
        if not expired:
            mine = [d for d in detections
                    if d["id"] == locked and marker_geometry(d, frame) is not None]
            if mine:
                lock["seen"] = now
                return max(mine, key=lambda d: d["score"])
            return None                     # 短暂漏检：保持锁定，本轮不换目标
        lock["id"] = None                   # 解锁

    marker = select_nearest_marker(detections, detected_ids, frame)
    if marker is not None:
        lock.update(id=marker["id"], until=now + TARGET_LOCK_SECONDS, seen=now)
    return marker


def current_target(detections: list, lock: dict,
                   frame: Optional[np.ndarray] = None) -> Optional[dict]:
    """当前关注的目标（用于云台跟随与显示）：锁定期间只认锁定的那个，否则取最近的 1-5。"""
    targets = [d for d in detections
               if marker_geometry(d, frame) is not None]
    if lock.get("id") is not None:
        mine = [d for d in targets if d["id"] == lock["id"]]
        return max(mine, key=lambda d: d["score"], default=None)
    return max(targets, key=lambda d: (d["area"], d["center"][1]), default=None)


def find_marker(frame: np.ndarray, marker_id: int, templates: dict) -> Optional[dict]:
    """在帧里找指定 ID 的标签（取分数最高者）。"""
    matched = [d for d in recognize_all(frame, templates)
               if d["id"] == marker_id and d["score"] >= MATCH_THRESHOLD]
    return max(matched, key=lambda d: d["score"], default=None)


def aim_speed(error_px: float) -> float:
    """P 控制输出：与偏差成正比，带下限（大偏差也保证收敛速度）与限幅。"""
    magnitude = clamp(abs(AIM_KP * error_px), AIM_MIN_SPEED, AIM_MAX_SPEED)
    return magnitude if error_px >= 0 else -magnitude


def draw_crosshair(frame: np.ndarray, colour: tuple = (0, 255, 255)) -> np.ndarray:
    """在画面正中心画十字准心（留出中心空隙，便于判断是否对准）。"""
    out = frame.copy()
    cx, cy = out.shape[1] // 2, out.shape[0] // 2
    for dx, dy in ((1, 0), (0, 1)):
        cv2.line(out, (cx - dx * 26, cy - dy * 26), (cx - dx * 8, cy - dy * 8), colour, 2)
        cv2.line(out, (cx + dx * 8, cy + dy * 8), (cx + dx * 26, cy + dy * 26), colour, 2)
    return out


def overlay_message(frame: np.ndarray, marker: Optional[dict], text: str) -> np.ndarray:
    """在帧上画十字准心 + 目标绿框 + 信息文字（视频显示与拍照都用它）。"""
    out = draw_crosshair(frame)
    if marker is not None:
        pts = marker["corners"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, (0, 255, 0), 3)
    if text:
        cv2.putText(out, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255), 3, cv2.LINE_AA)
    return out


def aim_at_marker(rc: RobotCamera, marker_id: int, timeout: float = AIM_TIMEOUT,
                  tolerance: float = AIM_TOLERANCE,
                  templates: Optional[dict] = None,
                  message: Optional[str] = None) -> bool:
    """P 控制云台把标签中心推到画面中心；对准返回 True，超时或丢失返回 False。

    message 非空时，瞄准过程中把该信息实时画到视频窗口（供截图）。
    """
    try:
        if templates is None:
            templates = load_templates()
        deadline = time.monotonic() + timeout
        missed = 0
        while time.monotonic() < deadline:
            frame = rc.read()
            marker = find_marker(frame, marker_id, templates) if frame is not None else None
            if marker is None:
                # 取帧失败也立即清零，不能沿用上一条云台转速。
                missed += 1
                if not hold_gimbal(rc):
                    return False
                if missed >= AIM_LOST_FRAMES:
                    print("[标签] ID %d 连续 %d 帧未检出，判定丢失" % (marker_id, missed))
                    return False
                time.sleep(AIM_LOOP_DELAY)
                continue
            geometry = marker_geometry(marker, frame)
            if geometry is None:
                return False  # 标签过小或不完整，不瞄准、不拍照。
            missed = 0
            if message is not None:
                cv2.imshow("vision-tag Detect", overlay_message(frame, marker, message))
                cv2.waitKey(1)
            if marker_aligned(marker, frame, tolerance):
                return hold_gimbal(rc)  # 【不可删】对准时立即清零，成功后才允许拍照。
            cx, cy, bw, bh = geometry
            dx = cx - frame.shape[1] / 2.0
            dy = cy - frame.shape[0] / 2.0
            tx = min(tolerance, min(.05, MARKER_CENTER_HALF_RATIO) * bw)
            ty = min(tolerance, min(.05, MARKER_CENTER_HALF_RATIO) * bh)
            # 已进入容差的轴保持 0，避免 aim_speed(0) 的最低转速把它重新推偏。
            yaw_speed = 0.0 if abs(dx) <= tx else AIM_YAW_SIGN * aim_speed(dx)
            pitch_speed = 0.0 if abs(dy) <= ty else AIM_PITCH_SIGN * aim_speed(dy)
            if rc.ep.gimbal.drive_speed(pitch_speed=pitch_speed, yaw_speed=yaw_speed) is False:
                return False
            time.sleep(AIM_LOOP_DELAY)
        print("[标签] ID %d 瞄准超时（%.1f 秒）" % (marker_id, timeout))
        return False
    except Exception as exc:
        print("[标签] 瞄准失败：%s" % exc)
        return False
    finally:
        # 成功、超时、丢失、取帧/识别/SDK 异常、Ctrl+C 都必须清掉残留转速。
        hold_gimbal(rc)


def save_marker_photo(marker_id: int, frame: np.ndarray) -> Optional[str]:
    """保存原图到 marker_<ID>.jpg，返回路径；失败返回 None。"""
    name = "marker_%d.jpg" % marker_id
    path = os.path.join(MARKER_PHOTO_DIR, name) if MARKER_PHOTO_DIR else name
    try:
        if MARKER_PHOTO_DIR:
            os.makedirs(MARKER_PHOTO_DIR, exist_ok=True)
        if not imwrite_u(path, frame):
            print("[标签] 照片写入失败：%s" % path)
            return None
        return path
    except Exception as exc:
        print("[标签] 保存照片失败：%s" % exc)
        return None


def hold_gimbal(rc: RobotCamera) -> bool:
    """S2：停住云台但保持当前位姿（不做 moveto 回中位）。"""
    try:
        return rc.ep.gimbal.drive_speed(pitch_speed=0.0, yaw_speed=0.0) is not False
    except Exception:
        return False


def restore_gimbal(rc: RobotCamera) -> None:
    """云台回到初始俯角、yaw 回中。"""
    try:
        rc.ep.gimbal.drive_speed(pitch_speed=0.0, yaw_speed=0.0)
    except Exception:
        pass
    try:
        rc.ep.gimbal.moveto(pitch=GIMBAL_PITCH_DEG, yaw=0,
                            pitch_speed=90, yaw_speed=90).wait_for_completed(timeout=3)
    except Exception as exc:
        print("[标签] 云台复位失败（忽略）：%s" % exc)


def handle_marker(rc: RobotCamera, marker_id: int, frame: np.ndarray,
                  templates: Optional[dict] = None) -> None:
    """一个目标(1-5)的完整处理：停车 -> 瞄准 -> 拍照 -> 打印 -> 记录 -> 恢复云台。

    message 全程画在视频窗口里（含瞄准过程），并写入保存的照片。
    """
    # frame 只用于入场资格检查；它是瞄准前的旧帧，绝不能兜底当作拍照帧。
    try:
        if templates is None:
            templates = load_templates()
        candidate = find_marker(frame, marker_id, templates) if frame is not None else None
    except Exception as exc:
        print("[标签] 入场识别失败：%s" % exc)
        hold_gimbal(rc)
        return
    if marker_id in detected_ids or marker_geometry(candidate, frame) is None:
        hold_gimbal(rc)
        return
    message = f"team 06 detects a marker with ID {marker_id}"
    try:
        if rc.ep.chassis.drive_wheels(0, 0, 0, 0) is False:  # 1) 立即停车
            raise RuntimeError("SDK 返回停车失败")
    except Exception as exc:
        print("[标签] 停车失败：%s" % exc)
        hold_gimbal(rc)
        return

    try:
        if not aim_at_marker(rc, marker_id, templates=templates, message=message):
            return  # 未对准不记录，保持位姿，下次接着瞄。
        if not hold_gimbal(rc):
            return
        shot = rc.read()  # 3) 只使用本次重新取得的原始彩色图。
        if shot is None:
            print("[标签] 拍照取帧失败，保留 ID %d 等待重试" % marker_id)
            return
        marker = find_marker(shot, marker_id, templates)
        if not marker_aligned(marker, shot):
            print("[标签] 新帧未满足尺寸/居中条件，保留 ID %d 等待重试" % marker_id)
            return
        path = save_marker_photo(marker_id, overlay_message(shot, marker, message))
        if not path:
            return  # 【不可删】真实写入成功后才能去重，否则下轮仍可补拍。
        print("[标签] 照片已保存：%s" % path)
        print(message)                                      # 4) 打印
        detected_ids.add(marker_id)                         # 5) 记录，后续帧跳过
        restore_gimbal(rc)                                  # 6) 恢复云台，回主循环
    except Exception as exc:
        print("[标签] 拍照流程失败：%s" % exc)
    finally:
        hold_gimbal(rc)


# ---------------------------------------------------------------------------
# 小车实时识别 demo
# ---------------------------------------------------------------------------
def track_gimbal(rc: RobotCamera, frame: np.ndarray, best: Optional[dict],
                 state: dict) -> None:
    """原有跟随逻辑：yaw/pitch P 控制 + 丢失后小幅度左右扫找。"""
    if not GIMBAL_TRACK_ENABLED:
        return
    now = time.monotonic()
    yaw_speed = pitch_speed = 0.0
    if best is not None:
        state["lost_since"] = None
        err_x = best["center"][0] / frame.shape[1] - 0.5     # 右为正
        err_y = 0.5 - best["center"][1] / frame.shape[0]     # 上为正
        if abs(err_x) > GIMBAL_YAW_DEADBAND:
            yaw_speed = GIMBAL_YAW_SIGN * clamp(
                GIMBAL_YAW_KP * err_x, -GIMBAL_YAW_MAX_SPEED, GIMBAL_YAW_MAX_SPEED)
        if abs(err_y) > GIMBAL_PITCH_DEADBAND:
            pitch_speed = GIMBAL_PITCH_SIGN * clamp(
                GIMBAL_PITCH_KP * err_y, -GIMBAL_PITCH_MAX_SPEED, GIMBAL_PITCH_MAX_SPEED)
    else:
        if state["lost_since"] is None:
            state["lost_since"] = now
        if GIMBAL_SEARCH_ENABLED and now - state["lost_since"] >= GIMBAL_SEARCH_DELAY:
            if now >= state["sweep_until"]:
                state["sweep_dir"] = -state["sweep_dir"]
                state["sweep_until"] = now + GIMBAL_SEARCH_HALF_PERIOD
            yaw_speed = state["sweep_dir"] * GIMBAL_SEARCH_SPEED
    try:
        rc.ep.gimbal.drive_speed(pitch_speed=pitch_speed, yaw_speed=yaw_speed)
    except Exception:
        pass


def robot_demo(tdir: str = TEMPLATE_DIR, conn_type: str = "ap") -> bool:
    """小车摄像头：云台跟随标签 + 就近标签处理（停车 -> 瞄准 -> 拍照）。

    返回是否成功跑起来（连接失败/无模板返回 False，由调用方决定下一步）。
    """
    templates = load_templates(tdir)
    if not templates:
        print("模板库为空，请先注册模板：")
        print("  python vision_final.py --register 标签图.png --label 3")
        return False
    rc = RobotCamera()
    if not rc.open(conn_type):
        return False
    restore_gimbal(rc)
    print("标签处理已开启：只有 ID %s 会被识别拍照（其他 marker 一律无视），按 q 退出"
          % sorted(MARKER_IDS))
    state = {"lost_since": None, "sweep_dir": 1.0, "sweep_until": 0.0}
    lock = {"id": None, "until": 0.0, "seen": 0.0}      # S4：锁定中的目标
    try:
        while True:
            frame = rc.read()
            if frame is None:
                continue
            detections = recognize_all(frame, templates)

            # 1) 待处理目标（S4 锁定优先）：停车 -> 瞄准 -> 拍照 -> 记录
            marker = select_target(detections, detected_ids, lock, frame)
            if marker is not None:
                handle_marker(rc, marker["id"], frame, templates)
                continue

            # 2) 没有待处理目标：跟随/显示当前关注的目标（锁定期间只认它）
            focus = current_target(detections, lock, frame)
            track_gimbal(rc, frame, focus, state)
            # 无目标/非目标：只留准心，不画框、不显示任何 marker 信息
            text = "%s  %.2f" % (focus["label"], focus["score"]) if focus is not None else ""
            cv2.imshow("vision-tag Detect", overlay_message(frame, focus, text))
            show_grid(focus["matrix"] if focus is not None else None)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        try:
            rc.ep.gimbal.drive_speed(pitch_speed=0.0, yaw_speed=0.0)
        except Exception:
            pass
        rc.close()
        cv2.destroyAllWindows()
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="RoboMaster 7x7 标签识别 + 标签处理（就近/瞄准/拍照）")
    ap.add_argument("image", nargs="?", help="待识别图片路径")
    ap.add_argument("--camera", choices=("pc", "robot"), default=None,
                    help="pc=电脑摄像头（只识别），robot=小车摄像头（含标签处理）")
    ap.add_argument("--webcam", nargs="?", const=0, type=int, default=None,
                    help="电脑摄像头实时识别（可指定索引）")
    ap.add_argument("--robot", action="store_true", help="小车摄像头实时识别 + 标签处理")
    ap.add_argument("--register", help="把图片注册为模板（配合 --label）")
    ap.add_argument("--register-dir", help="批量注册目录内所有图片（标签=文件名）")
    ap.add_argument("--label", help="注册时的标签名，如 3")
    ap.add_argument("--tdir", default=TEMPLATE_DIR, help="模板目录")
    ap.add_argument("--selftest", action="store_true", help="用合成标签自测")
    args = ap.parse_args()

    if args.selftest:
        selftest()
    elif args.camera == "pc" or args.webcam is not None:
        webcam_demo(args.webcam if args.webcam is not None else 0, args.tdir)
    elif args.camera == "robot" or args.robot:
        robot_demo(args.tdir)
    elif args.register_dir:
        register_dir(args.register_dir, args.tdir)
    elif args.register:
        if not args.label:
            print("注册模板需要 --label，例如 --label 3")
            sys.exit(1)
        register_template(args.register, args.label, args.tdir)
    elif args.image:
        templates = load_templates(args.tdir)
        bgr = imread_u(args.image)
        label, score, rot, corners, matrix = recognize_frame(bgr, templates)
        print("识别结果: %s  置信度 %.3f  (rot=%d)" % (label, score, rot))
        annotated = bgr.copy()
        if corners is not None:
            pts = corners.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(annotated, [pts], True, (0, 255, 0), 3)
        out = args.image + "_result.png"
        imwrite_u(out, annotated)
        print("标注图已保存: %s" % out)
    elif not robot_demo(args.tdir):          # 无参数：默认进小车识别+拍照流程
        print()
        print("小车没连上，接下来可以：")
        print("  1) 连上小车 WiFi 热点（名字形如 ROBOMASTER-XXXXXX）后重新运行本程序")
        print("  2) 改用电脑摄像头：  python vision_final.py --webcam 0")
        print("  3) 先离线验证识别：  python vision_final.py 标签图.png")


if __name__ == "__main__":
    main()
