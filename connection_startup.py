"""开跑前连接检查与本地诊断；只使用传入的 RobotIO，不启动任务或创建机器人。

【可调整】中文提示、诊断报告展示。
【不可放宽】仅指定的原装 ToF 暂时无有效数据可重连一次；未知不当作有效距离。
没有 GPT 网络也可完成检查，结果保存在本机，恢复网络后再查看。
"""
from __future__ import annotations

import copy
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

from robot_io import RobotIOError
from tof_diagnostics import concise_tof_summary, measurement_advice


_RETRY_REASONS = {"AUTO_TOF_NO_VALID_CHANNEL", "AUTO_TOF_NOT_STABLE"}


def _write_report(directory, filename, report):
    """保存失败只报告文件问题，不覆盖机器人检查结果。"""
    path = directory / filename
    try:
        directory.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, ensure_ascii=False, indent=2, default=repr, allow_nan=False)
        path.write_text(text, encoding="utf-8")
        (directory / "latest.json").write_text(text, encoding="utf-8")
    except Exception as exc:
        print("启动诊断保存失败：%s；%s" % (path, exc))
    else:
        print("启动诊断已保存：%s" % path)


def _retry_allowed(config, reason, diagnostics):
    sdk_status = diagnostics.get("sdk_status") or {}
    return (getattr(config, "hardware_profile", "custom") == "stock_ep"
            and not config.tof_mounts
            and getattr(config, "tof_auto_front", False) is True
            and reason in _RETRY_REASONS
            and sdk_status.get("dispatcher_alive") is not False)


def connect_checked(io, config, *, report_dir=None, sleep=time.sleep, wait_for_measurement=False):
    """返回 io.connect 的实际能力结果；最多两次，第二次只将 ToF 频率改为 10Hz。

    io.connect 的失败路径负责关闭连接。本函数重试前再次发出停车要求。
    不改调用者配置、不放宽量程/稳定性；中断和其他异常原样传播。
    全套入口可等待测量：连接已有真实反馈而距离无效时，保留连接和零动作门禁，
    返回后由设备检查启动相机并持续确认；不能把 WAITING_TOF 写成检查通过。
    """
    directory = (Path(report_dir) if report_dir is not None
                 else Path(config.output_dir) / "startup_diagnostics").resolve()
    now = datetime.now(timezone.utc)
    filename = now.strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:12] + ".json"
    report = {"kind": "robot_connection_startup", "created_at": now.isoformat(),
              "status": "RUNNING", "attempts": []}
    current_config = config
    for attempt in (1, 2):
        try:
            capabilities = (io.connect_for_task(current_config) if wait_for_measurement
                            else io.connect(current_config))
        except RobotIOError as exc:
            diagnostics = copy.deepcopy(getattr(io, "connection_diagnostics", {}))
            reason = str(exc)
            report["attempts"].append({"attempt": attempt,
                "tof_frequency_hz": getattr(current_config, "tof_frequency_hz", 20),
                "status": "FAILED", "reason": reason, "diagnostics": diagnostics})
            report["status"] = "FAILED"
            _write_report(directory, filename, report)
            summary = concise_tof_summary(diagnostics)
            print("机器人连接检查未通过：%s%s" % (reason, "；" + summary if summary else ""))
            if reason == "TOF_NO_VALID_MEASUREMENT":
                print("ToF通信有反馈，但当前没有有效距离；不再重复更换订阅频率。", flush=True)
                advice = measurement_advice(diagnostics)
                if advice:
                    print(advice, flush=True)
            if attempt == 1 and _retry_allowed(config, reason, diagnostics):
                io.stop_all()
                print("原装 ToF 尚未得到稳定有效反馈，保持停车，改用 10Hz 自动重连一次。")
                sleep(.25)
                current_config = replace(config, tof_frequency_hz=10)
                continue
            raise
        else:
            diagnostics = copy.deepcopy(getattr(io, "connection_diagnostics", {}))
            pending = bool(getattr(io, "awaiting_tof_measurement", False))
            status = "WAITING_TOF" if pending else "PASSED"
            report["attempts"].append({"attempt": attempt,
                "tof_frequency_hz": getattr(current_config, "tof_frequency_hz", 20),
                "status": status, "reason": diagnostics.get("reason"), "diagnostics": diagnostics})
            report["status"] = status
            _write_report(directory, filename, report)
            if pending:
                print("机器人已连接，ToF有反馈但暂无有效距离；开启相机，保持停车等待测量。", flush=True)
            return capabilities
