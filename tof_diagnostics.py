"""ToF快照的纯诊断：不访问SDK、不做IO、不猜物理ID或安装方向。

【不可用于放行运动】本报告只解释输入；0、过期及超量程都不代表远处无障碍。
raw使用RobotIO缓存格式：name -> (payload, received_at, seq)。
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral, Real


def _short_repr(value, limit=180):
    try:
        text = repr(value)
    except Exception:
        text = "<unrepresentable {}>".format(type(value).__name__)
    return text if len(text) <= limit else text[:limit-3] + "..."


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError, OverflowError):
        return False


def _json_safe(value, depth=0, seen=None):
    """限制深度/长度，NaN、NumPy数值及复杂对象也能严格JSON序列化。"""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value if len(value) <= 240 else value[:237] + "..."
    if isinstance(value, Integral):
        return int(value) if int(value).bit_length() <= 2048 else _short_repr(value)
    if isinstance(value, Real):
        return float(value) if _finite(value) else _short_repr(value)
    if seen is None:
        seen = set()
    if depth >= 4 or id(value) in seen:
        return _short_repr(value)
    seen.add(id(value))
    try:
        if isinstance(value, Mapping):
            result = {}
            for index, (key, item) in enumerate(value.items()):
                if index >= 12:
                    result["..."] = "truncated"
                    break
                name = key if isinstance(key, str) else _short_repr(key, 80)
                result[name[:120]] = _json_safe(item, depth+1, seen)
            return result
        if isinstance(value, (tuple, list)):
            result = [_json_safe(item, depth+1, seen) for item in value[:12]]
            if len(value) > 12:
                result.append("... truncated")
            return result
        return _short_repr(value)
    except Exception:
        return _short_repr(value)
    finally:
        seen.discard(id(value))


def _age(stamp, now):
    if not _finite(stamp) or not _finite(now):
        return None
    age = float(now)-float(stamp)
    return age if math.isfinite(age) else None


def _sequence(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) and value >= 0 else None


def _entry(value, now):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return {"seq": None, "age_s": None, "status": "MALFORMED"}
    return {"seq": _sequence(value[2]), "age_s": _age(value[1], now),
            "received_at": _json_safe(value[1])}


def _slot(index, value, minimum, maximum, limits_valid):
    meters = None
    # 必须与RobotIO._finite的int/float判断一致；不能在诊断中额外接纳NumPy整型/float32。
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        status, reason = "NON_NUMERIC", "布尔值、非数值或不支持的数值类型（仅接受int/float）"
    elif not _finite(value):
        status, reason = "NON_FINITE", "非有限数值"
    else:
        meters = float(value) * .001
        if value <= 0:
            status, reason = "NON_POSITIVE", "距离不是正数"
        elif value in (65534, 65535):
            # 当前原装传感器量程外的原始字样，不是65米测距，也不等于无障碍/硬件故障。
            # 不允许通过扩大配置max把这两个未确认含义的原值变成有效测量。
            raw_code = int(value)
            meters = None
            status = "ABOVE_MAX"
            reason = "量程外原值{}(0x{:04X})，没有有效测量；含义未确认".format(raw_code, raw_code)
        elif not limits_valid:
            status, reason = "INVALID_LIMITS", "量程配置无效"
        elif meters < minimum:
            status, reason = "BELOW_MIN", "低于量程下限"
        elif meters > maximum:
            status, reason = "ABOVE_MAX", "超过量程上限"
        else:
            status, reason = "VALID", "数值在量程内"
    return {"index": index, "raw_mm": _json_safe(value), "distance_m": meters,
            "status": status, "reason": reason}


def build_tof_diagnostics(config, raw, now, *, reason="", sdk_status=None):
    """返回严格JSON兼容dict；status是诊断分类，绝不声明道路可通行。"""
    minimum = getattr(config, "tof_auto_min_m", None)
    maximum = getattr(config, "tof_auto_max_m", None)
    maximum_age = getattr(config, "range_max_age_s", None)
    limits_valid = (_finite(minimum) and _finite(maximum) and 0 < minimum < maximum
                    and _finite(maximum_age) and maximum_age > 0)
    result = {"status": "NO_CALLBACK", "reason": _json_safe(reason), "callback_count": 0,
              "raw": None, "raw_type": None, "raw_length": None, "age_s": None,
              "slots": [], "feedback": {}, "sdk_status": _json_safe(sdk_status),
              "limits": {"min_m": _json_safe(minimum), "max_m": _json_safe(maximum),
                         "max_age_s": _json_safe(maximum_age)}}
    if not isinstance(raw, Mapping):
        result.update(status="MALFORMED", detail="RAW_CACHE_NOT_MAPPING", raw=_json_safe(raw))
        return result
    for name, entry in raw.items():
        key = name[:120] if isinstance(name, str) else _short_repr(name, 120)
        result["feedback"][key] = _entry(entry, now)
    if "distance" not in raw:
        return result
    entry = raw["distance"]
    if not isinstance(entry, (tuple, list)) or len(entry) != 3:
        result.update(status="MALFORMED", detail="DISTANCE_CACHE_BAD_STRUCTURE",
                      callback_count=None, raw=_json_safe(entry), raw_type=type(entry).__name__)
        return result
    payload, stamp, sequence = entry
    result.update(callback_count=_sequence(sequence), raw=_json_safe(payload),
                  raw_type=type(payload).__name__, age_s=_age(stamp, now))
    try:
        result["raw_length"] = len(payload)
    except Exception:
        pass
    if isinstance(payload, (list, tuple)):
        result["slots"] = [_slot(index, value, minimum, maximum, limits_valid)
                           for index, value in enumerate(payload[:12])]
    if (not isinstance(payload, (list, tuple)) or len(payload) != 4
            or result["callback_count"] is None or result["callback_count"] <= 0
            or result["age_s"] is None or not limits_valid):
        result.update(status="MALFORMED", detail="PAYLOAD_OR_METADATA_OR_LIMITS_INVALID")
    elif not 0 <= result["age_s"] <= maximum_age:
        result["status"] = "STALE"
    else:
        count = sum(slot["status"] == "VALID" for slot in result["slots"])
        result["status"] = ("NO_VALUE_IN_RANGE" if count == 0 else
                            "VALID_VALUE" if count == 1 else "MULTIPLE_CHANNELS")
    return result


def concise_tof_summary(report):
    """给终端的一句中文摘要，保留回调数、原值、年龄和具体分类。"""
    if not isinstance(report, Mapping):
        report = {"status": "MALFORMED", "raw": _json_safe(report)}
    labels = {"NO_CALLBACK": "未收到距离回调", "MALFORMED": "数据结构或元信息异常",
              "STALE": "距离数据过期或时间异常", "NO_VALUE_IN_RANGE": "已收到反馈，但没有有效测量",
              "MULTIPLE_CHANNELS": "多个槽位有有效数值，无法确定唯一通道",
              "VALID_VALUE": "一个槽位的数值有效，尚不代表道路可通行"}
    count = report.get("callback_count")
    age = report.get("age_s")
    age_text = "{:.3f}秒".format(age) if _finite(age) else "未知"
    status = report.get("status", "MALFORMED")
    slots = report.get("slots", [])
    if not isinstance(slots, (list, tuple)):
        slots = []
    details = "、".join("槽位{}{}".format(slot.get("index", "?"), slot.get("reason", "原因未知"))
                       for slot in slots[:12] if isinstance(slot, dict))
    return "ToF回调{}次，raw={}，最近数据年龄{}，{}（{}）{}。".format(
        count if count is not None else "未知", _short_repr(report.get("raw"), 160), age_text,
        status, labels.get(status, "未知诊断分类"), "；" + details if details else "")


def measurement_advice(report):
    """仅给出静止测量核查建议，不把无有效测量转成可行驶状态。"""
    if not isinstance(report, Mapping) or report.get("status") not in {
            "NO_VALUE_IN_RANGE", "VALID_VALUE", "MULTIPLE_CHANNELS"}:
        return ""
    limits = report.get("limits")
    maximum_age = limits.get("max_age_s") if isinstance(limits, Mapping) else None
    age = report.get("age_s")
    if not _finite(age) or not _finite(maximum_age) or not 0 <= age <= maximum_age:
        return ""
    slots = report.get("slots")
    if not isinstance(slots, (list, tuple)):
        return ""
    for slot in slots:
        if (isinstance(slot, Mapping) and slot.get("status") in {"BELOW_MIN", "ABOVE_MAX"}
                and _finite(slot.get("raw_mm")) and slot["raw_mm"] > 0):
            return ("已收到新鲜反馈，但量程外原值不能作为有效测量：保持机器人静止，"
                    "仅运行member_test.py的原地零动作预览，将哑光白纸板放在前向ToF前方0.5–1米，"
                    "观察原始值是否变为量程内数值；核查时不要运行会自动开始任务的main.py。")
    return ""
