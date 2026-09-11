"""【不可自行修改】接口文档 v1.0 第4–6、13节的公共契约，成员1维护。

业务模块仅接收快照和返回 TaskStep；不得引用机器人、相机或修改运行记录。
冻结 dataclass 防止改字段；image 由媒体层设为只读；mapping 由主控包装为只读。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Mapping, Optional, Tuple, TypeVar, TYPE_CHECKING

if TYPE_CHECKING:
    from config import Config

T = TypeVar("T")


@dataclass(frozen=True)
class Frame:
    frame_id: int
    received_at: float
    image: Any  # ndarray: uint8, H×W×3, BGR, read-only


@dataclass(frozen=True)
class Sample(Generic[T]):
    value: Optional[T]
    received_at: float
    valid: bool


@dataclass(frozen=True)
class Meta:
    source: str
    received_at: float
    frame_id: Optional[int]
    seq: int
    confidence: Optional[float]


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def cy(self):
        return (self.y1 + self.y2) / 2


@dataclass(frozen=True)
class GimbalPose:
    pan_right_deg: float
    tilt_up_deg: float


@dataclass(frozen=True)
class Capabilities:
    has_gimbal: bool
    tof_channels: Tuple[int, ...]
    sdk_line: bool
    sdk_marker: bool


@dataclass(frozen=True)
class Telemetry:
    ranges: Mapping[int, Sample[float]]
    pose: Sample[Tuple[float, float, float]]
    velocity: Sample[Tuple[float, float, float]]
    gimbal: Sample[GimbalPose]


@dataclass(frozen=True)
class LineObs:
    meta: Meta
    visible: bool
    error_x: Optional[float]
    heading_deg: Optional[float]


@dataclass(frozen=True)
class MarkerObs:
    meta: Meta
    marker_id: int
    bbox: BBox


@dataclass(frozen=True)
class LightObs:
    meta: Meta
    track_id: str
    color: str
    bbox: BBox
    round: bool


@dataclass(frozen=True)
class ObstacleObs:
    meta: Meta
    ahead: Optional[bool]
    front_m: Optional[float]
    left_clear: Optional[bool]
    right_clear: Optional[bool]


@dataclass(frozen=True)
class BranchPath:
    path_id: str
    side: str
    aim: Tuple[float, float]
    light_id: Optional[str]
    congested: Optional[bool]


@dataclass(frozen=True)
class BranchObs:
    meta: Meta
    fork_id: str
    visible: bool
    paths: Tuple[BranchPath, ...]


@dataclass(frozen=True)
class Observation:
    frame: Optional[Frame]
    line: LineObs
    markers: Tuple[MarkerObs, ...]
    lights: Tuple[LightObs, ...]
    obstacle: ObstacleObs
    branch: BranchObs
    telemetry: Telemetry
    now: float


@dataclass(frozen=True)
class Motion:
    forward_mps: float
    right_mps: float
    yaw_right_dps: float
    pan_right_dps: float = 0.0
    tilt_up_dps: float = 0.0


ZERO = Motion(0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class MarkerProof:
    marker_id: int
    bbox: BBox
    frame_id: int
    verified_on_frame: bool


@dataclass(frozen=True)
class EvidenceRequest:
    request_id: str
    run_id: str
    kind: str
    frame: Frame
    proof: Optional[MarkerProof]
    text: str
    metadata: dict


@dataclass(frozen=True)
class EvidenceReceipt:
    request_id: str
    status: str
    image_path: Optional[str]
    error: Optional[str]


@dataclass(frozen=True)
class TaskStep:
    status: str
    motion: Motion
    reason: str
    evidence: Optional[EvidenceRequest] = None
    gimbal_owner: str = "HOLD"


@dataclass(frozen=True)
class RunContext:
    run_id: str
    attempt_no: int
    team_id: str
    completed_marker_ids: frozenset[int]
    completed_fork_ids: frozenset[str]
    receipts: Mapping[str, EvidenceReceipt]
    config: "Config"


def fresh(sample, now: float, max_age_s: float) -> bool:
    """【不可改语义】未来时间戳、无效、空值、超龄都不算新鲜。"""
    return (sample is not None and getattr(sample, "valid", True)
            and (not isinstance(sample, Sample) or sample.value is not None)
            and 0 <= now - sample.received_at <= max_age_s)


def meta_key(meta: Meta):
    return meta.source, meta.seq, meta.frame_id


def empty_telemetry() -> Telemetry:
    bad = Sample(None, 0.0, False)
    return Telemetry({}, bad, bad, bad)
