"""你的任务之一：图像采集（原接口文档成员8的MediaService）。

本文件提供单一视频入口，保留原有证据异步保存、UTC日志和离线回放。
你同时负责traffic_light.py中的红灯检测/停车等待；两个模块仍经总控交接。
【你可优化：采集】_reader_loop的读流处理；publish_frame/latest的帧缓存实现。
必须保留唯一读流、非阻塞latest、真实接收时间、递增帧号、原尺寸BGR只读帧。
【不可改】公共方法签名、指定帧副本、MarkerProof校验、幂等回执、SAVED语义。
【共享保存功能】绘图样式、输出压缩参数、录像输入适配可协同优化，保留完整视野。
标签组仍负责识别ID、瞄准和发出截图请求；采集模块不接管标签任务。
【其他成员可用】latest/submit/poll/log_event；不得再建立第二个视频读流。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import queue
import re
import threading
import time
from datetime import datetime, timezone

from contracts import EvidenceReceipt, EvidenceRequest, Frame


KINDS = frozenset({"marker", "red_stop", "green_go", "obstacle_pass",
                   "broken_line_recovered", "branch_pass"})


def _safe_component(value):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(value))[:100] or "unnamed"


def _image_copy(image):
    import numpy as np
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("FRAME_MUST_BE_UINT8")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError("FRAME_MUST_BE_BGR")
    # 底层使用不可变bytes；仅 setflags(write=False) 仍能被调用方恢复可写。
    return np.frombuffer(image.tobytes(order="C"), dtype=np.uint8).reshape(image.shape)


class MediaService:
    def __init__(self, config, output_dir=None, *, clock=time.monotonic, cv2_module=None):
        self.config = config
        self.output_dir = Path(output_dir if output_dir is not None else config.output_dir)
        self._clock = clock
        self._cv2_module = cv2_module
        self._lock = threading.RLock()
        self._latest = None
        self._last_frame_id = -1
        self._receipts = {}
        self._queue = queue.Queue(maxsize=32)
        self._capture_stop = threading.Event()
        self._writer_stop = threading.Event()
        self._reader = None
        self._writer = None
        self._camera = None
        self._stream_started = False
        self._run_id = None
        self._run_dir = None
        self._started_at = None
        self._active = False
        self._closed = False
        self.fault = None

    def _cv2(self):
        if self._cv2_module is None:
            import cv2
            self._cv2_module = cv2
        return self._cv2_module

    def _check_start(self, run_id):
        if self._active or self._closed:
            raise RuntimeError("MEDIA_ALREADY_STARTED_OR_CLOSED")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("BAD_RUN_ID")

    def start(self, camera, run_id: str) -> None:
        self._check_start(run_id)
        self._run_id = run_id
        self._run_dir = self.output_dir / _safe_component(run_id)
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._started_at = self._clock()
        self._active = True
        self._writer = threading.Thread(target=self._writer_loop, name="evidence-writer", daemon=True)
        self._writer.start()
        self._camera = camera
        try:
            if camera is not None:
                # 即使start部分成功后返回False/抛错，close仍尝试关闭视频资源。
                self._stream_started = True
                if camera.start_video_stream(display=False) is not True:
                    raise RuntimeError("VIDEO_START_FAILED")
                self._reader = threading.Thread(target=self._reader_loop, name="single-video-reader", daemon=True)
                self._reader.start()
            self.log_event({"event": "media_started"})
        except Exception:
            self.close()
            raise

    def _reader_loop(self):
        # 【你的采集优化区】后台读取最新图，不能在此运行红灯算法或写运动指令。
        # 各识别模块由主控使用同一份Frame，避免采集线程被算法阻塞。
        while not self._capture_stop.is_set():
            try:
                # 【不可复制到其他文件】整个程序唯一 read_cv2_image 调用点。
                image = self._camera.read_cv2_image(strategy="newest", timeout=0.2)
                # 【采集优化】关闭可能发生在阻塞读流期间；晚到帧不能再更新缓存。
                if self._capture_stop.is_set():
                    return
                if image is None:
                    # 【可调】仅空读退避10ms；Event等待可被close立即唤醒。
                    # 【不可改】有效帧不额外等待，空读不刷新旧帧时间或帧号。
                    if self._capture_stop.wait(0.01):
                        return
                    continue
                self.publish_frame(image)
            except queue.Empty:
                # 某些读流适配器会立即报Empty，短暂退避避免断流时CPU空转。
                # timeout不刷新旧帧时间；主控仍根据max_age触发停车。
                if self._capture_stop.wait(0.01):
                    return
            except Exception as exc:
                if not self._capture_stop.is_set():
                    self.fault = "VIDEO_READ_FAILED:" + str(exc)
                return

    def publish_frame(self, image, received_at=None, frame_id=None) -> Frame:
        """【仅测试/回放适配器可用】真机输入只由唯一读流线程调用。

        输入以原始BGR保存；Frame/received_at创建一次后永不更新。
        """
        stamp = self._clock() if received_at is None else float(received_at)
        if not math.isfinite(stamp):
            raise ValueError("BAD_FRAME_TIME")
        owned = _image_copy(image)
        with self._lock:
            if not self._active:
                raise RuntimeError("MEDIA_NOT_STARTED")
            fid = self._last_frame_id + 1 if frame_id is None else frame_id
            if not isinstance(fid, int) or isinstance(fid, bool) or fid <= self._last_frame_id:
                raise ValueError("FRAME_ID_NOT_INCREASING")
            frame = Frame(fid, stamp, owned)
            self._latest = frame
            self._last_frame_id = fid
            return frame

    def latest(self, max_age_s: float):
        # 【不可改语义】只返回缓存中的新鲜Frame；不等待下一帧，也不刷新旧帧时间。
        with self._lock:
            frame = self._latest
        if frame is None or not 0 <= self._clock() - frame.received_at <= max_age_s:
            return None
        return frame

    def _validate(self, req):
        if not isinstance(req.request_id, str) or not req.request_id:
            raise ValueError("BAD_REQUEST_ID")
        if req.run_id != self._run_id:
            raise ValueError("WRONG_RUN_ID")
        if req.kind not in KINDS:
            raise ValueError("BAD_EVIDENCE_KIND")
        if not isinstance(req.frame.frame_id, int) or req.frame.frame_id < 0:
            raise ValueError("BAD_FRAME_ID")
        if not math.isfinite(req.frame.received_at):
            raise ValueError("BAD_FRAME_TIME")
        if req.kind != "marker":
            return
        proof = req.proof
        if proof is None or proof.verified_on_frame is not True:
            raise ValueError("MARKER_NOT_VERIFIED_ON_FRAME")
        if proof.frame_id != req.frame.frame_id:
            raise ValueError("MARKER_FRAME_MISMATCH")
        if (not isinstance(proof.marker_id, int) or isinstance(proof.marker_id, bool)
                or proof.marker_id not in (1, 2, 3, 4, 5)):
            raise ValueError("BAD_MARKER_ID")
        h, w = req.frame.image.shape[:2]
        b = proof.bbox
        if not all(math.isfinite(v) for v in (b.x1, b.y1, b.x2, b.y2)):
            raise ValueError("BAD_MARKER_BOX")
        if not (0 <= b.x1 < b.x2 <= w and 0 <= b.y1 < b.y2 <= h):
            raise ValueError("MARKER_BOX_OUTSIDE_FRAME")
        if b.width <= w * max(0.2, self.config.marker_min_width_ratio):
            raise ValueError("MARKER_TOO_SMALL")
        tolerance = min(0.05, self.config.marker_center_half_ratio)
        if not (abs(b.cx - w / 2) <= tolerance * b.width
                and abs(b.cy - h / 2) <= tolerance * b.height):
            raise ValueError("MARKER_NOT_CENTERED")
        team_id = str(req.metadata.get("team_id", self.config.team_id))
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", team_id):
            raise ValueError("BAD_TEAM_ID")
        if team_id != str(self.config.team_id):
            raise ValueError("TEAM_ID_MISMATCH")
        if req.text != "Team {} detects a marker with ID of {}".format(team_id, proof.marker_id):
            raise ValueError("MARKER_TEXT_MISMATCH")

    def submit(self, req: EvidenceRequest) -> None:
        # 【不可改】同一个ID第一次提交决定语义；重试必须使用新ID。
        with self._lock:
            if req.request_id in self._receipts:
                return
            if not self._active:
                self._receipts[req.request_id] = EvidenceReceipt(req.request_id, "FAILED", None, "MEDIA_NOT_STARTED")
                return
            try:
                # 马上复制，而不是后台稍后复制，避免调用方在队列等待期间修改。
                owned_frame = Frame(req.frame.frame_id, req.frame.received_at, _image_copy(req.frame.image))
                owned = EvidenceRequest(req.request_id, req.run_id, req.kind, owned_frame,
                                        copy.deepcopy(req.proof), req.text, copy.deepcopy(dict(req.metadata)))
                self._validate(owned)
                self._receipts[req.request_id] = EvidenceReceipt(req.request_id, "PENDING", None, None)
                self._queue.put_nowait(("evidence", owned))
            except Exception as exc:
                self._receipts[req.request_id] = EvidenceReceipt(req.request_id, "FAILED", None, str(exc))

    def poll(self, request_id: str) -> EvidenceReceipt:
        with self._lock:
            return self._receipts.get(request_id, EvidenceReceipt(request_id, "FAILED", None, "UNKNOWN_REQUEST"))

    def log_event(self, event: dict) -> None:
        if not self._active:
            return
        payload = copy.deepcopy(dict(event))
        # 所有事件保留单调时间和UTC。任务提供的now可保留在metadata，不覆盖服务时间。
        payload["logged_at"] = self._clock()
        payload["relative_s"] = payload["logged_at"] - self._started_at
        payload["utc"] = datetime.now(timezone.utc).isoformat()
        payload["run_id"] = self._run_id
        try:
            self._queue.put_nowait(("event", payload))
        except queue.Full:
            self.fault = "MEDIA_QUEUE_FULL"

    def _write_event(self, event):
        with (self._run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            stream.flush()

    def _save(self, req):
        cv2 = self._cv2()
        image = req.frame.image.copy()
        marker_id = "none"
        h, w = image.shape[:2]
        if req.kind == "marker":
            b = req.proof.bbox
            marker_id = str(req.proof.marker_id)
            cv2.rectangle(image, (int(math.floor(b.x1)), int(math.floor(b.y1))),
                          (min(w - 1, int(math.ceil(b.x2)) - 1), min(h - 1, int(math.ceil(b.y2)) - 1)),
                          (0, 255, 0), 2)
        text = req.text or req.kind
        # 【可改样式】文字完整放入画面，不裁切、不缩放原始视野。
        scale = min(0.8, max(0.15, (w - 8) / max(1, len(text) * 20)))
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        while tw > w - 4 and scale > 0.05:
            scale *= 0.9
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x = max(0, (w - tw) // 2)
        y = max(th, min(h - 1 - baseline, h // 2 if req.kind == "marker" else th + 8))
        cv2.rectangle(image, (max(0, x-3), max(0, y-th-3)),
                      (min(w-1, x+tw+3), min(h-1, y+baseline+3)), (25, 25, 25), -1)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        token = hashlib.sha256(req.request_id.encode("utf-8")).hexdigest()[:16]
        filename = "{}_{}_id{}_frame{}_{}.png".format(_safe_component(req.run_id), req.kind,
                                                       marker_id, req.frame.frame_id, token)
        path = self._run_dir / filename
        if path.exists():
            raise RuntimeError("EVIDENCE_FILE_ALREADY_EXISTS")
        # 【不可改】只有真实 imwrite 成功后才能返回SAVED，不能先登记完成ID。
        if cv2.imwrite(str(path), image) is not True:
            raise RuntimeError("IMWRITE_FAILED")
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError("IMAGE_NOT_ON_DISK")
        self._write_event({"event": "evidence_saved", "request_id": req.request_id,
            "run_id": req.run_id, "kind": req.kind, "frame_id": req.frame.frame_id,
            "frame_received_at": req.frame.received_at,
            "logged_at": self._clock(), "relative_s": self._clock() - self._started_at,
            "utc": datetime.now(timezone.utc).isoformat(), "image_path": str(path.resolve()),
            "marker_id": req.proof.marker_id if req.proof else None, "metadata": req.metadata})
        return str(path.resolve())

    def _writer_loop(self):
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._writer_stop.is_set():
                    return
                continue
            try:
                if item is None:
                    return
                kind, payload = item
                if kind == "event":
                    try:
                        self._write_event(payload)
                    except Exception as exc:
                        self.fault = "EVENT_LOG_FAILED:" + str(exc)
                    continue
                try:
                    image_path = self._save(payload)
                    receipt = EvidenceReceipt(payload.request_id, "SAVED", image_path, None)
                except Exception as exc:
                    receipt = EvidenceReceipt(payload.request_id, "FAILED", None, str(exc))
                    try:
                        self._write_event({"event": "evidence_failed", "request_id": payload.request_id,
                            "run_id": self._run_id, "error": str(exc), "logged_at": self._clock(),
                            "utc": datetime.now(timezone.utc).isoformat()})
                    except Exception:
                        pass
                with self._lock:
                    # close若因写盘阻塞已宣告失败，旧后台结果不可复活为SAVED。
                    previous = self._receipts.get(payload.request_id)
                    if previous is not None and previous.status == "PENDING":
                        self._receipts[payload.request_id] = receipt
            finally:
                self._queue.task_done()

    def close(self) -> None:
        if self._closed:
            return
        self._capture_stop.set()
        if self._stream_started:
            try:
                # SDK关闭失败可能返回False而不抛异常，仍须留下故障并继续清理线程。
                if self._camera.stop_video_stream() is False:
                    self.fault = self.fault or "VIDEO_STOP_FAILED:SDK_RETURNED_FALSE"
            except Exception as exc:
                self.fault = self.fault or "VIDEO_STOP_FAILED:" + str(exc)
            self._stream_started = False
        if self._reader:
            self._reader.join(timeout=1.0)
            if self._reader.is_alive():
                self.fault = self.fault or "VIDEO_THREAD_DID_NOT_STOP"
        self._active = False
        if self._writer:
            # 队列满时也能请求结束；处理完队列即退出，不依赖能塞入终止哨兵。
            self._writer_stop.set()
            self._writer.join(timeout=3.0)
            if self._writer.is_alive():
                self.fault = self.fault or "EVIDENCE_WRITER_DID_NOT_STOP"
        with self._lock:
            for key, value in tuple(self._receipts.items()):
                if value.status == "PENDING":
                    self._receipts[key] = EvidenceReceipt(key, "FAILED", None, "SERVICE_CLOSED")
            self._closed = True


class ReplayMediaService(MediaService):
    """【可扩展输入适配】JSON: {frames:[{t:秒,image:相对路径,frame_id:整数}],
    events:[{t:秒,event:...}]}。t相对原录像起点；保持时间比例1:1，不补造反馈。

    latest仍是非阻塞接口；读本地磁盘发生在start，之后只按时钟发布预加载帧。
    poll_events返回刚到时刻的事件一次，事件内容保留原字段；不自动重放运动。
    """
    def __init__(self, config, manifest_path, output_dir=None, *, clock=time.monotonic, cv2_module=None):
        super().__init__(config, output_dir, clock=clock, cv2_module=cv2_module)
        self.manifest_path = Path(manifest_path)
        self._frames = []
        self._events = []
        self._frame_index = 0
        self._event_index = 0
        self._replay_origin = None

    def start(self, camera, run_id: str) -> None:
        if camera is not None:
            raise ValueError("REPLAY_CAMERA_MUST_BE_NONE")
        self._check_start(run_id)
        data = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        # 清单可能在中途校验失败。先在局部构建完整时间线，避免重试时混入旧帧。
        frames = []
        previous_t, previous_id = -1.0, -1
        for i, item in enumerate(data.get("frames", [])):
            t, fid = float(item["t"]), item.get("frame_id", i)
            if not math.isfinite(t) or t < 0 or t < previous_t or type(fid) is not int or fid <= previous_id:
                raise ValueError("BAD_REPLAY_FRAME_ORDER")
            image = self._cv2().imread(str(self.manifest_path.parent / item["image"]))
            frames.append((t, fid, _image_copy(image)))
            previous_t, previous_id = t, fid
        if not frames:
            raise ValueError("REPLAY_HAS_NO_FRAMES")
        events = []
        previous_t = -1.0
        for item in data.get("events", []):
            t = float(item["t"])
            if not math.isfinite(t) or t < 0 or t < previous_t:
                raise ValueError("BAD_REPLAY_EVENT_ORDER")
            events.append((t, item))
            previous_t = t
        self._frames, self._events = frames, events
        self._replay_origin = self._clock()
        super().start(None, run_id)

    def _advance(self):
        elapsed = self._clock() - self._replay_origin
        while self._frame_index < len(self._frames) and self._frames[self._frame_index][0] <= elapsed:
            t, fid, image = self._frames[self._frame_index]
            # 【不可改】received_at=起点+t，不是每次latest时刻。EOF后旧帧会正常过期。
            self.publish_frame(image, received_at=self._replay_origin + t, frame_id=fid)
            self._frame_index += 1

    def latest(self, max_age_s):
        if self._active:
            self._advance()
        return super().latest(max_age_s)

    def poll_events(self):
        result = []
        elapsed = self._clock() - self._replay_origin
        while self._event_index < len(self._events) and self._events[self._event_index][0] <= elapsed:
            result.append(copy.deepcopy(self._events[self._event_index][1]))
            self._event_index += 1
        return tuple(result)

    @property
    def ended(self):
        return (self._frame_index >= len(self._frames) and self._event_index >= len(self._events))
