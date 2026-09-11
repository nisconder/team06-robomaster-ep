# -*- coding: utf-8 -*-
"""RoboMaster 7x7 视觉标签识别核心（纯算法，不依赖小车硬件）。

  1. 灰度二值化找四边形轮廓 + 外圈红色占比校验（红白靶子）
  2. 透视校正到 7x7 网格 -> 每格 0/1 -> 49 位矩阵
  3. 与已注册模板做 4 方向旋转匹配 -> 标签 ID + 置信度

本文件不 import robomaster，可在电脑上单独运行：
  python vision_core.py          （合成标签自测）

用法示例：
  from vision_core import load_templates, recognize_frame
"""
from __future__ import annotations

import glob
import os
import sys
from collections import Counter, deque

import cv2
import numpy as np

# 让 Windows 控制台正确显示中文
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---- 7x7 网格 ----
GRID = 7
CELL = 20
WARP_SIZE = GRID * CELL
MATCH_THRESHOLD = 0.60

# ---- 候选与边框 ----
TAG_MIN_AREA_RATIO = 0.004
TAG_MAX_AREA_RATIO = 0.90
TAG_ASPECT_MAX = 1.3
BORDER_RED_MIN_RATIO = 0.60
BORDER_RING_PX = 40

# ---- 红色检测：亮度归一化 + Lab a 通道 Otsu + HSV 辅助校验 ----
BRIGHTNESS_TARGET = 140.0
BRIGHTNESS_GAIN_MAX = 4.0
RED_H_LOW1, RED_H_HIGH1 = 0, 20
RED_H_LOW2, RED_H_HIGH2 = 160, 180
RED_MIN_S = 40

TEMPLATE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "vision_tag_templates"
)


def imread_u(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("无法读取图片: %s" % path)
    return img

def imwrite_u(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def order_points(pts):
    """把 4 个点排成 (左上, 右上, 右下, 左下)。"""
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]   # 左上
    ordered[2] = pts[np.argmax(s)]   # 右下
    ordered[1] = pts[np.argmin(d)]   # 右上
    ordered[3] = pts[np.argmax(d)]   # 左下
    return ordered

def normalize_brightness(bgr):
    """全局亮度自适应归一化。

    把整图平均亮度（HSV 的 V 通道）拉伸到 BRIGHTNESS_TARGET，
    增益上限 BRIGHTNESS_GAIN_MAX：整体过暗时放大（补偿暗光），
    整体过亮时压缩，使红色区域在暗光下仍能被有效增强。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    mean_v = float(v.mean())
    if mean_v < 1.0:
        return bgr
    gain = min(BRIGHTNESS_TARGET / mean_v, BRIGHTNESS_GAIN_MAX)
    v2 = np.clip(v * gain, 0, 255).astype(np.uint8)
    hsv[:, :, 2] = v2
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def red_mask(bgr):
    """提取红色区域，返回二值掩膜（0/255）。抗明暗变化策略：

      1. normalize_brightness 全局亮度归一化，主动补偿整体过暗/过亮；
      2. Lab a 通道（红-绿对立轴，对亮度不敏感）+ Otsu 全局自动阈值，
         自适应不同亮度的红色区域，不写死亮度下限；
      3. HSV 色相（H<=20 或 H>=160）与饱和度（S>=RED_MIN_S，允许暗红）
         仅作辅助校验。
    """
    norm = normalize_brightness(bgr)
    lab = cv2.cvtColor(norm, cv2.COLOR_BGR2LAB)
    a_ch = lab[:, :, 1]  # a 通道：红为正（高值），绿为负（低值）
    _, otsu = cv2.threshold(a_ch, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    hue_ok = (hsv[:, :, 0] <= RED_H_HIGH1) | (hsv[:, :, 0] >= RED_H_LOW2)
    sat_ok = hsv[:, :, 1] >= RED_MIN_S
    mask = cv2.bitwise_and(otsu, (hue_ok & sat_ok).astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask

def find_tag_quads(gray):
    """返回候选四边形角点列表（每个为 4x2 数组）。

    优先用轮廓逼近得到真实 4 角点；只有顶点略多（5~8）时才退一步用
    最小外接矩形；长宽比收紧到近似正方形，差距太大的直接过滤。
    """
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 5,
    )
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    h, w = gray.shape[:2]
    frame_area = float(h * w)
    quads = []
    for cnt in contours:
        # 【不可删除】裁边轮廓也可能读出高 Dice 分数；必须完整进入原图。
        # 先检查原轮廓，防止 approx/minAreaRect 把被截断的边缘“补全”。
        x, y, cw, ch = cv2.boundingRect(cnt)
        if x <= 0 or y <= 0 or x + cw >= w or y + ch >= h:
            continue
        area = cv2.contourArea(cnt)
        if not (TAG_MIN_AREA_RATIO * frame_area <= area
                <= TAG_MAX_AREA_RATIO * frame_area):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4:
            # 轮廓逼近出来真实 4 角点，直接用
            quad = order_points(approx.reshape(4, 2))
        elif 4 < len(approx) <= 8:
            # 顶点略多：退一步用最小外接矩形
            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            if min(rw, rh) < 12:
                continue
            quad = order_points(cv2.boxPoints(rect))
            # 角点有重复说明矩形退化（如轮廓贴着画面边缘），丢弃
            if len(set(map(tuple, np.round(quad).astype(int).tolist()))) < 4:
                continue
        else:
            continue
        if not valid_tag_quad(quad, gray.shape):
            continue
        # 收紧长宽比：靶子是正方形，差距太大直接过滤
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = quad
        side_a = max(float(np.hypot(x2 - x1, y2 - y1)),
                     float(np.hypot(x4 - x3, y4 - y3)))
        side_b = max(float(np.hypot(x4 - x1, y4 - y1)),
                     float(np.hypot(x3 - x2, y3 - y2)))
        aspect = max(side_a, side_b) / max(min(side_a, side_b), 1e-6)
        if aspect > TAG_ASPECT_MAX:
            continue
        if min(side_a, side_b) < 12:
            continue
        quads.append(quad)
    return quads


def valid_tag_quad(corners, image_shape):
    """完整、凸且不退化的原图四边形；不裁剪坐标、不接受触边候选。"""
    try:
        points = np.asarray(corners, dtype=np.float32)
        h, w = image_shape[:2]
        if points.shape != (4, 2) or not np.isfinite(points).all():
            return False
        if (np.any(points[:, 0] <= 0) or np.any(points[:, 0] >= w - 1)
                or np.any(points[:, 1] <= 0) or np.any(points[:, 1] >= h - 1)):
            return False
        contour = points.reshape(4, 1, 2)
        edges = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
        return (bool(cv2.isContourConvex(contour)) and float(edges.min()) >= 12
                and abs(float(cv2.contourArea(contour))) >= 144)
    except (TypeError, ValueError, IndexError, cv2.error):
        return False

def border_red_ratio(warped_bgr):
    """统计透视校正后正方形图像『最外圈一圈』的红色像素占比。

    红白靶子的外框是红色；外圈红色占比不足 BORDER_RED_MIN_RATIO 的
    候选不是靶子，直接丢弃。
    """
    red = red_mask(warped_bgr)
    h, wgt = red.shape[:2]
    ring_px = min(BORDER_RING_PX, h // 4, wgt // 4)
    outer = np.zeros((h, wgt), dtype=bool)
    outer[:ring_px, :] = True
    outer[h - ring_px:, :] = True
    outer[:, :ring_px] = True
    outer[:, wgt - ring_px:] = True
    total = int(outer.sum())
    if total == 0:
        return 0.0
    return float(int((red > 0)[outer].sum()) / total)

def red_border_ok(warped_bgr):
    """外圈红色占比 >= 阈值才算有效靶子。"""
    return border_red_ratio(warped_bgr) >= BORDER_RED_MIN_RATIO

def _edge_red_mask(frame):
    """找到与原图边缘连通的红区，避免裁边标签内轮廓被误认为新标签。"""
    mask = red_mask(frame)
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    edge_ids = np.unique(np.concatenate((labels[0], labels[-1],
                                        labels[:, 0], labels[:, -1])))
    edge_ids = edge_ids[edge_ids != 0]
    return np.isin(labels, edge_ids) if len(edge_ids) else None


def warp_and_read(frame, corners, _edge_red=None):
    """透视校正并读取 7x7 二值矩阵（1=暗格，0=白格），返回 (matrix, warped_gray)。

    先做外圈红色占比校验（红白靶子），通过后透视校正到固定网格，
    每格只读中心区域，消除四边形与标签边缘的偏差导致读错格子。
    """
    # 调用方即使绕过 find_tag_quads，也不能以裁边/退化图形作为 ID 证据。
    if not valid_tag_quad(corners, frame.shape):
        return None, None
    corners = np.asarray(corners, dtype=np.float32)
    if _edge_red is None:
        _edge_red = _edge_red_mask(frame)
    if _edge_red is not None:
        inside = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(inside, np.round(corners).astype(np.int32), 1)
        if np.any(_edge_red & (inside > 0)):
            return None, None
    warp_size = 280  # 2 倍精度粗校正
    dst = np.array([[0, 0], [warp_size - 1, 0],
                    [warp_size - 1, warp_size - 1], [0, warp_size - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(frame, M, (warp_size, warp_size))

    # 外圈红色占比校验：不足 60% 不是红白靶子，直接拒绝
    if not red_border_ok(warped):
        return None, None

    # 与红色检测同源的全局亮度归一化：暗光下白格仍 > 127、暗格仍 < 127
    gray = cv2.cvtColor(normalize_brightness(warped), cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (WARP_SIZE, WARP_SIZE),
                         interpolation=cv2.INTER_AREA)

    matrix = np.zeros((GRID, GRID), np.uint8)
    margin = max(1, int(CELL * 0.2))  # 每格只读中心 60% 区域
    for r in range(GRID):
        for c in range(GRID):
            cell = resized[r * CELL + margin:(r + 1) * CELL - margin,
                           c * CELL + margin:(c + 1) * CELL - margin]
            mean = float(cell.mean())
            matrix[r][c] = 1 if mean < 127 else 0  # 暗格=1
    return matrix, resized

def matrix_to_str(m):
    return "".join("1" if v else "0" for v in m.reshape(-1))

def str_to_matrix(s):
    m = np.zeros((GRID, GRID), np.uint8)
    for i, ch in enumerate(s):
        m[i // GRID][i % GRID] = 1 if ch == "1" else 0
    return m

def rotate_matrix(m):
    """返回 4 个旋转方向（原、90、180、270 顺时针）。"""
    outs = [m]
    cur = m
    for _ in range(3):
        cur = np.rot90(cur, k=3)  # 顺时针 90°
        outs.append(cur)
    return outs

def dice(a, b):
    a = (a > 0).astype(np.float32)
    b = (b > 0).astype(np.float32)
    inter = float((a * b).sum())
    return 2.0 * inter / (float(a.sum()) + float(b.sum()) + 1e-6)

def load_templates(tdir=TEMPLATE_DIR):
    """读取 vision_tag_templates/<label>.txt，返回 {label: 7x7 矩阵}。"""
    templates = {}
    if not os.path.isdir(tdir):
        return templates
    for f in glob.glob(os.path.join(tdir, "*.txt")):
        label = os.path.splitext(os.path.basename(f))[0]
        with open(f, "r", encoding="utf-8") as fh:
            s = fh.read().strip()
        if len(s) == GRID * GRID and set(s) <= {"0", "1"}:
            templates[label] = str_to_matrix(s)
    return templates

def register_template(img_path, label, tdir=TEMPLATE_DIR):
    """从一张含标签的图片提取 7x7 矩阵并保存为模板。"""
    _, matrix = first_valid_tag(imread_u(img_path))
    if matrix is None:
        raise RuntimeError("图片中未找到有效的红白 7x7 标签（外圈红色不足）: %s" % img_path)
    os.makedirs(tdir, exist_ok=True)
    out = os.path.join(tdir, "%s.txt" % label)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(matrix_to_str(matrix))
    print("[注册] %s -> %s" % (img_path, out))
    return out

def canonical_key(matrix):
    """旋转不变身份：4 个旋转中字典序最小的 49 位串。"""
    return min(matrix_to_str(v) for v in rotate_matrix(matrix))

def register_dir(tdir_in, tdir=TEMPLATE_DIR):
    """批量注册目录内所有图片，标签 = 文件名（不含扩展名）。

    适合把整本官方标签 PDF 导出的页面一次性注册。
    自动去重：同一标签的旋转副本（如官方 PDF 里旋转 90° 重复页）只注册一次。
    """
    os.makedirs(tdir, exist_ok=True)
    files = sorted(
        glob.glob(os.path.join(tdir_in, "*.png"))
        + glob.glob(os.path.join(tdir_in, "*.jpg"))
        + glob.glob(os.path.join(tdir_in, "*.jpeg"))
    )
    seen = set()
    count = 0
    for f in files:
        label = os.path.splitext(os.path.basename(f))[0]
        try:
            _, matrix = first_valid_tag(imread_u(f))
            if matrix is None:
                print("[跳过] %s: 不是有效的红白 7x7 标签" % os.path.basename(f))
                continue
            key = canonical_key(matrix)
            if key in seen:
                print("[跳过重复] %s: 与已注册标签是同一标签的旋转副本" % os.path.basename(f))
                continue
            seen.add(key)
            register_template(f, label, tdir)
            count += 1
        except Exception as exc:
            print("[跳过] %s: %s" % (os.path.basename(f), exc))
    print("完成：注册 %d 个模板（去重后）-> %s" % (count, tdir))
    return count

def match_matrix(matrix, templates):
    """返回 (label, score, rotation)；不同标签同分时返回 None，不能按文件顺序猜 ID。"""
    best_label, best_score, best_rot = None, -1.0, 0
    label_scores = []
    for label, tpl in templates.items():
        label_score, label_rot = -1.0, 0
        for rot, variant in enumerate(rotate_matrix(matrix)):
            score = dice(variant, tpl)
            if score > label_score:
                label_score, label_rot = score, rot
        label_scores.append(label_score)
        if label_score > best_score:
            best_score, best_label, best_rot = label_score, label, label_rot
    if sum(abs(score - best_score) <= 1e-6 for score in label_scores) > 1:
        best_label = None
    return best_label, best_score, best_rot

def recognize_frame(frame, templates, threshold=MATCH_THRESHOLD):
    """识别一帧，返回 (label, score, rotation, corners, matrix, mask)。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    quads = find_tag_quads(gray)
    best_label, best_score, best_rot = None, 0.0, 0
    best_corners, best_matrix = None, None
    for corners in quads:
        matrix, _ = warp_and_read(frame, corners)
        if matrix is None:
            continue
        label, score, rot = match_matrix(matrix, templates)
        if label is not None and score > best_score:
            best_score, best_label, best_rot = score, label, rot
            best_corners, best_matrix = corners, matrix
    if best_label is None or best_score < threshold:
        best_label = "未知"
    return best_label, best_score, best_rot, best_corners, best_matrix

def make_synthetic_tag(label_bits=None, size=280):
    """生成一张 7x7 标签图：白底 + 红色外圈 + 随机/指定内芯。

    红色外圈与真实靶子一致，用于通过 border_red_ratio 校验；
    内芯暗格在灰度图里仍按暗=1 读取。
    """
    m = np.zeros((GRID, GRID), np.uint8)
    m[0, :] = 1
    m[-1, :] = 1
    m[:, 0] = 1
    m[:, -1] = 1
    if label_bits is None:
        label_bits = np.random.randint(0, 2, (GRID - 2, GRID - 2))
    m[1:-1, 1:-1] = label_bits
    img = np.full((size, size, 3), 255, np.uint8)
    cell = size // GRID
    for r in range(GRID):
        for c in range(GRID):
            if m[r][c] == 1:
                img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = (0, 0, 255)
    return img, m

def selftest():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="vt_selftest_")
    bits = np.array([
        [1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0],
        [1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0],
        [1, 0, 1, 0, 1],
    ], np.uint8)
    img, m = make_synthetic_tag(bits)

    # 贴到白色画布：标签不能占满画面，否则轮廓贴着边缘会退化，
    # 也更贴近实拍（小标签 + 大背景）场景
    board = np.full((640, 640, 3), 255, np.uint8)
    bx0 = (640 - img.shape[1]) // 2
    by0 = (640 - img.shape[0]) // 2
    board[by0:by0 + img.shape[0], bx0:bx0 + img.shape[1]] = img

    ref = os.path.join(tmp, "ref.png")
    imwrite_u(ref, board)
    register_template(ref, "T", tdir=tmp)

    templates = load_templates(tmp)
    print("=== 自测：模板库 =", sorted(templates.keys()), "===")

    # 1) 贴板原图
    label, score, rot, corners, matrix = recognize_frame(board, templates)
    print("贴板原图    -> %s (%.3f, rot=%d)" % (label, score, rot))
    assert label == "T" and score > 0.9

    # 2) 旋转（贴板）
    h, w = board.shape[:2]
    for ang in (8, -8, 30):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        rot_img = cv2.warpAffine(board, M, (w, h), borderValue=(255, 255, 255))
        label, score, rot, _, _ = recognize_frame(rot_img, templates)
        print("旋转 %+d°   -> %s (%.3f)" % (ang, label, score))
        assert label == "T" and score > 0.75, "旋转应仍能识别"

    # 3) 缩放（标签贴到白色画布）
    canvas = 640
    for sc in (0.6, 1.4):
        res = cv2.resize(img, (int(280 * sc), int(280 * sc)))
        sc_board = np.full((canvas, canvas, 3), 255, np.uint8)
        sx0 = (canvas - res.shape[1]) // 2
        sy0 = (canvas - res.shape[0]) // 2
        sc_board[sy0:sy0 + res.shape[0], sx0:sx0 + res.shape[1]] = res
        label, score, rot, _, _ = recognize_frame(sc_board, templates)
        print("缩放 %.1f  -> %s (%.3f)" % (sc, label, score))
        assert label == "T" and score > 0.75

    # 4) 负样本：纯色方块，应未知
    plain = np.full((280, 280, 3), 200, np.uint8)
    label, score, rot, _, _ = recognize_frame(plain, templates)
    print("负样本(纯色)-> %s (%.3f)  [期望: 未知/低分]" % (label, score))
    assert label == "未知" or score < 0.72

    print("ALL SELFTEST PASSED")

def open_camera(index):
    for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, api)
        if cap.isOpened():
            return cap
        cap.release()
    return None

def webcam_demo(index=0, tdir=TEMPLATE_DIR):
    templates = load_templates(tdir)
    if not templates:
        print("模板库为空，请先注册模板：")
        print("  python vision_final.py --register 标签图.png --label 3")
        return
    cap = open_camera(index)
    if cap is None:
        print("无法打开摄像头 (index=%d)，可尝试 --webcam 1，"
              "或检查摄像头驱动/是否被占用" % index)
        return
    print("摄像头已打开，实时识别 7x7 视觉标签中… 按 q 退出")

    history = deque(maxlen=7)
    try:
        while True:
            frame = read_cap(cap)
            if frame is None:
                print("读帧失败")
                break
            detections = recognize_all(frame, templates)
            best = max(detections, key=lambda d: d["score"], default=None)
            vote = vote_label(history, best["label"] if best else "未知")
            out = draw_detection(frame, best, result_text(best, vote))
            cv2.imshow("vision-tag Detect", out)
            show_grid(best["matrix"] if best else None)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

# ---------------------------------------------------------------------------
# 公共小工具（原来在两个 demo / 两个注册流程里各写了一份）
# ---------------------------------------------------------------------------
def to_marker_id(label):
    """模板名转整数 ID；非数字模板（如 T/A）返回 None。"""
    try:
        return int(label)
    except (TypeError, ValueError):
        return None


def recognize_all(frame, templates):
    """识别一帧中的全部候选标签，按分数从高到低返回（唯一一次识别流程）。

    每个元素：id / label / score / rot / corners / matrix / center / area。
    包含分数低于阈值的候选（显示与云台跟随要用），是否采纳由调用方决定。
    """
    detections = []
    edge_red = _edge_red_mask(frame)
    # None 表示未计算；全 False 表示已计算且没有裁边红区，避免每个候选重算。
    if edge_red is None:
        edge_red = np.zeros(frame.shape[:2], dtype=bool)
    for corners in find_tag_quads(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
        matrix, _ = warp_and_read(frame, corners, _edge_red=edge_red)
        if matrix is None:
            continue
        label, score, rot = match_matrix(matrix, templates)
        cx, cy = corners.mean(axis=0)
        detections.append({
            "id": to_marker_id(label), "label": label, "score": score, "rot": rot,
            "corners": corners, "matrix": matrix,
            "center": (float(cx), float(cy)),
            "area": abs(float(cv2.contourArea(corners.astype(np.float32)))),
        })
    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections


def first_valid_tag(frame):
    """第一个通过红边校验的候选，返回 (corners, matrix)；没有则 (None, None)。"""
    for corners in find_tag_quads(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
        matrix, _ = warp_and_read(frame, corners)
        if matrix is not None:
            return corners, matrix
    return None, None


def vote_label(history, label):
    """时间域投票：把 label 压入历史，返回出现次数最多的标签（无则 None）。"""
    history.append(label if label != "未知" else None)
    votes = [x for x in history if x is not None]
    return Counter(votes).most_common(1)[0][0] if votes else None


def draw_detection(frame, best, text):
    """画标签轮廓 + 大号结果文字，返回新图。best 为 recognize_all 的候选或 None。"""
    out = frame.copy()
    if best is not None:
        pts = best["corners"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, (0, 255, 0), 3)
    cv2.putText(out, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                (0, 0, 255), 4, cv2.LINE_AA)
    return out


def result_text(best, vote):
    """大号文字：有投票显示票数；本帧无候选时也显示历史投票。"""
    if best is None:
        return "%s  0.00" % (vote if vote else "none")
    if vote is None:
        return "%s(%.2f)" % (best["label"], best["score"])
    return "%s  %.2f" % (vote, best["score"])


def show_grid(matrix, window="vision-tag Grid"):
    """显示 7x7 矩阵网格窗口。"""
    if matrix is None:
        return
    grid = np.zeros((WARP_SIZE, WARP_SIZE), np.uint8)
    for r in range(GRID):
        for c in range(GRID):
            if matrix[r][c] == 1:
                grid[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = 255
    cv2.imshow(window, cv2.resize(grid, (280, 280), interpolation=cv2.INTER_NEAREST))


def read_cap(cap):
    """从 cv2.VideoCapture 读一帧，失败返回 None。"""
    ok, frame = cap.read()
    return frame if ok else None


if __name__ == "__main__":
    selftest()
