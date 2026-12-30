"""Read-only source-frame review. Only real fitted frames belong to the annotation."""

import io
import os
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .engine import array, pack, tensor
from .media import open_video
from .paths import TRAIN

KEYS = ("pose", "shape", "rotation", "translation_m")
STATES = {
    "fit": "已拟合",
    "skip": "未采样",
    "miss": "跟踪缺失",
    "invalid": "关键点无效",
}


def timeline_plan(timeline, stride, interpolate):
    """Use measured poses, interpolate connected gaps, otherwise hold the last pose."""
    times = np.asarray(timeline["seconds"])
    keys = np.flatnonzero(np.array(timeline["states"]) == "fit")
    plan = [None] * len(times)
    for k, i in enumerate(keys):
        plan[i] = (k, k, 0.0)
        end = keys[k + 1] if k + 1 < len(keys) else len(times)
        plan[i + 1 : end] = [(k, k, 0.0)] * (end - i - 1)
        if not interpolate or not k:
            continue
        prev = keys[k - 1]
        if i - prev > 2 * stride:
            continue
        for j in range(prev + 1, i):
            plan[j] = (
                k - 1,
                k,
                float((times[j] - times[prev]) / (times[i] - times[prev])),
            )
    return plan


def rotations_between(a, b, weights):
    # Exponential map of the shortest relative rotation = SLERP.
    delta = (a.inv() * b).as_rotvec()
    return a * Rotation.from_rotvec(weights[:, None] * delta)


def interpolate_mano(params, spans, mean):
    q, b, r, t = params
    left, right, weights = map(np.asarray, zip(*spans))
    beta = b[left] + weights[:, None] * (b[right] - b[left])
    wrist = t[left] + weights[:, None] * (t[right] - t[left])
    pose, rot = q[left].copy(), r[left].copy()
    mask = left != right
    if mask.any():
        lo, hi, w = left[mask], right[mask], weights[mask]
        root = Rotation.from_matrix
        rot[mask] = rotations_between(root(r[lo]), root(r[hi]), w).as_matrix()

        def local(idx):
            return Rotation.from_rotvec((q[idx] + mean).reshape(-1, 3))

        joint = rotations_between(local(lo), local(hi), np.repeat(w, 15))
        pose[mask] = joint.as_rotvec().reshape(-1, 45) - mean
    return pose, beta, rot, wrist


def stages_for(engine, data, compare, update):
    frames = data["frames"]
    stages = [frames]
    native = data.get("kind") == "3d"
    if compare or native:
        initial = [
            dict(f, **dict(zip(KEYS, values)))
            for f, values in zip(frames, zip(*data["_initial"]))
        ]
        if native:
            for i in range(0, len(initial), 32):
                engine.decode(data, initial[i : i + 32])
            return [initial, frames]
        if not TRAIN.is_file():
            raise ValueError("阶段对比需要本地 MANO_PRIOR，原片回放可单独使用")
        refined = [dict(f) for f in frames]
        pending = [f for f in refined if f["crossing"] > 0]
        for i in range(0, len(pending), 32):
            update("自碰撞精修", i, len(pending))
            chunk = pending[i : i + 32]
            for f, q in zip(chunk, pack(engine.contact_poses(data["side"], chunk))):
                f["pose"] = q
        for group in [initial, pending]:
            for i in range(0, len(group), 32):
                engine.decode(data, group[i : i + 32])
        stages = [initial, frames, refined]
    return stages


def source_parameters(f):
    # Undo the square crop before projecting onto the raw frame.
    mapping = f["mapping"]
    (s, _, x), (_, _, y) = mapping["source_to_crop"]
    k = (np.array(f["camera"]) - [0, 0, x, y]) / s
    radius = mapping["crop_pixels"] / (2 * s)
    return k, np.array([radius - x / s, radius - y / s, radius])


@torch.no_grad()
def meshes(model, parameters, spans):
    q, b, r, t = map(
        tensor,
        interpolate_mano(parameters, spans, array(model.layer.hand_mean).reshape(45)),
    )
    _, v = model.geometry(q, b)
    return array(v @ r.mT + t[:, None])


def summarize(stage):
    return {
        "px": [f["mean"] for f in stage],
        "mm": [f["crossing"] for f in stage],
    }


def render_review(engine, data, raw, compare, interpolate, update, *, lang="zh"):
    import av

    timeline = data["timeline"]
    plan = timeline_plan(timeline, data["sequence"]["stride"], interpolate)
    held_from = [
        data["frames"][span[0]]["index"]
        if span and span[0] == span[1] and state != "fit"
        else None
        for state, span in zip(timeline["states"], plan)
    ]
    stages = stages_for(engine, data, compare, update)
    matrices = [[np.asarray([f[k] for f in stage]) for k in KEYS] for stage in stages]
    model = engine.model(data["side"])[1]
    # Fixed orthographic scale and a common moving origin for all stages.
    all_v = np.array([[f["v"] for f in stage] for stage in stages])
    center = (all_v.max((0, 2)) + all_v.min((0, 2))) / 2
    extent = abs(all_v[:, :, :, :2] - center[None, :, None, :2])
    half = max(0.055, float((extent * [H / W, 1]).max()) * 1.1)
    native = data.get("kind") == "3d"
    if not native:
        cameras, boxes = map(
            np.asarray, zip(*(source_parameters(f) for f in data["frames"]))
        )
    faces = np.asarray(data["faces"])
    times = np.asarray(timeline["seconds"])
    rate = Fraction(timeline["fps"]).limit_denominator(100000)
    clock = Fraction(1, 90000)
    pts = np.rint(times / float(clock)).astype(np.int64)
    if np.any(np.diff(pts) <= 0):
        raise ValueError("源帧时间间隔过小，无法导出")
    buf = io.BytesIO()
    with (
        open_video(raw, data["name"]) as cap,
        av.open(buf, mode="w", format="mp4") as output,
    ):
        stream = output.add_stream("libx264", rate=rate)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.time_base = stream.codec_context.time_base = clock
        stream.pix_fmt = "yuv420p"
        stream.codec_context.max_b_frames = 0
        stream.codec_context.thread_count = 4
        stream.options = {"crf": "16", "preset": "veryfast", "g": "15"}
        for start in range(0, len(plan), 32):
            chunk = plan[start : start + 32]
            spans = [p for p in chunk if p is not None]
            stage_v = [meshes(model, mat, spans) for mat in matrices] if spans else []
            cursor = 0
            for i, span in enumerate(chunk, start):
                update("渲染对照", i, len(plan))
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"无法读取原视频第 {i} 帧")
                panels, metrics = [], []
                if span:
                    a, b, w = span
                    origin = center[a] * (1 - w) + center[b] * w
                    for j, stage in enumerate(stages):
                        vertices = stage_v[j][cursor]
                        sample = stage[a] if timeline["states"][i] == "fit" else None
                        hot = (
                            stage[a]["contacts"]
                            if a == b and (compare or native)
                            else []
                        )
                        panels.append(hand(vertices, origin, half, faces, hot))
                        metrics.append(sample)
                    if not compare and not native:
                        box = boxes[a] * (1 - w) + boxes[b] * w
                        panels.append(overlay(bgr, vertices, cameras[a], box, faces))
                    cursor += 1
                pic = compose(
                    bgr,
                    panels,
                    metrics,
                    compare and not native,
                    timeline,
                    i,
                    span,
                    held_from[i],
                    native,
                    lang=lang,
                )
                frame = av.VideoFrame.from_ndarray(pic, format="rgb24")
                frame.pts, frame.time_base = int(pts[i]), clock
                for packet in stream.encode(frame):
                    output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    summary = {
        "metrics": [
            {"shift": [f["mean"] for f in s], "mm": [f["crossing"] for f in s]}
            if native
            else summarize(s)
            for s in stages
        ],
        "filled": [bool(span and span[0] != span[1]) for span in plan],
        "heldFrom": held_from,
    }
    return buf.getvalue(), summary


WIDTH, HEIGHT = 1536, 560
W, H = 496, 372
INK = "#202320"
MUTED = "#626761"
SIGNAL = "#e94a24"


def surface(v, xy, faces, tint, hot=()):
    """Supersampled triangles, shaded in optical coordinates, in RGB channel order."""
    tri = v[faces]
    norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(v)
    for col in faces.T:
        np.add.at(normals, col, norm)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    # Shade the visible faces using interpolated vertex illumination.
    light = normals @ np.array([-0.42, -0.55, -0.72], dtype=np.float32)
    illumination = np.maximum(0, light[faces] * np.where(norm[:, 2:] > 0, -1, 1))
    illumination = 0.35 + 0.82 * illumination + 0.13 * illumination**12
    points = (xy[faces] * 2).round().clip(-32000, 32000).astype("int32")
    visible = np.full((H * 2, W * 2), -1, dtype=np.int32)
    for k in np.argsort(-tri[:, :, 2].mean(1)):
        cv2.fillConvexPoly(visible, points[k], int(k))
    # One affine luminance function per projected triangle.
    a, b, c = points.astype(np.float32).transpose(1, 0, 2)
    dx, dy = (b - a).T
    ex, ey = (c - a).T
    det = dx * ey - dy * ex
    det[det == 0] = np.inf
    la, lb, lc = illumination.T
    gx = ((lb - la) * ey - (lc - la) * dy) / det
    gy = ((lc - la) * dx - (lb - la) * ex) / det
    offset = la - gx * a[:, 0] - gy * a[:, 1]
    y, x = np.nonzero(visible >= 0)
    k = visible[y, x]
    shade = np.clip(
        gx[k] * x + gy[k] * y + offset[k],
        illumination.min(1)[k],
        illumination.max(1)[k],
    )
    im = np.zeros((H * 2, W * 2, 3), dtype=np.uint8)
    im[y, x] = np.clip(np.asarray(tint) * shade[:, None], 1, 255)
    if hot:
        # Intersection faces are often hidden inside other fingers.
        layer = im.copy()
        for face in points[hot]:
            cv2.fillConvexPoly(layer, face, (252, 71, 33))
        cv2.addWeighted(layer, 0.75, im, 0.25, 0, dst=im)
    return im


def hand(v, center, half, faces, hot):
    xy = (v[:, :2] - center[:2]) * (H / (2 * half)) + [W / 2, H / 2]
    im = surface(v, xy, faces, [155, 163, 164], hot)
    im[im[:, :, 0] == 0] = (225, 227, 221)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def overlay(bgr, v, k, box, faces):
    zoom = H / (2.3 * box[2])
    shift = [W / 2, H / 2] - box[:2] * zoom
    patch = cv2.warpAffine(
        bgr,
        np.array([[zoom, 0, shift[0]], [0, zoom, shift[1]]]),
        (W, H),
        borderValue=(48, 48, 48),
    )
    if v[:, 2].min() <= 0:
        raise ValueError("网格穿过相机平面，请检查位移参数")
    xy = (v[:, :2] / v[:, 2:] * k[:2] + k[2:]) * zoom + shift
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    mesh = cv2.resize(
        surface(v, xy, faces, [54, 190, 161]), (W, H), interpolation=cv2.INTER_AREA
    )
    mask = mesh[:, :, 1] > 0
    rgb[mask] = cv2.addWeighted(mesh, 0.66, rgb, 0.34, 0)[mask]
    return rgb


@lru_cache(maxsize=16)
def font(size, bold=False, lang="zh"):
    from PIL import ImageFont

    if lang == "en":
        return ImageFont.load_default(size=size)
    names = [
        "msyhbd.ttc" if bold else "msyh.ttc",
        "NotoSansCJK-Regular.ttc",
        "PingFang.ttc",
        "wqy-zenhei.ttc",
    ]
    for name in names:
        for root in (
            Path(os.environ.get("WINDIR", "")) / "Fonts",
            Path("/usr/share/fonts/opentype/noto"),
            Path("/System/Library/Fonts"),
            Path("/usr/share/fonts/truetype/wqy"),
        ):
            if (root / name).is_file():
                return ImageFont.truetype(str(root / name), size)
    raise ValueError("生成中文视频字幕需要微软雅黑或 Noto Sans CJK 字体")


def compose(bgr, panels, metrics, compare, timeline, i, span, held_from, native=False, *, lang="zh"):
    from PIL import Image, ImageDraw

    pic = Image.new("RGB", (WIDTH, HEIGHT), "#f4f5ef")
    draw = ImageDraw.Draw(pic)
    en = lang == "en"

    def label(x, y, text, size=18, color=INK, bold=False, anchor="lm"):
        draw.text((x, y), text, fill=color, font=font(size, bold, lang), anchor=anchor)

    draw.rectangle((0, 0, WIDTH, 55), fill=INK)
    for x in (22, 32, 42):
        draw.polygon([(x, 38), (x + 7, 16), (x + 13, 16), (x + 6, 38)], fill=SIGNAL)
    label(66, 27, "Manoify", 25, "white", True)
    title = "拟合阶段对照" if compare else "原片与手部重建"
    if en:
        title = "Fit stages" if compare else "Hand reconstruction"
    label(218, 27, title, 20, "#eaebe6")
    n = len(timeline["states"])
    state = timeline["states"][i]
    mark = ({"fit": "Fitted", "skip": "Skipped", "miss": "Lost", "invalid": "Invalid"} if en else STATES)[state]
    if span and span[0] != span[1]:
        mark += " / Interpolated" if en else "  /  插值"
    if held_from is not None:
        mark += f" / Held {held_from}" if en else f"  /  保持帧 {held_from}"
    label(
        WIDTH - 418,
        27,
        mark,
        20,
        "#feab66" if state != "fit" else "#8ee1bf",
        True,
        "rm",
    )
    label(
        WIDTH - 20,
        27,
        f"{timeline['seconds'][i]:.3f} s      {'Source frame' if en else '源帧'}  {i:04} / {n - 1:04}",
        19,
        "white",
        False,
        "rm",
    )
    heads = (
        ["原始画面", "网络原生 MANO", "当前结果"]
        if native
        else ["几何初始化", "当前拟合", "自碰撞精修"]
        if compare
        else ["原始画面", "MANO 网格", "原片局部叠加"]
    )
    if en:
        heads = (
            ["Source", "Native MANO", "Current fit"] if native
            else ["Initial pose", "Current fit", "Collision refinement"] if compare
            else ["Source", "MANO mesh", "Image overlay"]
        )
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    rgb.thumbnail((W, H))
    for col, title in enumerate(heads):
        x = 16 + col * (W + 8)
        label(x + 2, 83, "ABC"[col], 18, SIGNAL, True)
        label(x + 33, 83, title, 20, INK, True)
        top = 108
        draw.rectangle((x, top, x + W - 1, top + H - 1), fill="#e1e3dd")
        if not compare and col == 0:
            draw.rectangle((x, top, x + W - 1, top + H - 1), fill="#363835")
            pic.paste(rgb, (x + (W - rgb.width) // 2, top + (H - rgb.height) // 2))
        elif panels:
            pic.paste(Image.fromarray(panels[col if compare else col - 1]), (x, top))
        elif col == 0:
            pic.paste(rgb, (x + (W - rgb.width) // 2, top + (H - rgb.height) // 2))
            label(x + W - 10, 83, "Source only" if en else "仅显示原片", 17, MUTED, False, "rm")
        else:
            label(x + W / 2, top + H / 2, "No mesh for this frame" if en else "此帧无网格", 20, MUTED, False, "mm")
        if compare and metrics and metrics[col]:
            f = metrics[col]
            label(
                x + W - 4,
                83,
                f"{f['mean']:.2f} px   /   {f['crossing']:.2f} mm",
                17,
                MUTED,
                False,
                "rm",
            )
    hint = (
        "同一视角与比例   ·   重投影误差 / 自穿插交线长度   ·   红色为相交面的投影"
        if compare
        else "图像坐标投影   ·   三维视图跟随手部"
    )
    if native:
        hint = "腕相对坐标   ·   同一视角与比例   ·   红色为相交面"
    if not span:
        hint = "仅保留原片时间位置，此帧没有可用拟合"
    elif held_from is not None:
        hint = f"沿用源帧 {held_from} 的网格   ·   已保持 {i - held_from} 帧，不计入误差统计或标注"
    elif state != "fit":
        hint = "插值预览   ·   没有独立观测，不计入误差统计或标注"
    if en:
        hint = "Image projection  /  3D view follows the hand"
        if compare:
            hint = "Same view and scale  /  Reprojection and intersection length  /  Intersections in red"
        if native:
            hint = "Wrist-relative  /  Same view and scale  /  Intersections in red"
        if not span:
            hint = "No fit at this source time"
        elif held_from is not None:
            hint = f"Frame {held_from} held for {i - held_from} frames. Excluded from scores and annotations."
        elif state != "fit":
            hint = "Interpolated preview only. Excluded from scores and annotations."
    label(18, 511, hint, 18, MUTED)
    if not compare and metrics and metrics[0]:
        f = metrics[-1] if native else metrics[0]
        metric = ("Joint shift" if en else "关节偏移") if native else ("Reprojection" if en else "重投影")
        values = (f"{metric}  {f['mean']:.2f} {'mm' if native else 'px'}     "
                  f"{'Intersection' if en else '自穿插'}  {f['crossing']:.2f} mm")
        label(WIDTH - 18, 511, values, 18, INK, False, "rm")
    draw.rectangle((16, 539, WIDTH - 16, 543), fill="#d2d4ce")
    draw.rectangle((16, 539, 16 + round((WIDTH - 32) * (i + 1) / n), 543), fill=SIGNAL)
    return np.asarray(pic)
