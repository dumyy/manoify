"""Optional, local hand-object analysis. The only external process is TactoHand."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import devices, objects
from .grasp import locate_wrist, refine


def installation():
    root = os.getenv("MANOIFY_TACTOHAND")
    if not root or not shutil.which("ffprobe"):
        return None
    root = Path(root).resolve()
    paths = (
        root / "infer" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
        root / "repo/training/infer_tactohand.py",
        root / "tactohand.yaml",
        root / "network.ckpt",
    )
    return paths if all(p.is_file() for p in paths) else None


def predict(raw, suffix):
    paths = installation()
    if not paths:
        raise ValueError("请配置 MANOIFY_TACTOHAND 和 ffprobe 后重启")
    python, script, config, weights = paths
    device = devices.policy("TACTOHAND")
    with tempfile.TemporaryDirectory(prefix="manoify-") as tmp:
        video = Path(tmp) / ("input" + suffix)
        video.write_bytes(raw)
        out = video.with_suffix(".npz")
        cmd = [
            python,
            script,
            "--video",
            video,
            "--full-video",
            "--config",
            config,
            "--ckpt",
            weights,
            "--device",
            device,
            "--output",
            out,
        ]
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
        env["PYTHONNOUSERSITE"] = "1"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        while True:
            result = subprocess.run(
                cmd,
                cwd=tmp,
                env=env,
                capture_output=True,
                timeout=900,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if not result.returncode:
                break
            error = result.stderr.decode(errors="replace").strip()
            if device == "auto" and devices.cuda_oom(error):
                device = "cpu"
                cmd[cmd.index("--device") + 1] = device
                continue
            detail = error.splitlines()
            raise ValueError(
                "TactoHand 推理失败 · " + (detail[-1] if detail else "请检查运行环境")
            )
        meta = out.with_suffix(".json")
        with np.load(out, allow_pickle=False) as z:
            prediction = {
                k: z[k]
                for k in (
                    "source_frame_indices",
                    "contact_prob",
                    "hand_visibility_prob_10hz",
                )
            }
        if meta.is_file():
            prediction["device"] = json.loads(meta.read_text(encoding="utf8"))["device"]
        return prediction


def observations(pred, side, total):
    ix = pred["source_frame_indices"]
    prob = pred["contact_prob"]
    vis = pred["hand_visibility_prob_10hz"]
    if (
        ix.ndim != 1
        or not len(ix)
        or ix.dtype.kind not in "iu"
        or ix[0] != 0
        or ix[-1] >= total
        or (ix[1:] < ix[:-1]).any()
        or prob.shape != (1, len(ix), 2, 778)
        or vis.shape != (1, len(ix), 2)
    ):
        raise ValueError("TactoHand 输出的帧号或手部维度不匹配")
    hand = ("left", "right").index(side)
    # The official sampler may repeat a source image for low-fps videos.
    keep = np.r_[ix[1:] != ix[:-1], True]
    return ix[keep], prob[0, keep, hand], vis[0, keep, hand]


def object_data(raw, source, frames, total, *, display_only=False):
    """One fixed object SDF and one camera-space rigid transform per source frame."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(i.file_size for i in z.infolist()) > 96 * 1024**2:
            raise ValueError("物体 NPZ 解压后不能超过 96 MB")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if str(z["video_sha256"].item()) != hashlib.sha256(source).hexdigest():
            raise ValueError("物体轨迹与当前视频不匹配，请检查 video_sha256")
        if display_only and "object_vertices_m" in z:
            scene = objects.restore_tool(z, total)
            scene["poses"] = [scene["poses"][f["index"]] for f in frames]
            camera = z["camera"].astype("f")
            if (
                camera.shape != (4,)
                or not np.isfinite(camera).all()
                or min(camera[:2]) <= 0
            ):
                raise ValueError("请检查原视频内参")
            return scene, camera
        if "sdf_m" not in z or "bounds_m" not in z:
            raise ValueError("物体防滑需要距离场，只有网格与轨迹时请选择显示物体")
        grid, bounds, pose, camera = (
            z[k].astype("f")
            for k in ("sdf_m", "bounds_m", "object_to_camera", "camera")
        )
    if (
        grid.ndim != 3
        or min(grid.shape) < 2
        or bounds.shape != (2, 3)
        or not (bounds[1] > bounds[0]).all()
        or not grid.min() < 0 < grid.max()
        or pose.shape != (total, 4, 4)
        or camera.shape != (4,)
        or (camera[:2] <= 0).any()
        or not all(np.isfinite(a).all() for a in (grid, bounds, pose, camera))
    ):
        raise ValueError("请检查物体距离场、边界、相机内参和完整源帧轨迹")
    objects.validate_poses(pose, total)
    ids = [f["index"] for f in frames]
    if display_only:
        points, faces = objects.surface(grid, bounds)
        return {"points": points, "faces": faces, "poses": pose[ids].tolist()}, camera
    return grid, bounds, pose[ids], camera


def sample_path():
    name = os.getenv("MANOIFY_SAMPLE_OBJECT")
    return Path(name) if name and Path(name).is_file() else None


def position_track(engine, source, base, frames, k):
    """Recover camera translation from the original crops without refitting MANO."""
    import cv2

    from .media import open_video
    from .video import usable

    index = -1
    with open_video(source, base["name"]) as cap:
        for f in frames:
            while index < f["index"]:
                if not cap.grab():
                    raise ValueError("原片与拟合帧号不匹配")
                index += 1
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"无法读取源帧 {index}")
            mapping = f["mapping"]
            a, size = np.asarray(mapping["source_to_crop"]), mapping["crop_pixels"]
            patch = cv2.warpAffine(image, a, (size, size), borderValue=(32, 32, 32))
            uv = engine.detect(patch, base["side"])
            camera = k * a[0, 0]
            camera[2:] += a[:, 2]
            f["camera"] = camera.tolist()
            try:
                t = locate_wrist(f["j"], uv, camera) if usable(uv) else None
            except ValueError:
                t = None
            f["translation_m"] = None if t is None else t.tolist()
    # Fill missing translation seeds within a continuous track only.
    ids = np.array([f["index"] for f in frames])
    breaks = np.flatnonzero(np.diff(ids) != base["sequence"]["stride"]) + 1
    for segment in np.split(np.arange(len(ids)), breaks):
        valid = [i for i in segment if frames[i]["translation_m"] is not None]
        if not valid:
            raise ValueError(f"源帧 {ids[segment[0]]} 起的连续片段无法估计腕部平移")
        xyz = np.array([frames[i]["translation_m"] for i in valid])
        for i in segment:
            if frames[i]["translation_m"] is None:
                frames[i]["translation_m"] = [
                    float(np.interp(i, valid, v)) for v in xyz.T
                ]


def attach_scene(result, base, scene):
    result.update(tool=scene, calibrated=True)
    # Keep the initial overlay aligned in the three-stage review.
    initial = list(result["_initial"])
    if base["kind"] == "3d":
        result["coordinate_frame"] = "camera"
        initial[3] = [f["translation_m"] for f in result["frames"]]
        result["_initial"] = initial
        return
    t = np.asarray(initial[3], dtype=float).copy()
    for i, (f, g) in enumerate(zip(base["frames"], result["frames"], strict=True)):
        old, new = np.asarray(f["camera"]), np.asarray(g["camera"])
        t[i, :2] += (old[2:] - new[2:]) * t[i, 2] / old[:2]
        t[i, 2] *= new[0] / old[0]
    initial[3] = t.tolist()
    result["_initial"] = initial


def analyze(engine, parent, raw, mode, update):
    start = time.perf_counter()
    base = parent["data"]
    native = base.get("kind") == "3d"
    if (
        not base.get("timeline")
        or base.get("interaction")
        or base.get("tool")
        or (
            native
            and mode not in ("map", "geometry")
            and base["sequence"]["mode"] not in ("temporal", "physical")
        )
        or (
            not native
            and mode not in ("geometry", "map")
            and base["sequence"]["mode"] != "temporal"
        )
        or mode not in ("map", "stable", "implicit", "object", "geometry")
    ):
        raise ValueError("请从原视频的共享手型和时序拟合结果开始接触分析")
    frames = [dict(f) for f in base["frames"]]
    source = parent["source"]
    total = len(base["timeline"]["states"])
    obj = None
    result = dict(base, frames=frames, _initial=parent["initial"])
    result["devices"] = dict(base.get("devices", {}))
    if mode in ("object", "geometry"):
        if not raw:
            raise ValueError("物体防滑需要距离场、内参与逐帧位姿 NPZ")
        if mode == "geometry":
            update(20, "读取物体表面和轨迹")
            scene, k = object_data(raw, source, frames, total, display_only=True)
            if native:
                position_track(engine, source, base, frames, k)
                result["devices"]["腕部关键点"] = engine.rtm_device
            else:
                for f in frames:
                    affine = np.asarray(f["mapping"]["source_to_crop"])
                    new = k * affine[0, 0]
                    new[2:] += affine[:, 2]
                    old = np.asarray(f["camera"])
                    t = np.asarray(f["translation_m"], dtype=float).copy()
                    t[:2] += (old[2:] - new[2:]) * t[2] / old[:2]
                    t[2] *= new[0] / old[0]
                    f.update(camera=new.tolist(), translation_m=t.tolist())
            attach_scene(result, base, scene)
            for i in range(0, len(frames), 32):
                engine.decode(result, frames[i : i + 32])
            result["seconds"] = round(base["seconds"] + time.perf_counter() - start, 3)
            return result
        obj = object_data(raw, source, frames, total)
        if native:
            update(4, "固定三维手姿 · 估计腕部平移")
            position_track(engine, source, base, frames, obj[3])
            result["devices"]["腕部关键点"] = engine.rtm_device
    cached = "prediction" in parent
    update(6, "TactoHand · " + ("复用接触概率" if cached else "预测接触概率"))
    if not cached:
        parent["prediction"] = predict(source, Path(base["name"]).suffix.lower())
    result["devices"]["接触缓存" if cached else "接触"] = parent["prediction"].get(
        "device"
    )
    ix, prob, vis = observations(parent["prediction"], base["side"], total)
    if not all(
        np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (prob, vis)
    ):
        raise ValueError("无效的接触概率")
    ids = np.array([f["index"] for f in frames])
    owner = np.searchsorted(ix, ids, side="right") - 1
    pins = np.full((len(ids), 5), -1, dtype=np.int64)
    update(45, "对齐原片帧号与接触区域")
    if native and mode in ("stable", "implicit"):
        from .native_video import solve

        _, model, cross = engine.model(base["side"])
        seed = tuple(
            torch.as_tensor(v, dtype=torch.float32, device=model.layer.hand_mean.device)
            for v in parent["initial"][:3]
        )
        fitted, pins = solve(
            model,
            cross,
            seed,
            base["sequence"]["mode"],
            ids,
            base["sequence"]["stride"],
            update,
            (owner, prob, vis),
            implicit=mode == "implicit",
        )
        if (pins >= 0).any():
            update(93, "复核三维关节与穿插")
            for k, values in zip(("pose", "shape", "rotation"), fitted):
                for frame, value in zip(frames, values.tolist(), strict=True):
                    frame[k] = value
            for i in range(0, len(frames), 32):
                engine.decode(result, frames[i : i + 32])
    elif mode != "map":
        _, full, cross = engine.model(base["side"])
        pins, scene = refine(
            full,
            cross,
            frames,
            base["sequence"]["stride"],
            owner,
            prob,
            vis,
            obj,
            update,
            implicit=mode == "implicit",
            native=native,
        )
        if scene:
            attach_scene(result, base, scene)
        if scene or (pins >= 0).any():
            update(93, "复核重投影与手部穿插")
            for i in range(0, len(frames), 32):
                engine.decode(result, frames[i : i + 32])
    used, lookup = np.unique(owner, return_inverse=True)
    result["interaction"] = {
        "mode": mode,
        "source": ix[used].tolist(),
        "visibility": vis[used].tolist(),
        "probability": prob[used].tolist(),
        "anchors": pins.tolist(),
    }
    for i, frame in enumerate(frames):
        frame["observation"] = int(lookup[i])
    if mode == "implicit":
        result["grip"] = objects.grip_track(frames, pins, base["sequence"]["stride"])
    result["seconds"] = round(base["seconds"] + time.perf_counter() - start, 3)
    return result


def restore(data, saved):
    if any(
        k in saved for k in ("object_vertices_m", "object_faces", "object_to_camera")
    ):
        if (
            saved.get("interaction_mode", "object") != "object"
            or (
                data["kind"] != "2d"
                and not (
                    data["kind"] == "3d"
                    and data.get("coordinate_frame") == "camera"
                    and data.get("calibrated")
                    and data["frames"][0].get("camera") is not None
                )
            )
            or not data.get("sequence")
        ):
            raise ValueError("标定物体需要相机坐标")
        data["tool"] = objects.restore_tool(saved, len(data["frames"]))
    if "interaction_mode" not in saved:
        return
    if not data.get("sequence"):
        raise ValueError("手物接触记录缺少视频信息")
    info = {
        k: saved["interaction_" + k]
        for k in ("mode", "source", "visibility", "probability", "anchors")
    }
    frames = data["frames"]
    ids = np.array([f["index"] for f in frames])
    ix = np.asarray(info["source"])
    pins = np.asarray(info["anchors"])
    if (
        info["mode"] not in ("map", "stable", "implicit", "object")
        or ix.ndim != 1
        or not 0 < len(ix) <= len(ids)
        or ix.dtype.kind not in "iu"
        or ix[0] < 0
        or ix[0] > ids[0]
        or ix[-1] > ids[-1]
        or (ix[1:] <= ix[:-1]).any()
        or pins.shape != (len(ids), 5)
        or pins.dtype.kind not in "iu"
        or pins.min() < -1
        or pins.max() >= 778
    ):
        raise ValueError("接触帧号或锚点编号无效")
    for key, shape in [("visibility", (len(ix),)), ("probability", (len(ix), 778))]:
        x = np.asarray(info[key])
        if (
            x.shape != shape
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
            or x.min() < 0
            or x.max() > 1
        ):
            raise ValueError("接触概率维度或取值无效")
    for frame, i in zip(frames, np.searchsorted(ix, ids, side="right") - 1):
        frame["observation"] = int(i)
    data["interaction"] = info
    if info["mode"] == "implicit":
        data["grip"] = objects.grip_track(frames, pins, data["sequence"]["stride"])
