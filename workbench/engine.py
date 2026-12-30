"""Local-only RGB, observation and registered mesh adapters for the workbench."""

import json
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch

import manoify
from manoify.kinematics import Crossings, excess_deg, local_angles
from manoify.predictors import NAMES, _rtm_session, model_path, simcc
from manoify.resources import photo_record

from . import devices, native_video
from .annotations import LIMIT, observations, read_data
from .media import jpeg, open_video
from .paths import CLIP, FREIHAND, LOCAL, MODELS, RTM, SAMPLES, TRAIN

torch.set_num_threads(2)
cv2.setNumThreads(1)
DEVICE = devices.resolve(devices.policy())


def multi_sample():
    import hashlib

    d = json.loads((CLIP / "rows.json").read_bytes())
    rows = d["rows"]
    with np.load(CLIP / "hamer.npz", allow_pickle=False) as z:
        if (
            list(z["files"]) != [r["file"] for r in rows]
            or str(z["sha"])
            != hashlib.sha256(np.load(CLIP / "input.npy").tobytes()).hexdigest()
        ):
            raise ValueError("多视角示例的预测和图像顺序不匹配")
        verts = z["v"]
    images = []
    for row in rows:
        raw = (CLIP / row["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("示例图像校验失败")
        images.append(jpeg(cv2.imdecode(np.frombuffer(raw, np.uint8), 1)))
    return {
        "side": d["side"],
        "mano_vertices": verts,
        "fps": 10,
        "images": images,
        "camera_id": [r["camera"] for r in rows],
        "sync_id": [r["frame"] for r in rows],
        "camera_to_world": [d["extr"][r["camera"]] for r in rows],
    }


def tensor(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float32)


def array(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def pack(x):
    return array(x).astype(float).round(8).tolist()


def sample_path(index):
    if not 0 <= index < len(SAMPLES):
        raise ValueError("Invalid gallery index")
    return FREIHAND or LOCAL / "metric/finish83/fh/ua" / f"{SAMPLES[index]:06}.npz"


def sample(index):
    path = sample_path(index)
    key = f"{SAMPLES[index]:08d}"
    if FREIHAND:
        raw, camera = photo_record(path, SAMPLES[index])
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (224, 224):
            raise ValueError("Expected a 224 x 224 FreiHAND photo")
        K = np.asarray(camera, dtype=float)
    else:
        # The original gallery cached resized pixels with the 224px camera.
        with np.load(path, allow_pickle=False) as z:
            if str(z["ids"][0]) != key:
                raise ValueError("FreiHAND sample ID mismatch")
            image = z["sample"][:, :, ::-1].copy()
            K = z["K"][0].astype(float)
            K[:2] *= np.array(image.shape[:2][::-1])[:, None] / 224
    return image, K[[0, 1, 0, 1], [0, 1, 2, 2]], key


def photo_models():
    return [key for key in NAMES[1:] if (path := model_path(key)) and path.is_file()]


class Engine:
    def __init__(self, detector=None):
        self.detector = detector
        self.models = {}
        self.net = None
        self.rtm_device = None
        self.photo_predictor = None
        self.video_predictor = native_video.VideoPredictor()
        self.priors = {}

    def model(self, side):
        if side not in ("right", "left"):
            raise ValueError("未知手别")
        if side not in self.models:
            p = MODELS / f"MANO_{side.upper()}.pkl"
            if not p.is_file():
                raise ValueError(f"请设置 MANO_DIR 并提供授权模型 {p.name}")
            small, full = [manoify.Mano(p, pose_dim=n).to(DEVICE) for n in (30, 45)]
            self.models[side] = small, full, Crossings(full.layer)
        return self.models[side]

    def detect(self, image, side):
        mode = devices.policy("RTM")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if side == "left":
            rgb = rgb[:, ::-1].copy()
        s = 256 / len(rgb)
        crop = cv2.warpAffine(rgb, np.array([[s, 0, 0], [0, s, 0]]), (256, 256))
        x = (
            ((crop.astype(float) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375])
            .transpose(2, 0, 1)
            .astype("f")
        )

        def forward(target):
            if self.net is None or target == "cpu" and self.rtm_device == "cuda":
                self.net = _rtm_session(RTM, cuda=target == "cuda")
            self.rtm_device = (
                "cuda"
                if self.net.get_providers()[0] == "CUDAExecutionProvider"
                else "cpu"
            )
            if mode == "cuda" and self.rtm_device != "cuda":
                raise RuntimeError(
                    "RTMPose 需要可用的 ONNX Runtime CUDAExecutionProvider"
                )
            return simcc(self.net, x[None])[0]

        points, _ = devices.infer(mode, forward)
        points[:, :2] *= len(rgb)
        if side == "left":
            points[:, 0] = len(rgb) - 1 - points[:, 0]
        return points

    def photo(self, raw, opts, update, tic):
        name, side = opts["predictor"], opts["side"]
        if opts.get("video") or name not in photo_models():
            raise ValueError("请选择已配置的单图模型")
        if name in ("hamer", "wilor", "a2j") and side != "right":
            raise ValueError("此模型只支持右手，左手可使用 RTMPose")
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("图片解码失败")
        h, w = im.shape[:2]
        x, y, a, b = opts.get("roi", [0, 0, 1, 1])
        if not (0 <= x < x + a <= 1.001 and 0 <= y < y + b <= 1.001):
            raise ValueError("手框尺寸无效")
        box = (w * x, h * y, w * (x + a), h * (y + b))
        _, model, _ = self.model(side)
        update(10, "准备单图推理模型")
        joints = name == "a2j"
        camera = None
        if joints:
            camera = opts.get("camera", [1.2 * max(w, h)] * 2 + [w / 2, h / 2])

        def forward(target):
            cached = self.photo_predictor
            if (
                cached is None
                or cached.name != name
                or cached.model is not model
                or cached.device != target
            ):
                self.photo_predictor = cached = None
                self.photo_predictor = manoify.load_predictor(
                    name, model=model, device=target
                )
            update(30, "手部三维推理 · " + target.upper())
            return self.photo_predictor(im[:, :, ::-1], box=box, camera=camera)

        prediction, _ = devices.infer(devices.policy("PHOTO"), forward)
        update(65, "转换为 MANO")
        result = manoify.fit(prediction, model=model, mode="auto")
        native = result["route"]["method"] == "replay"
        if joints:
            _, _, target, _ = observations(prediction, opts)
        else:
            target = result["vertices_m"] if native else prediction["mano_vertices"]
        scale = min(1, 720 / max(h, w))
        preview = cv2.resize(im, (max(1, round(w * scale)), max(1, round(h * scale))))
        frame = {
            "index": 0,
            "image": jpeg(preview),
            "mapping": None,
            "camera": camera,
            "points": pack(target[0]),
        }
        for key in ("pose", "shape", "rotation", "translation_m"):
            frame[key] = pack(result[key][0])
        base = {
            "side": side,
            "name": Path(opts["name"]).name,
            "kind": "3d" if joints else "mesh",
            "algorithm": "MANO45 回放"
            if native
            else "3D Joint LM"
            if joints
            else "Mesh LM",
            "predictor": name,
            "coordinate_frame": "camera_estimated_depth"
            if joints
            else "wrist_relative"
            if native or name == "graphormer"
            else "model",
            "steps": 0 if native else 15 if joints else 20,
            "detector": "A2J-Transformer+" if joints else name,
            "fps": 0,
            "calibrated": joints and "camera" in opts,
            "frames": [frame],
            "trace": [],
            "faces": model.layer.faces.astype(int).tolist(),
        }
        if joints:
            frame["source_wh"] = [w, h]
        self.decode(base, [frame])
        base["seconds"] = time.perf_counter() - tic
        return base

    def media(self, raw, opts, update):
        from .video import HandTrack, usable

        native = opts.get("video") and opts.get("predictor", "rtmpose") != "rtmpose"
        if native and opts["predictor"] not in native_video.configured():
            raise ValueError("所选视频姿态模型未配置")
        if not native and not RTM.is_file():
            raise ValueError("图片和视频需要设置 RTM_HAND 指向 RTMPose 手部 ONNX 模型")

        side = opts["side"]
        stride = int(opts.get("stride", 1))
        method = opts.get("tracking", "wilor") if opts.get("video") else "fixed"
        track = None
        sampled = 0
        if method != "fixed":
            if self.detector is None:
                from .detection import HandDetector

                self.detector = HandDetector()
            if method not in self.detector.available():
                raise ValueError("未配置该视频检测器，请改用固定框")
            track = HandTrack(side, opts.get("roi"))
        elif side not in ("left", "right"):
            raise ValueError("固定框模式需要指定左右手")
        fps = 0
        if stride not in range(1, 121):
            raise ValueError("采样间隔需在 1–120 帧之间")
        capture = nullcontext()
        known = opts.get("camera")
        if opts.get("sample") is not None:
            im, known, key = sample(int(opts["sample"]))
            opts["name"] = "FreiHAND_" + key + ".jpg"
        elif opts.get("video"):
            capture = open_video(raw, opts["name"])
        else:
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError("图片解码失败")
        rows, images, indices, transforms, cameras = [], [], [], [], []
        patches = []
        network_inputs = []
        times, missed = [], []
        with capture as cap:
            if cap is not None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                if not np.isfinite(fps) or fps <= 0:
                    fps = 30
            for idx in range(stride * LIMIT + 1):
                if cap is not None:
                    if not cap.grab():
                        break
                    times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                    if idx % stride:
                        continue
                    if sampled >= LIMIT:
                        raise ValueError("采样后超过 256 帧，请增大采样间隔或截短视频")
                    ok, im = cap.retrieve()
                    if not ok:
                        raise ValueError(f"视频第 {idx} 帧解码失败")
                h, w = im.shape[:2]
                sampled += 1
                if track:
                    if sampled % 4 == 1:
                        update(
                            3
                            + int(
                                21
                                * idx
                                / max(idx, cap.get(cv2.CAP_PROP_FRAME_COUNT), 1)
                            ),
                            f"检测与跟踪 · 源帧 {idx} · 已命中 {len(patches)}",
                        )
                    roi = track.match(self.detector.detect(im, method), (w, h))
                    if roi is None:
                        missed.append(idx)
                        continue
                else:
                    roi = opts.get("roi", [0, 0, 1, 1])
                x, y, a, b = roi
                if not (
                    0 <= x < 1
                    and 0 <= y < 1
                    and 0.001 < a <= 1
                    and 0.001 < b <= 1
                    and x + a <= 1.001
                    and y + b <= 1.001
                ):
                    raise ValueError("手框尺寸无效")
                size = max(w * a, h * b)
                ox, oy = (x + a / 2) * w - size / 2, (y + b / 2) * h - size / 2
                L = min(512, max(160, round(size)))
                s = L / size
                affine = np.array([[s, 0, -ox * s], [0, s, -oy * s]])
                patch = cv2.warpAffine(im, affine, (L, L), borderValue=(32, 32, 32))
                if native:
                    network_inputs.append(
                        native_video.prepare(
                            opts["predictor"], im, [ox, oy, ox + size, oy + size]
                        )
                    )
                fx, fy, cx, cy = (
                    known
                    if known is not None
                    else [1.2 * max(w, h)] * 2 + [w / 2, h / 2]
                )
                cameras.append([fx * s, fy * s, (cx - ox) * s, (cy - oy) * s])
                mapping = {"source_wh": [w, h], "source_to_crop": affine.tolist()}
                if cap is not None:
                    # Keep a bounded display copy from the same decode as the crop.
                    ratio = min(1, 640 / max(w, h))
                    preview = im
                    if ratio < 1:
                        dims = max(1, round(w * ratio)), max(1, round(h * ratio))
                        preview = cv2.resize(im, dims, interpolation=cv2.INTER_AREA)
                    mapping.update(preview=jpeg(preview), crop_pixels=L)
                transforms.append(mapping)
                patches.append(patch)
                indices.append(idx)
                if cap is None:
                    break

        if not sampled:
            raise ValueError("没有可解码的视频帧")
        if track:
            side = track.inferred
        keep = []
        for i, patch in enumerate(patches):
            if native:
                keep.append(i)
                images.append(jpeg(patch))
                continue
            if cap is not None and i % 8 == 0:
                update(
                    25 + int(9 * i / len(patches)),
                    f"提取关键点 · {i + 1}/{len(patches)}",
                )
            points = self.detect(patch, side)
            if cap is not None and not usable(points):
                continue
            keep.append(i)
            rows.append(points)
            images.append(jpeg(patch))
        if not keep:
            raise ValueError("未找到可拟合的手，请更换检测器、确认手别或手动画框")
        if cap is not None:
            mode = opts.get("videoFit", "temporal")
            if native:
                if mode not in native_video.MODES:
                    raise ValueError("无效的原生视频模式")
                if len(keep) < 3:
                    mode = "direct"
            elif mode not in ("independent", "shared", "temporal"):
                raise ValueError("无效视频拟合模式")
            elif len(rows) < 2:
                mode = "independent"
            elif len(rows) < 3 and mode == "temporal":
                mode = "shared"
            opts["sequence"] = {
                "method": method,
                "sampled": sampled,
                "stride": stride,
                "mode": mode,
                "missed": sampled - len(patches),
            }
            indices = [indices[i] for i in keep]
            states = ["skip"] * len(times)
            states[::stride] = ["invalid"] * sampled
            for i in missed:
                states[i] = "miss"
            for i in indices:
                states[i] = "fit"
            pts = np.array(times) - times[0]
            timed = bool(np.isfinite(pts).all() and (np.diff(pts) > 0).all())
            opts["timeline"] = {
                "fps": fps,
                "timed": timed,
                "seconds": (pts if timed else np.arange(len(times)) / fps).tolist(),
                "states": states,
            }
            transforms = [transforms[i] for i in keep]
            cameras = [cameras[i] for i in keep]
        opts.update(
            fps=fps / stride,
            indices=indices,
            calibrated=known is not None,
            transforms=transforms,
        )
        if native:
            return side, "native", network_inputs, None, images
        return side, "2d", np.stack(rows), np.array(cameras, dtype="f"), images

    def native_sequence(self, side, inputs, images, opts, update, tic):
        _, model, cross = self.model(side)
        seq = opts["sequence"]
        name = opts["predictor"]
        mode = seq["mode"]
        seed = self.video_predictor.predict(name, inputs, model, update)
        ids = opts["indices"]
        target, _ = native_video.geometry(model, *seed)
        points = torch.cat([target / 1000, torch.ones_like(target[:, :, :1])], dim=2)
        result, _ = native_video.solve(
            model, cross, seed, mode, ids, seq["stride"], update
        )
        zero = target.new_zeros(len(ids), 3)
        base = {
            "side": side,
            "kind": "3d",
            "predictor": name,
            "name": Path(opts["name"]).name,
            "detector": native_video.NAMES[name],
            "algorithm": native_video.MODES[mode],
            "steps": 0 if mode == "direct" else 80,
            "calibrated": False,
            "coordinate_frame": "wrist_relative",
            "faces": model.layer.faces.astype(int).tolist(),
            "sequence": seq,
            "timeline": opts["timeline"],
            "fps": opts["fps"],
            "trace": [],
            "_initial": [array(z).tolist() for z in (*seed, zero)],
        }
        update(93, "核对三维关节与自穿插")
        frames = []
        for i, index in enumerate(ids):
            frames.append(
                {
                    "index": index,
                    "image": images[i],
                    "mapping": opts["transforms"][i],
                    "camera": None,
                    "points": pack(points[i]),
                    "pose": pack(result[0][i]),
                    "shape": pack(result[1][i]),
                    "rotation": pack(result[2][i]),
                    "translation_m": [0.0, 0.0, 0.0],
                }
            )
        for i in range(0, len(ids), 32):
            self.decode(base, frames[i : i + 32])
        base.update(frames=frames, seconds=round(time.perf_counter() - tic, 3))
        return base

    def multi(self, d, side, verts, opts, update, tic):
        from manoify.multiview import fit_prepared_mesh, prepare_views

        _, m, _ = self.model(side)
        views = {k: d[k] for k in ("camera_id", "sync_id", "camera_to_world")}
        views["hand_id"] = ["track"] * len(verts)
        route = {"sequence": "smooth"}
        update(18, "同步机位与对齐腕部")
        prepared = prepare_views(m, {"mano_vertices": verts, "unit": "m"}, views, route)
        update(42, "融合、共享手型与弱时序优化")
        z = fit_prepared_mesh(m, prepared, steps=20)
        base = {
            "kind": "mesh",
            "multi": True,
            "side": side,
            "name": Path(opts["name"]).name,
            "fps": float(d.get("fps", 10)),
            "detector": "HaMeR" if opts.get("clip") else "多视角",
            "calibrated": True,
            "faces": m.layer.faces.astype(int).tolist(),
            "algorithm": "LM + L-BFGS",
            "steps": 20,
            "trace": [],
        }
        frames = []
        for i, rows in enumerate(route["input_rows"]):
            f = {
                "index": d["sync_id"][rows[0]],
                "points": pack(prepared["mano_vertices"][i]),
                "image": None,
                "pose": pack(z["pose"][i]),
                "shape": pack(z["shape"][i]),
                "rotation": pack(z["rotation"][i]),
                "translation_m": pack(z["translation_m"][i]),
                "camera": None,
                "views": [
                    {
                        "camera": str(d["camera_id"][j]),
                        "r": pack(d["camera_to_world"][j]),
                        "image": d["images"][j] if opts.get("clip") else None,
                    }
                    for j in rows
                ],
            }
            frames.append(f)
        update(92, "检查多视角拟合结果")
        for i in range(0, len(frames), 32):
            self.decode(base, frames[i : i + 32])
        base.update(frames=frames, seconds=round(time.perf_counter() - tic, 3))
        from .calibration import attach_input_scene, attach_sample_scene

        if opts.get("clip"):
            attach_sample_scene(CLIP, base)
        else:
            attach_input_scene(d, base)
        return base

    def restore(self, d, side, kind, x, K, opts, tic):
        _, full, _ = self.model(side)
        if not 0 < len(d["pose"]) == len(x):
            raise ValueError("参数和观测数量不一致")
        manoify.replay_mano45(full, d)
        base = {
            "side": side,
            "kind": kind,
            "name": Path(opts["name"]).name,
            "detector": "已保存",
            "algorithm": "参数回放",
            "steps": 180,
            "faces": full.layer.faces.astype(int).tolist(),
            "calibrated": bool(d.get("calibrated", True)),
            "fps": float(d.get("fps", 0)),
            "trace": [],
            "coordinate_frame": d.get("coordinate_frame", "input"),
        }
        if d.get("predictor") in (*NAMES, *native_video.NAMES):
            base["predictor"] = d["predictor"]
            base["detector"] = d["predictor"]
        if "video_mode" in d and kind in ("2d", "3d"):
            mode = d["video_mode"]
            method = d["video_method"]
            modes = ("temporal", "shared", "independent")
            if kind == "3d":
                if base.get("predictor") not in native_video.NAMES or not (
                    base["coordinate_frame"] == "wrist_relative"
                    or (
                        base["coordinate_frame"] == "camera"
                        and K is not None
                        and "object_to_camera" in d
                        and d.get("observation_frame") == "wrist_relative"
                    )
                ):
                    raise ValueError("缺少原生视频的模型或腕相对坐标信息")
                modes = native_video.MODES
                base["detector"] = native_video.NAMES[base["predictor"]]
            if mode not in modes or method not in (
                "wilor",
                "mediapipe",
                "fixed",
            ):
                raise ValueError("视频处理模式无效")
            sequence = {
                "mode": mode,
                "method": method,
                **{k: int(d["video_" + k]) for k in ("stride", "sampled", "missed")},
            }
            ids = np.asarray(d["frame_ids"])
            if (
                ids.shape != (len(x),)
                or sequence["stride"] not in range(1, 121)
                or not len(x) <= sequence["sampled"] <= LIMIT
                or (np.diff(ids) <= 0).any()
            ):
                raise ValueError("视频帧号或采样信息无效")
            base["sequence"] = sequence
        rows = []
        for i, obs in enumerate(x):
            mapping = (
                {k: d[k][i] for k in ("source_wh", "source_to_crop")}
                if "source_wh" in d
                else None
            )
            f = {
                "index": int(d["frame_ids"][i]) if "frame_ids" in d else i,
                "image": None,
                "mapping": mapping,
                "camera": pack(K[i]) if K is not None else None,
                "points": pack(obs),
            }
            f.update(
                {
                    k: pack(d[k][i])
                    for k in ("pose", "shape", "rotation", "translation_m")
                }
            )
            rows.append(f)
        for i in range(0, len(rows), 32):
            self.decode(base, rows[i : i + 32])
        base.update(frames=rows, seconds=round(time.perf_counter() - tic, 3))
        from .interaction import restore

        restore(base, d)
        return base

    def predict(self, raw, opts, update):
        stages = {}
        data = self._predict(raw, opts, update, stages)
        data["devices"] = {**stages, "MANO": DEVICE}
        return data

    def _predict(self, raw, opts, update, stages):
        tic = time.perf_counter()
        update(2, "读取输入")
        ext = Path(opts["name"]).suffix.lower()
        if opts.get("clip") or ext in (".json", ".npz", ".obj"):
            d = multi_sample() if opts.get("clip") else read_data(raw, ext)
            side, kind, x, K = observations(d, opts)
            if d.get("format") == "manoify.mano45.v1":
                return self.restore(d, side, kind, x, K, opts, tic)
            if kind == "mesh" and "camera_to_world" in d:
                return self.multi(d, side, x, opts, update, tic)
            images = [None] * len(x)
            opts.update(calibrated=True, fps=float(d.get("fps", 0)))
        elif not opts.get("video") and opts.get("predictor", "rtmpose") != "rtmpose":
            data = self.photo(raw, opts, update, tic)
            stages["姿态"] = self.photo_predictor.device
            return data
        else:
            self.photo_predictor = None
            side, kind, x, K, images = self.media(raw, opts, update)
            if opts.get("video") and opts.get("tracking", "wilor") != "fixed":
                stages["检测"] = self.detector.device
            if kind == "native":
                data = self.native_sequence(side, x, images, opts, update, tic)
                video = self.video_predictor
                stages["姿态缓存" if video.cache_hit else "姿态"] = video.device
                return data
            stages["关键点"] = self.rtm_device
        return self.solve(side, kind, x, K, images, opts, update, tic)

    def solve(self, side, kind, x, K, images, opts, update, tic):
        sequence = opts.get("sequence")
        update(35 if sequence else 15, "几何初始化")
        small, full, _ = self.model(side)
        n = len(x)
        frames = []
        for i in range(n):
            frames.append(
                {
                    "image": images[i],
                    "index": opts.get("indices", list(range(n)))[i],
                    "points": pack(x[i]),
                    "camera": pack(K[i]) if K is not None else None,
                    "mapping": opts["transforms"][i]
                    if opts.get("transforms")
                    else None,
                }
            )
        faces = full.layer.faces.astype(int).tolist()
        base = {
            "side": side,
            "kind": kind,
            "name": Path(opts["name"]).name,
            "detector": "RTMPose" if images[0] else "导入观测",
            "fps": opts.get("fps", 0),
            "calibrated": opts.get("calibrated", True),
            "faces": faces,
        }
        trace = []
        if kind == "2d":
            steps = int(opts.get("steps", 180))
            if steps not in (60, 120, 180, 300):
                raise ValueError("无效迭代步数")
            base.update(algorithm="Adam", steps=steps)

            candidates = first = None
            if sequence:
                base["sequence"] = sequence
                base["detector"] = {
                    "fixed": "固定框",
                    "wilor": "WiLoR",
                    "mediapipe": "MediaPipe",
                }[sequence["method"]] + " + RTMPose"

            # Preserve step zero before Adam mutates the parameters in place.
            @torch.no_grad()
            def observe(step, loss, q, b, r, t):
                nonlocal candidates, first
                if sequence:
                    if step == 0 and opts.get("timeline"):
                        first = tuple(x.clone() for x in (q, b, r, t))
                    if step % 10 == 0:
                        update(
                            35 + int(33 * step / steps), f"逐帧初始化 · {step}/{steps}"
                        )
                    if step == steps:
                        candidates = (loss, q, b, r, t)
                    return
                if step % max(1, steps // 30):
                    return
                select = slice(0, None, n)
                z = (q[select] @ full.initial_basis, b[select], r[select], t[select])
                j, v = full.geometry(z[0], z[1])
                v = v @ z[2].mT + z[3][:, None]
                j = j @ z[2].mT + z[3][:, None]
                costs = array(loss[select])
                cand = [
                    {
                        "step": step,
                        "loss": float(costs[k]) if np.isfinite(costs[k]) else 1e8,
                        "j": pack(j[k]),
                        "v": pack(v[k]),
                    }
                    for k in range(len(j))
                ]
                trace.append(cand)
                update(
                    16 + int(76 * step / steps),
                    f"拟合中 · {step} / {steps}",
                    base,
                    frames[0],
                    cand[int(costs.argmin())],
                )

            z = manoify.fit(small, x, K, steps=steps, on_iteration=observe)
            if sequence and first is not None:
                loss, _, _, _, _ = candidates
                branch = loss.reshape(-1, n).argmin(0) * n + torch.arange(
                    n, device=loss.device
                )
            if sequence and sequence["mode"] != "independent":
                from .video import continuous_seed, refine_sequence

                temporal = sequence["mode"] == "temporal"
                if temporal:
                    seed, branch = continuous_seed(
                        small,
                        candidates,
                        np.diff(opts["indices"]) / sequence["stride"],
                        return_indices=True,
                    )
                else:
                    seed = tuple(
                        z[k] for k in ("pose", "shape", "rotation", "translation_m")
                    )
                z = refine_sequence(
                    small,
                    x,
                    K,
                    seed,
                    opts["indices"],
                    sequence["stride"],
                    temporal,
                    update,
                )
                base["algorithm"] = "Adam + 时序" if temporal else "Adam + 共享"
                base["steps"] = steps
            q = z["pose"] @ full.initial_basis
            if first is not None:
                base["timeline"] = opts["timeline"]
                q0, b0, r0, t0 = (u[branch] for u in first)
                base["_initial"] = [
                    pack(x) for x in (q0 @ full.initial_basis, b0, r0, t0)
                ]
            if trace:
                win = int(np.argmin([c["loss"] for c in trace[-1]]))
                trace = [a[win] for a in trace]
                np.testing.assert_allclose(
                    trace[-1]["j"], array(z["joints_m"][0]), atol=2e-6
                )
        elif kind == "3d":
            base.update(algorithm="LM", steps=30)
            update(30, "三维关节拟合")
            z = manoify.fit_3d(full, x, solver="lm", pca_init_steps=15, steps=15)
            q = z["pose"]
        else:
            base.update(algorithm="Mesh LM", steps=20)
            update(30, "顶点对应拟合")
            z = manoify.fit_mesh(full, x, steps=20)
            q = z["pose"]
        update(94, "解码网格与检查穿插")
        for i, f in enumerate(frames):
            f.update(
                pose=pack(q[i]),
                shape=pack(z["shape"][i]),
                rotation=pack(z["rotation"][i]),
                translation_m=pack(z["translation_m"][i]),
            )
        for i in range(0, n, 32):
            self.decode(base, frames[i : i + 32])
        base.update(
            frames=frames, trace=trace, seconds=round(time.perf_counter() - tic, 3)
        )
        return base

    @torch.no_grad()
    def decode(self, base, frames):
        side, kind = base["side"], base["kind"]
        _, m, cross = self.model(side)
        q, b, r, t = [
            tensor([f[k] for f in frames])
            for k in ("pose", "shape", "rotation", "translation_m")
        ]
        j, v = m.geometry(q, b)
        j = j @ r.mT + t[:, None]
        v = v @ r.mT + t[:, None]
        if not torch.isfinite(v).all():
            raise ValueError("生成了无效网格")
        excess = excess_deg(local_angles(m.layer, q, b)[0]).amax((1, 2, 3))
        length, (ix, a, c, _) = cross(v, return_contacts=True)
        for i, f in enumerate(frames):
            p = np.array(f["points"])
            J, V = array(j[i]), array(v[i])
            if kind == "2d":
                k = np.asarray(f["camera"])
                if J[:, 2].min() <= 0:
                    raise ValueError("手部在相机后方，请检查相机或位移")
                pred = J[:, :2] / J[:, 2:] * k[:2] + k[2:]
            elif (
                kind == "3d"
                and base.get("sequence")
                and base.get("coordinate_frame") == "camera"
            ):
                if J[:, 2].min() <= 0:
                    raise ValueError("手部在相机后方，请检查相机或位移")
                pred = (J - J[:1]) * 1000
            else:
                pred = (J if kind == "3d" else V) * 1000
            target = p[:, :2] if kind == "2d" else p[:, :3] * 1000
            err = np.linalg.norm(target - pred, axis=1)
            weight = np.ones(len(err)) if kind == "mesh" else p[:, -1]
            f.update(
                j=pack(J),
                v=pack(V),
                errors=pack(err),
                mean=float(np.average(err, weights=weight)),
                contacts=torch.unique(torch.cat([a[ix == i], c[ix == i]])).tolist(),
                crossing=float(length[i].sum()),
                excess=float(excess[i]),
            )

    def contact_poses(self, side, frames):
        _, m, _ = self.model(side)
        if side not in self.priors:
            poses = tensor(np.load(TRAIN, allow_pickle=False))
            if side == "left":
                poses = poses * tensor([1, -1, -1] * 15)
            self.priors[side] = manoify.fit_prior(m, poses, scale=0.8)
        q, b, r, t = [
            tensor([f[k] for f in frames])
            for k in ("pose", "shape", "rotation", "translation_m")
        ]
        j = tensor([f["j"] for f in frames])
        obs = torch.cat((j, torch.ones_like(j[..., :1])), 2)
        return manoify.refine_contacts(
            m, q, b, r, t, obs, self.priors[side], mode="annotation"
        )[0]

    def edit(self, base, i, changes):
        if base.get("sequence") and base["kind"] == "3d" and "translation_m" in changes:
            raise ValueError("腕相对视频不提供相机位移")
        if "shape" in changes and base.get("sequence", {}).get(
            "mode", "independent"
        ) not in ("independent", "smooth", "direct"):
            raise ValueError("共享手型已锁定，不能单独修改一帧")
        old = base["frames"][i]
        f = dict(old)
        for key, n in [("pose", 45), ("shape", 10), ("translation_m", 3)]:
            if key in changes:
                a = np.array(changes[key], dtype=float)
                if a.shape != (n,) or not np.isfinite(a).all() or abs(a).max() > 50:
                    raise ValueError("参数范围错误")
                f[key] = a.tolist()
        side = base["side"]
        if "rotate" in changes:
            from scipy.spatial.transform import Rotation

            rot = Rotation.from_euler(
                "xyz", changes["rotate"], degrees=True
            ).as_matrix()
            f["rotation"] = pack(rot @ np.array(f["rotation"]))
        if changes.get("refine"):
            f["pose"] = pack(self.contact_poses(side, [f])[0])
        self.decode(base, [f])
        return f
