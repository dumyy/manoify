"""Workbench observation parsing and MANO45 file exchange, independent of HTTP."""

import io
import json
import zipfile

import numpy as np

LIMIT = 256


def hands(a, size, widths):
    x = np.asarray(a, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    if (
        x.ndim != 3
        or x.shape[1] != size
        or x.shape[2] not in widths
        or not 0 < len(x) <= LIMIT
    ):
        raise ValueError(
            f"输入需包含 1–{LIMIT} 帧，每帧 {size} 点，坐标维度为 {widths}"
        )
    if not np.isfinite(x).all():
        raise ValueError("无效点请用全零坐标和零置信度表示")
    return x


def read_data(raw, suffix):
    if suffix == ".npz":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sum(i.file_size for i in z.infolist()) > 64 * 1024**2:
                raise ValueError("NPZ 解压后超过 64 MB")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            return {k: z[k].tolist() for k in z.files}
    if suffix == ".obj":
        rows = [
            line.split()[1:4]
            for line in raw.decode().splitlines()
            if line.startswith("v ")
        ]
        return {"mano_vertices": rows}
    obj = json.loads(raw)
    if isinstance(obj, list):
        return {"points": obj}
    return obj


def observations(d, opts):
    kind = next(
        (k for k in ("points", "joints_2d", "joints_3d", "mano_vertices") if k in d),
        None,
    )
    if not kind:
        raise ValueError("需要 points、joints_2d、joints_3d 或 mano_vertices")
    side = d.get("side", opts["side"])
    dim = 2 if kind in ("points", "joints_2d") else 3
    mesh = kind == "mano_vertices"
    x = hands(d[kind], 778 if mesh else 21, (3,) if mesh else (dim, dim + 1))
    if not mesh and x.shape[-1] == dim:
        x = np.concatenate((x, np.ones_like(x[:, :, :1])), 2)
    if not mesh and ((x[:, :, -1] < 0) | (x[:, :, -1] > 1)).any():
        raise ValueError("置信度需在 0 到 1 之间")
    cams = None
    if dim == 2 or (
        kind == "joints_3d"
        and "camera" in d
        and (d.get("predictor") == "a2j" or "video_mode" in d)
    ):
        k = d.get("camera", opts.get("camera"))
        if k is None:
            raise ValueError(
                "二维点需要 camera 内参 [fx,fy,cx,cy]，请在导入时填写或随文件提供"
            )
        cams = np.broadcast_to(np.asarray(k, dtype="f"), (len(x), 4)).copy()
        if not np.isfinite(cams).all() or (cams[:, :2] <= 0).any():
            raise ValueError("无效的相机内参")
    if dim == 3:
        unit = d.get("unit", opts.get("unit", "m"))
        if unit not in ("mm", "m"):
            raise ValueError("三维单位需为 m 或 mm")
        if unit == "mm":
            x[:, :, :3] /= 1000
    return side, "mesh" if mesh else f"{dim}d", x, cams


def dump(data):
    return json.dumps(
        data, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def export(data, ext, idx):
    frames = data["frames"]
    if ext == "obj":
        f = frames[idx]
        v = [f"v {x:.8f} {y:.8f} {z:.8f}" for x, y, z in f["v"]]
        tris = [f"f {x + 1} {y + 1} {z + 1}" for x, y, z in data["faces"]]
        return ("# Manoify / metres\n" + "\n".join(v + tris) + "\n").encode()
    obj = {
        "format": "manoify.mano45.v1",
        "side": data["side"],
        "fps": data["fps"],
        "frame_ids": [f["index"] for f in frames],
        "source": data["name"],
        "calibrated": data["calibrated"],
        "coordinate_frame": "wrist_relative_world_axes"
        if data.get("multi")
        else ("camera" if data["kind"] == "2d" else "input"),
        "error_unit": "px" if data["kind"] == "2d" else "mm",
        "unit": "m",
    }
    if data.get("sequence"):
        obj.update({"video_" + key: value for key, value in data["sequence"].items()})
    if data.get("interaction"):
        obj.update(
            {"interaction_" + key: value for key, value in data["interaction"].items()}
        )
    if data.get("tool"):
        tool = data["tool"]
        obj.update(
            object_vertices_m=tool["points"],
            object_faces=tool["faces"],
            object_to_camera=tool["poses"],
        )
    if data.get("grip"):
        # Sparse trajectories. Each contact segment has its own local frame.
        obj.update(grip_frame_ids=[], grip_segment=[], grip_to_input=[])
        for segment, g in enumerate(data["grip"]):
            for offset, pose in enumerate(g["poses"]):
                obj["grip_frame_ids"].append(frames[g["start"] + offset]["index"])
                obj["grip_segment"].append(segment)
                obj["grip_to_input"].append(pose)
    for name, src in [
        ("pose", "pose"),
        ("shape", "shape"),
        ("rotation", "rotation"),
        ("translation_m", "translation_m"),
        ("mean_error", "mean"),
        ("crossing_mm", "crossing"),
        ("joints_m", "j"),
        ("vertices_m", "v"),
    ]:
        obj[name] = [f[src] for f in frames]
    kind = data["kind"]
    key = {"2d": "points", "3d": "joints_3d", "mesh": "mano_vertices"}[kind]
    if data.get("coordinate_frame"):
        obj["coordinate_frame"] = data["coordinate_frame"]
    if data.get("predictor"):
        obj["predictor"] = data["predictor"]
    obj[key] = [f["points"] for f in frames]
    if (
        kind == "3d"
        and data.get("predictor") == "a2j"
        and frames[0].get("camera") is not None
    ):
        obj["camera"] = [f["camera"] for f in frames]
    if kind == "3d" and data.get("tool"):
        obj["observation_frame"] = "wrist_relative"
    if kind == "2d" or (kind == "3d" and data.get("tool")):
        obj["camera"] = [f["camera"] for f in frames]
        if frames[0]["mapping"]:
            for k in ("source_wh", "source_to_crop"):
                obj[k] = [f["mapping"][k] for f in frames]
    if ext == "json":
        return dump(obj)
    if ext == "npz":
        buf = io.BytesIO()
        np.savez_compressed(buf, faces=np.array(data["faces"], dtype=np.int32), **obj)
        return buf.getvalue()
    raise ValueError("未知格式")
