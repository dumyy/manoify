"""Camera geometry for the viewport, independent of the fitting objective."""

import json
import tarfile
from collections import defaultdict

import numpy as np


def attach_sample_scene(clip, result):
    """Recover full sensor calibration and reference wrist after fitting is complete."""
    root = clip.parents[1]
    archive = root / "dex38/cal-000"
    meta = root / "prep63/dex7-sequences.json"
    refs = clip / "ref.npz"
    if not all(p.is_file() for p in (archive, meta, refs)):
        return
    import yaml

    seq = json.loads((clip / "rows.json").read_bytes())
    path = json.loads(meta.read_bytes())[seq["sequence"]]["calibration"][0]
    used = sorted({r["camera"] for r in seq["rows"]})
    serials = used + sorted(set(seq["extr"]) - set(used))
    with tarfile.open(archive) as files:

        def read(name):
            src = files.extractfile("calibration/" + name + ".yml").read()
            return yaml.safe_load(src.replace(b"!!python/tuple", b""))

        ext = read(path)["extrinsics"]
        cameras = {}
        for name in serials:
            K = read(f"intrinsics/{name}_640x480")["color"]
            E = np.array(ext[name]).reshape(3, 4)
            if not np.allclose(seq["extr"][name], E[:, :3], atol=1e-6):
                raise ValueError("机位旋转与标定不一致")
            cameras[name] = {
                "id": name,
                "r": E[:, :3].tolist(),
                "center": E[:, 3].tolist(),
                "k": [K[x] for x in ("fx", "fy", "ppx", "ppy")],
                "size": [640, 480],
            }
    with np.load(refs, allow_pickle=False) as z:
        wrists = z["j"][:, 0]
    loc = defaultdict(list)
    crops = {}
    for row, wrist in zip(seq["rows"], wrists, strict=True):
        cam = cameras[row["camera"]]
        loc[row["frame"]].append(np.array(cam["r"]) @ wrist + cam["center"])
        crops[row["frame"], row["camera"]] = row["box"]
    for f in result["frames"]:
        positions = np.stack(loc[f["index"]])
        if np.ptp(positions, axis=0).max() > 1e-4:
            raise ValueError("多视角腕部参考坐标不一致")
        f["display_origin"] = positions.mean(0).tolist()
        for view in f["views"]:
            view["box"] = crops[f["index"], view["camera"]]
    result["scene"] = {"cameras": list(cameras.values()), "anchor": "reference"}


def attach_input_scene(d, result):
    """Optional per-observation calibration for a fixed multi-camera rig."""
    keys = ("camera_center_m", "camera", "image_wh", "wrist_world_m")
    if not all(k in d for k in keys):
        return
    n = len(d["sync_id"])
    arrays = [
        np.broadcast_to(np.array(d[k], float), (n, width))
        for k, width in zip(keys, (3, 4, 2, 3), strict=True)
    ]
    if (
        not all(np.isfinite(a).all() for a in arrays)
        or (arrays[1][:, :2] <= 0).any()
        or (arrays[2] <= 0).any()
    ):
        raise ValueError("无效相机参数")
    rigs = {}
    wrists = {}
    for i, (center, k, size, anchor) in enumerate(zip(*arrays, strict=True)):
        name = str(d["camera_id"][i])
        t = d["sync_id"][i]
        cam = {
            "id": name,
            "r": d["camera_to_world"][i],
            "center": center.tolist(),
            "k": k.tolist(),
            "size": size.tolist(),
        }
        if rigs.setdefault(name, cam) != cam or not np.allclose(
            wrists.setdefault(t, anchor), anchor, atol=1e-5
        ):
            raise ValueError("同一机位应固定标定，每时刻应共享手腕坐标")
    for f in result["frames"]:
        f["display_origin"] = wrists[f["index"]].tolist()
    result["scene"] = {"cameras": [rigs[k] for k in sorted(rigs)], "anchor": "provided"}
