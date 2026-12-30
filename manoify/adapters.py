"""Convert external hand predictions into the inputs of the existing solvers."""

from collections.abc import Mapping

import torch

from .calibration import map_joints_3d
from .mesh import replay_mano45
from .models import Mano
from .multiview import fit_prepared_mesh, prepare_views
from .sequence import fit_sequence
from .solver import _weights, fit_3d
from .solver import fit as fit_2d
from .transfer import fit_surface

SOURCES = (
    "joints2d",
    "joints3d",
    "mesh",
    "surface",
    "interhand",
    "umetrack",
    "mediapipe",
    "mediapipe2d",
    "hamer",
    "wilor",
)

# Source index for each wrist-first output joint. UmeTrack omits thumb CMC.
_INTERHAND = [20] + [j + i for j in range(0, 20, 4) for i in (3, 2, 1, 0)]
_UMETRACK = [5, -1, 6, 7, 0, 8, 9, 10, 1, 11, 12, 13, 2, 14, 15, 16, 3, 17, 18, 19, 4]


def _require(data, *keys):
    for key in keys:
        if data.get(key) is None:
            raise ValueError(f"Missing input field: {key}")


def _landmarks(rows):
    if not len(rows) or not len(rows[0]):
        raise ValueError("No detected hands")
    if hasattr(rows[0][0], "x"):
        rows = [[[p.x, p.y, p.z] for p in hand] for hand in rows]
    pts = torch.as_tensor(rows, dtype=torch.float32)
    if pts.ndim != 3 or pts.shape[1:] != (21, 3):
        raise ValueError("Expected [B,21,3] MediaPipe landmarks")
    return pts


def _interhand(data, side):
    _require(data, "world_coord", "joint_valid")
    x = torch.as_tensor(data["world_coord"], dtype=torch.float32)
    w = torch.as_tensor(data["joint_valid"], dtype=x.dtype, device=x.device)
    if x.ndim == 2:
        x, w = x[None], w[None]
    if w.ndim == 3 and w.size(-1) == 1:
        w = w[..., 0]
    if x.ndim != 3 or x.shape[1:] != (42, 3) or w.shape != x.shape[:2]:
        raise ValueError(
            "InterHand expects 42 XYZ points and 42 validity flags per frame"
        )
    order = [j + (21 if side == "left" else 0) for j in _INTERHAND]
    return map_joints_3d(torch.cat((x, w[..., None]), -1), order)


def _rgb(data, side):
    _require(data, "pred_vertices")
    v = torch.as_tensor(data["pred_vertices"], dtype=torch.float32).detach()
    if v.ndim != 3 or v.shape[1:] != (778, 3):
        raise ValueError("Expected [B,778,3] raw MANO pred_vertices in metres")
    frame = data.get("frame", "model")
    if frame == "crop_camera":
        _require(data, "pred_cam_t")
        t = torch.as_tensor(data["pred_cam_t"], device=v.device, dtype=v.dtype)
        if t.shape != (len(v), 3):
            raise ValueError("Expected pred_cam_t [B,3] in metres")
        v = v + t[:, None]
    elif frame != "model":
        raise ValueError("frame must be model or crop_camera")
    # A left crop is commonly flipped into right-hand space before inference.
    mirror = data.get("mirror_x")
    if side == "left" and mirror is None:
        raise ValueError(
            "Specify mirror_x for left predictions (true for flipped crops)"
        )
    if mirror is not None and type(mirror) is not bool:
        raise ValueError("mirror_x must be boolean")
    if mirror:
        v = v * v.new_tensor([-1, 1, 1])
    return v


def _weighted_points(points, weights, dim):
    pts = torch.as_tensor(points, dtype=torch.float32)
    if pts.ndim != 3 or pts.size(-1) not in (dim, dim + 1):
        raise ValueError("Expected a batch of coordinates with optional confidence")
    w = _weights(weights, pts.shape[:2], pts.device)
    if pts.size(-1) > dim:
        w = w * _weights(pts[..., dim], pts.shape[:2], pts.device)
    coords = torch.where(w[..., None] > 0, pts[..., :dim], 0.0)
    return torch.cat((coords, w[..., None]), dim=-1)


def adapt_input(data, *, source, side=None):
    """Normalize one same-side batch. No detection, model download or fitting."""
    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}. Expected one of {SOURCES}")
    if source == "mediapipe" and hasattr(data, "hand_world_landmarks"):
        if len(data.hand_world_landmarks) > 1:
            raise ValueError(
                "Select one MediaPipe hand or group by side before fitting"
            )
        data = {"hand_world_landmarks": data.hand_world_landmarks}
    if not isinstance(data, Mapping):
        raise TypeError("Expected a mapping with the source prediction fields")
    side = side if side is not None else data.get("side")
    if side not in ("right", "left") or data.get("side", side) != side:
        raise ValueError("Provide a valid hand side matching the selected model")
    out = {"side": side}
    if source in ("interhand", "hamer", "wilor", "mediapipe", "mediapipe2d"):
        expected = "mm" if source == "interhand" else "m"
        if "unit" in data and (source == "mediapipe2d" or data["unit"] != expected):
            raise ValueError(f"Unexpected unit for {source}")
    if source in ("hamer", "wilor"):
        out.update(mano_vertices=_rgb(data, side), unit="m")
    elif source == "mediapipe":
        _require(data, "hand_world_landmarks")
        out.update(joints_3d=_landmarks(data["hand_world_landmarks"]), unit="m")
    elif source == "mediapipe2d":
        _require(data, "hand_landmarks", "image_size", "camera")
        xy = _landmarks(data["hand_landmarks"])[..., :2]
        size = xy.new_tensor(data["image_size"])
        if size.shape != (2,) or not size.isfinite().all() or (size <= 0).any():
            raise ValueError("image_size must be [width,height]")
        out.update(points=xy * size, camera=data["camera"])
    elif source == "interhand":
        out.update(joints_3d=_interhand(data, side), unit="mm")
    elif source == "mesh":
        _require(data, "mano_vertices", "unit")
        out.update(mano_vertices=data["mano_vertices"], unit=data["unit"])
    elif source == "joints2d":
        _require(data, "points", "camera")
        if "unit" in data:
            raise ValueError("Use pixel coordinates and a metric guide without unit")
        out.update(points=data["points"], camera=data["camera"])
        if "joints_3d" in data:
            out["joints_3d"] = data["joints_3d"]
    else:
        _require(data, "joints_3d", "unit")
        x = data["joints_3d"]
        if source == "umetrack":
            if "joint_map" in data or torch.as_tensor(x).shape[1:] not in (
                (20, 3),
                (20, 4),
                (21, 3),
                (21, 4),
            ):
                raise ValueError("Expected raw UmeTrack landmarks with 20 or 21 points")
            # Some profiles include an extra palm point at index 20, not a thumb root.
            x = map_joints_3d(x, _UMETRACK)
        elif "joint_map" in data:
            x = map_joints_3d(x, data["joint_map"])
        out.update(joints_3d=x, unit=data["unit"])
        if source == "surface":
            _require(data, "vertices", "faces")
            out.update(vertices=data["vertices"], faces=data["faces"])
    if data.get("weights") is not None:
        if "mano_vertices" in out:
            out["weights"] = data["weights"]
        else:
            key, dim = ("points", 2) if "points" in out else ("joints_3d", 3)
            out[key] = _weighted_points(out[key], data["weights"], dim)
    if (
        source in ("mediapipe", "mediapipe2d")
        and not out.get("points", out.get("joints_3d")).isfinite().all()
    ):
        raise ValueError("Expected finite observed MediaPipe landmarks")
    if "initial_pose" in data:
        if "vertices" in out or "mano_vertices" in out:
            raise ValueError("initial_pose applies only to landmarks")
        out["initial_pose"] = data["initial_pose"]
    return out


def _infer_source(data):
    if not isinstance(data, Mapping):
        if hasattr(data, "hand_world_landmarks"):
            return "mediapipe"
        raise TypeError("Automatic fitting expects a mapping")
    choices = []
    if data.get("format") == "manoify.mano45.v1":
        choices.append("mano45")
    for key, source in (
        ("mano_vertices", "mesh"),
        ("world_coord", "interhand"),
        ("hand_world_landmarks", "mediapipe"),
        ("hand_landmarks", "mediapipe2d"),
        ("points", "joints2d"),
    ):
        if key in data:
            choices.append(source)
    if "vertices" in data or "faces" in data:
        choices.append("surface")
    elif "joints_3d" in data and "points" not in data:
        choices.append("joints3d")
    if "pred_vertices" in data:
        raise ValueError("Specify source='hamer' or 'wilor' for pred_vertices")
    if len(choices) != 1:
        raise ValueError("Ambiguous or unknown observations. Specify source explicitly")
    return choices[0]


def _auto_input(data, source, side, sequence, quality_profile=None):
    fields = data if isinstance(data, Mapping) else {}
    # Workbench exports retain the input filename in source and observations
    # beside the parameters. A versioned replay takes priority in auto mode.
    if source is None and fields.get("format") == "manoify.mano45.v1":
        source = "mano45"
        fields = {key: val for key, val in fields.items() if key != "source"}
    if source and fields.get("source", source) != source:
        raise ValueError("Conflicting source names")
    source = source or fields.get("source") or _infer_source(data)
    route = {"source": source}
    if sequence == "smooth" or quality_profile is not None:
        if (
            source not in ("mesh", "hamer", "wilor")
            or "views" not in fields
            or sequence not in ("shape", "smooth")
        ):
            raise ValueError(
                "Smoothing and error estimation require a multiview mesh sequence (shape or smooth)"
            )
        if quality_profile is not None:
            route["quality"] = "estimated_mpvpe_mm"
    if source == "mano45":
        if sequence is not None or "views" in fields or "weights" in fields:
            raise ValueError("Replay accepts a single batch of exported parameters")
        return data, None, dict(route, method="replay")
    d = adapt_input(data, source=source, side=side)
    if "vertices" in d:
        method = "surface"
    elif "mano_vertices" in d:
        method = "mesh"
    elif "points" in d:
        method = "joints2d"
    else:
        method = "joints3d"
    if method == "joints3d" and "track_id" in fields:
        track = fields["track_id"]
        if type(track) not in (str, int) or not str(track).strip():
            raise ValueError("track_id must identify one hand for the whole sequence")
        if sequence is None and len(d["joints_3d"]) > 1 and "views" not in fields:
            sequence = "shape"
    if sequence is not None:
        if method == "mesh" and "views" in fields and sequence in ("shape", "smooth"):
            return d, None, dict(route, method="mesh", sequence=sequence)
        if method != "joints3d" or "views" in fields:
            raise ValueError("Sequence fitting requires a single 3D hand track")
        method = "sequence"
        route["sequence"] = sequence
    route["method"] = method
    return d, sequence, route


def _replay(model, data):
    result = replay_mano45(model, data)
    for key in ("pose", "shape", "rotation", "translation_m"):
        result[key] = torch.as_tensor(
            data[key], device=model.layer.v_template.device, dtype=torch.float32
        )
    return result


def _fit_source(
    data, *, source, model, sequence=None, auto=False, quality_profile=None, **options
):
    if not isinstance(model, Mano):
        raise TypeError("Pass a loaded MANO model with model=Mano(path, ...)")
    if not auto and (quality_profile is not None or sequence == "smooth"):
        raise ValueError("Smoothing and error estimation require mode='auto'")
    if "weights" in options:
        if not isinstance(data, Mapping) or "weights" in data:
            raise ValueError("Provide weights only once with an input mapping")
        data = {**data, "weights": options.pop("weights")}
    if (
        not auto
        and isinstance(data, Mapping)
        and isinstance(data.get("views"), Mapping)
        and "weights" in data["views"]
    ):
        raise ValueError("Weighted views require mode='auto'")
    if auto:
        d, sequence, route = _auto_input(
            data, source, model.side, sequence, quality_profile
        )
        if route["method"] == "replay":
            if options:
                raise ValueError("Replay does not use solver options")
            return dict(_replay(model, data), route=route)
        if isinstance(data, Mapping) and "views" in data:
            d = prepare_views(model, d, data["views"], route)
        if route["method"] == "joints3d":
            options.setdefault("solver", "lm")
    else:
        d = adapt_input(data, source=source, side=model.side)
    if "initial_pose" in d:
        if "initial_pose" in options:
            raise ValueError("Provide initial_pose only once")
        options["initial_pose"] = d["initial_pose"]
    if sequence is not None:
        if auto and options.pop("solver", "lm") != "lm":
            raise ValueError("Sequence fitting uses LM")
        if "joints_3d" not in d or "points" in d or "vertices" in d:
            raise ValueError("Sequence fitting requires metric skeletons")
        result = fit_sequence(
            model, d["joints_3d"], unit=d["unit"], mode=sequence, **options
        )
    elif "points" in d:
        result = fit_2d(
            model, d["points"], d["camera"], joints_3d=d.get("joints_3d"), **options
        )
    elif "mano_vertices" in d:
        result = fit_prepared_mesh(model, d, quality_profile=quality_profile, **options)
    elif "vertices" in d:
        result = fit_surface(
            model, d["vertices"], d["faces"], d["joints_3d"], unit=d["unit"], **options
        )
    else:
        result = fit_3d(model, d["joints_3d"], unit=d["unit"], **options)
    with torch.no_grad():
        v = model.geometry(result["pose"], result["shape"])[1]
        result["vertices_m"] = (
            v @ result["rotation"].mT + result["translation_m"][:, None]
        )
    if auto:
        result["route"] = route
    return result


def fit(*args, source=None, mode=None, **kwargs):
    """fit(data, source=..., model=mano, **solver_options) returns a MANO fit
    including vertices_m. mode="auto" selects a route from the input fields.
    Without either option retain fit(model, points, camera).
    """
    if mode == "auto":
        return _fit_source(*args, source=source, auto=True, **kwargs)
    if mode is not None:
        raise ValueError("Expected mode='auto' or an explicit source")
    if source is None:
        return fit_2d(*args, **kwargs)
    return _fit_source(*args, source=source, **kwargs)
