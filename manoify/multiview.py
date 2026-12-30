"""Fuse synchronized registered hand meshes in wrist-relative world axes."""

from collections.abc import Mapping

import torch

from .mesh import _check_contacts, _finish_mesh, fit_mesh
from .solver import _frame, _weights
from .temporal import estimate_error, intervals, weak_penalty


def _ids(values, size, key):
    if torch.is_tensor(values):
        values = values.tolist()
    if isinstance(values, (str, bytes)) or len(values) != size:
        raise ValueError(f"Expected one {key} per view")
    if any(type(v) not in (str, int) or not str(v).strip() for v in values):
        raise ValueError(f"Invalid {key} in views")
    return values


@torch.no_grad()
def prepare_views(model, data, views, route):
    """Return normalized mesh input and annotate the auto route in place."""
    if not isinstance(views, Mapping):
        raise TypeError("views must be a mapping")
    weighted = views.get("weights") is not None
    if "mano_vertices" not in data:
        if weighted:
            raise ValueError("View weights require synchronized MANO meshes")
        route["reason"] = "Multiview fusion needs registered MANO vertices"
        return data
    keys = ("hand_id", "sync_id", "camera_id", "camera_to_world")
    smooth = route.get("sequence") == "smooth"
    shared = smooth or route.get("sequence") == "shape"
    missing = [k for k in keys if views.get(k) is None]
    if missing:
        if shared or weighted:
            raise ValueError("Multiview fitting needs " + ", ".join(missing))
        route["reason"] = "Missing views fields: " + ", ".join(missing)
        return data

    device = model.layer.v_template.device
    v = torch.as_tensor(data["mano_vertices"], device=device, dtype=torch.float32)
    if v.ndim != 3 or v.shape[1:] != (778, 3) or not len(v):
        raise ValueError("Expected finite MANO meshes [B,778,3]")
    if data["unit"] not in ("m", "mm"):
        raise ValueError("Expected mesh unit m or mm")
    r = torch.as_tensor(views["camera_to_world"], device=device, dtype=v.dtype)
    if r.shape != (len(v), 3, 3):
        raise ValueError("Expected one camera_to_world rotation per view")
    ids = [_ids(views[k], len(v), k) for k in keys[:3]]
    original = list(range(len(v)))
    confidence = None
    if weighted:
        w = _weights(views["weights"], (len(v),), device)
        valid = w > 0
        if not valid.any():
            raise ValueError("No positive-weight views")
        if not valid.all():
            route["skipped_rows"] = (~valid).nonzero().flatten().tolist()
            original = valid.nonzero().flatten().tolist()
            ids = [[values[i] for i in original] for values in ids]
            v, r, w = v[valid], r[valid], w[valid]
        if not (w == w[0]).all():
            confidence = w
    if not v.isfinite().all():
        raise ValueError("Expected finite MANO meshes for active views")
    if (
        not r.isfinite().all()
        or not torch.allclose(
            r @ r.mT, torch.eye(3, device=device).expand_as(r), atol=1e-4
        )
        or (r.det() <= 0).any()
    ):
        raise ValueError("camera_to_world must contain proper [B,3,3] rotations")

    groups = {}
    seen = set()
    for i, (hand, sync, cam) in enumerate(zip(*ids)):
        if (hand, sync, cam) in seen:
            raise ValueError("Duplicate camera for the same hand and sync_id")
        seen.add((hand, sync, cam))
        groups.setdefault((hand, sync), []).append(i)
    filtered = len(original) != len(views["sync_id"])
    if shared and (len(set(ids[0])) != 1 or len(groups) < 2 or len(groups) == len(v)):
        raise ValueError(
            "Shared shape requires one hand, multiple times and at least one synchronized pair"
        )
    if len(groups) == len(v):
        route["reason"] = "No synchronized pair for the same hand"
        if filtered:
            route["input_rows"] = [[i] for i in original]
            single = {**data, "mano_vertices": v}
            if data.get("weights") is not None:
                weights = _weights(
                    data["weights"], (len(views["sync_id"]), 778), device
                )
                single["weights"] = weights[original]
            return single
        return data

    if data.get("weights") is not None:
        raise ValueError(
            "For multiview meshes use views.weights per camera, not per-vertex weights"
        )
    if data["unit"] == "mm":
        v = v / 1000
    x = (v - model.layer.J_regressor[:1] @ v) @ r.mT
    # Weiszfeld iterations. Each *view* has a single weight for the whole mesh.
    # Keep a fixed summation order within each time step. Atomic additions
    # on CUDA can perturb the starting point for the shared shape solve.
    rows = list(groups.values())
    if smooth and (len(rows) < 3 or model.pose_dim != 45):
        raise ValueError(
            "Smooth requires at least three time steps and a 45D MANO model"
        )
    order = [i for group in rows for i in group]
    x = x[order]
    counts = torch.tensor([len(group) for group in rows], device=device)
    ix = torch.repeat_interleave(
        torch.arange(len(rows), device=device), counts, output_size=len(x)
    )

    def sums(tensor):
        return torch.segment_reduce(tensor, "sum", lengths=counts)

    if confidence is None:
        p = sums(x) / counts[:, None, None]
    else:
        confidence = confidence[order]
        confidence = confidence / sums(confidence)[ix]
        p = sums(x * confidence[:, None, None])
    for _ in range(12):
        dist2 = (x - p[ix]).square().sum(-1).mean(-1)
        weight = dist2.clamp_min(1e-6).rsqrt()[:, None, None]
        if confidence is not None:
            weight = weight * confidence[:, None, None]
        p = sums(x * (weight / sums(weight)[ix]))
    input_rows = [[original[i] for i in group] for group in rows]
    route.update(
        method="multiview", frame="wrist_relative_world_axes", input_rows=input_rows
    )
    out = {**data, "mano_vertices": p, "unit": "m"}
    if shared:
        out["aligned_views"] = (x, ix)
        if confidence is not None:
            out["view_weights"] = confidence
        if smooth or "quality" in route:
            out["intervals"] = intervals(views, input_rows, device)
            out["smooth"] = smooth
        if "quality" in route:
            out["camera_ids"] = [ids[2][i] for i in order]
    return out


def fit_prepared_mesh(
    model,
    data,
    *,
    contact_mode=None,
    contact_prior=None,
    quality_profile=None,
    **options,
):
    """Use the fused target for initialization and per-frame error reporting."""
    target = data["mano_vertices"]
    if "aligned_views" not in data:
        return fit_mesh(
            model,
            target,
            unit=data["unit"],
            weights=data.get("weights"),
            contact_mode=contact_mode,
            contact_prior=contact_prior,
            **options,
        )
    if any(options.get(k) is not None for k in ("max_pose_step", "shape_limit")):
        raise ValueError("Mesh step and shape limits require independent mesh fits")
    _check_contacts(model, contact_mode, contact_prior)
    target = torch.as_tensor(
        target, device=model.layer.v_template.device, dtype=torch.float32
    )
    seed = fit_mesh(model, target, unit="m", **options)
    views, index = data["aligned_views"]
    dt = data.get("intervals")
    out = _shared_fit(
        model,
        seed,
        views,
        index,
        dt if data.get("smooth") else None,
        data.get("view_weights"),
    )
    if quality_profile is not None:
        out["estimated_mpvpe_mm"] = estimate_error(
            quality_profile, model, seed, views, index, data["camera_ids"], dt
        )
    return _finish_mesh(model, target, out, contact_mode, contact_prior)


@torch.inference_mode(False)
@torch.enable_grad()
def _shared_fit(model, seed, views, index, dt=None, view_weights=None):
    """Fit all synchronized observations with one shape and per-time poses.

    Each instant has equal total weight. A smooth L1 penalty on each
    view's RMS distance limits the influence of a bad camera.
    """
    if views.is_inference():
        views, index = views.clone(), index.clone()
    if dt is not None and dt.is_inference():
        dt = dt.clone()
    q0, r0, b0 = (seed[k] for k in ("pose", "rotation", "shape"))
    n = len(q0)
    b0 = b0.mean(0, keepdim=True)
    r0 = r0[:, :2]
    q, r, b = (torch.zeros_like(x, requires_grad=True) for x in (q0, r0, b0))
    optimizer = torch.optim.LBFGS(
        [q, r, b], max_iter=40, history_size=10, line_search_fn="strong_wolfe"
    )
    if view_weights is None:
        scales = 1 / torch.bincount(index, minlength=n)[index]
    else:
        scales = view_weights.clone() if view_weights.is_inference() else view_weights
    targets = views * 1000

    def decode():
        # Scale increments to comparable changes in vertex space. Shape
        # affects every frame, so normalize its update by the track length.
        rotation = _frame(r0 + 0.04 * r)
        pose = q0 + 0.25 * q
        shape = (b0 + b * (0.5 / n**0.5)).expand(n, -1)
        joints, vertices = model.geometry(pose, shape)
        vertices = vertices @ rotation.mT
        t = -(model.layer.J_regressor[:1] @ vertices)
        return pose, shape, rotation, t[:, 0], joints @ rotation.mT + t, vertices + t

    def closure():
        optimizer.zero_grad()
        pose, shape, _, _, _, vertices = decode()
        v = vertices * 1000
        d2 = (v[index] - targets).square().sum(-1).mean(-1)
        loss = ((torch.sqrt(1 + d2) - 1) * 2 * scales).sum()
        if dt is not None:
            loss = loss + weak_penalty(model, pose, shape, v, dt)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        pose, shape, rotation, t, joints, vertices = decode()
        if not vertices.isfinite().all() or (rotation.det() < 0.999).any():
            raise ValueError("Invalid multiview shape solution")
        return {
            "pose": pose,
            "shape": shape.contiguous(),
            "rotation": rotation,
            "translation_m": t,
            "joints_m": joints,
        }
