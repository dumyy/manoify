"""Fit complete, unregistered triangular hand surfaces using joint anchors."""

import math

import torch
from torch.nn.functional import normalize

from .models import Mano
from .solver import _frame, _observations, fit_3d


def _normals(v, faces):
    a, b, c = v[:, faces].unbind(2)
    n = torch.linalg.cross(b - a, c - a)
    total = torch.zeros_like(v)
    for ix in faces.T:
        total.index_add_(1, ix, n)
    return normalize(total, dim=2)


def _nearest(v, src):
    # Bound the temporary distance matrix even for a dense scan.
    best = v.new_full(v.shape[:2], torch.inf)
    left = torch.zeros_like(best, dtype=torch.long)
    right = []
    for offset, block in enumerate(src.split(1024, dim=1)):
        dist = torch.cdist(v, block)
        value, idx = dist.min(2)
        left = torch.where(value < best, idx + offset * 1024, left)
        best = torch.minimum(best, value)
        right.append(dist.argmin(1))
    return left, torch.cat(right, 1)


def _gather(v, index):
    return v.gather(1, index[..., None].expand(-1, -1, 3))


def _robust(d2):
    return 2 * d2 / (torch.sqrt(1 + d2 / 100) + 1)


def _distance(delta, normal):
    d2 = delta.square().sum(2)
    if normal is None:
        return d2
    # Retain some tangential information along fingers and at open boundaries.
    plane = (delta * normal).sum(2).square()
    return torch.where(normal.square().sum(2) > 0.5, 0.2 * d2 + 0.8 * plane, d2)


def _wrist_weights(src, obs):
    """Smoothly downweight the forearm using the observed palm in the input frame."""
    wrist = obs[:, :1, :3]
    bases = obs[:, [5, 9, 13, 17]]
    seen = bases[..., 3:] > 0
    count = seen.sum(1, keepdim=True)
    center = torch.where(seen, bases[..., :3], 0).sum(
        1, keepdim=True
    ) / count.clamp_min(1)
    axis = center - wrist
    length = axis.norm(dim=2)
    valid = (obs[:, :1, 3] > 0) & (count[..., 0] >= 3) & (length > 1e-6)
    length = length.clamp_min(1e-6)
    distance = ((src - wrist) * (axis / length[..., None])).sum(2)
    w = torch.sigmoid(distance / (0.04 * length))
    avg = w.mean(1, keepdim=True)
    return torch.where(valid & (avg > 1e-6), w / avg.clamp_min(1e-6), 1.0)


@torch.enable_grad()
def _refine(
    model,
    src,
    faces,
    obs,
    init,
    steps,
    surface_weight,
    *,
    planes=True,
    wrist_weights=None,
    bilateral=True,
):
    anchor = init["translation_m"][:, None].detach()
    src = (src - anchor) * 1000
    target = (obs[..., :3] - anchor) * 1000
    weights = obs[..., 3]
    weights = weights / weights.sum(1, keepdim=True)
    target = torch.where(weights[..., None] > 0, target, 0)
    q, b, ax = [
        x.detach().clone().requires_grad_()
        for x in (init["pose"], init["shape"], init["rotation"][:, :2])
    ]
    shift = torch.zeros_like(anchor, requires_grad=True)
    opt = torch.optim.Adam([{"params": [q, b, ax]}, {"params": [shift]}], lr=0.01)
    src_n = _normals(src, faces) if planes else None
    dest_faces = model.layer.faces_tensor.long()
    for i in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        rot = _frame(ax)
        j, v = model.geometry(q, b)
        j, v = [(x @ rot.mT) * 1000 + shift for x in (j, v)]
        delta = j - target
        cost = (
            (_robust(delta.square().sum(2)) * weights).sum(1)
            + 0.02 * q.square().sum(1)
            + 0.03 * b.square().sum(1)
        )
        if surface_weight or i == steps:
            with torch.no_grad():
                left, right = _nearest(v, src)
                a = _gather(src_n, left) if planes else None
                bnorm = _gather(_normals(v, dest_faces), right) if planes else None
            forward = v - _gather(src, left)
            reverse = src - _gather(v, right)
            ab = _robust(_distance(forward, a))
            ba = _robust(_distance(reverse, bnorm))
            if wrist_weights is not None:
                ba = ba * wrist_weights
                if bilateral:
                    w = wrist_weights.gather(1, left)
                    ab = ab * w / w.mean(1, keepdim=True).clamp_min(1e-8)
            cost = cost + surface_weight * 0.5 * (ab.mean(1) + ba.mean(1))
        if i == steps:
            break
        for group, rate in zip(opt.param_groups, [0.012, 0.3]):
            group["lr"] = rate * (1 - 0.99 * i / steps)
        cost.sum().backward()
        opt.step()
    with torch.no_grad():
        if not cost.isfinite().all() or (rot.det() < 0.999).any():
            raise ValueError(
                "Invalid surface solution. Check the mesh, anchors and units."
            )
        return {
            "pose": q.detach(),
            "shape": b.detach(),
            "rotation": rot.detach(),
            "translation_m": (anchor + shift / 1000)[:, 0],
            "joints_m": j / 1000 + anchor,
            "mean_error_mm": (delta.norm(dim=2) * weights).sum(1),
            "chamfer_mm": 0.5
            * (forward.norm(dim=2).mean(1) + reverse.norm(dim=2).mean(1)),
            "objective": cost.detach(),
        }


def fit_surface(
    model,
    vertices,
    faces,
    joints_3d,
    *,
    unit="m",
    steps=100,
    init_steps=180,
    surface_weight=4.0,
    batch_size=32,
    wrist_crop=False,
):
    """Fit a batch of complete meshes sharing faces, without MANO vertex IDs.

    vertices [B,V,3], integer triangle indices [F,3], aligned anchors
    [B,21,3 or 4]. Use map_joints_3d for another skeleton. Distances are
    measured in the original frame. mean_error_mm is the weighted anchor
    residual. chamfer_mm is the symmetric mean nearest-vertex distance.
    wrist_crop softly downweights forearm matches in both directions.
    Diagnostics still use the complete input, including its forearm.
    """
    if not isinstance(model, Mano):
        raise TypeError("Surface fitting requires MANO")
    if not isinstance(wrist_crop, bool):
        raise TypeError("wrist_crop must be a boolean")
    if unit not in ("m", "mm"):
        raise ValueError("unit must be 'm' or 'mm'")
    if any(type(n) is not int or n < 1 for n in (steps, init_steps, batch_size)):
        raise ValueError("Step counts and batch_size must be positive integers")
    if not math.isfinite(surface_weight) or surface_weight <= 0:
        raise ValueError("surface_weight must be positive and finite")
    device = model.layer.v_template.device
    v = torch.as_tensor(vertices, dtype=torch.float32, device=device).detach()
    f = torch.as_tensor(faces, device=device)
    x = torch.as_tensor(joints_3d, dtype=torch.float32, device=device).detach()
    if (
        v.ndim != 3
        or v.shape[2] != 3
        or not len(v)
        or v.size(1) < 3
        or not v.isfinite().all()
    ):
        raise ValueError("Expected finite [B,V,3] vertices")
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype not in (torch.int32, torch.int64)
        or f.min() < 0
        or f.max() >= v.size(1)
    ):
        raise ValueError("Expected valid zero-based integer [F,3] triangle indices")
    f = f.long()
    if (f.sort(1).values.diff(dim=1) == 0).any():
        raise ValueError("A triangle cannot repeat a vertex")
    if x.ndim != 3 or x.shape[:2] != (len(v), 21) or x.size(2) not in (3, 4):
        raise ValueError("Expected corresponding [B,21,3 or 4] anchors")
    xyz, confidence = _observations(x, 3)
    x = torch.cat([xyz, confidence[..., None]], 2)
    if unit == "mm":
        v = v / 1000
        x = x.clone()
        x[:, :, :3] /= 1000
    out = []
    for verts, obs in zip(v.split(batch_size), x.split(batch_size)):
        if (_normals(verts, f).square().sum((1, 2)) == 0).any():
            raise ValueError("Degenerate triangle surface")
        with torch.enable_grad():
            init = fit_3d(model, obs, steps=init_steps)
        weights = _wrist_weights(verts, obs) if wrist_crop else None
        out.append(
            _refine(
                model, verts, f, obs, init, steps, surface_weight, wrist_weights=weights
            )
        )
    return {k: torch.cat([row[k] for row in out]) for k in out[0]}
