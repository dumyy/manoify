"""Fit registered MANO vertices and exchange full-pose MANO parameters."""

import math

import torch

from .models import Mano
from .solver import _frame, _lm, _metric, _score_metric, _weights


def _palm_rotation(layer, rest, target, weight=None):
    # Five corresponding palm anchors are sufficient to seed the rigid frame.
    reg = layer.J_regressor[[0, 1, 4, 10, 7]]
    a, b = reg @ rest, reg @ target
    covariance = (b - b.mean(1, keepdim=True)).mT @ (a - a.mean(1, keepdim=True))
    if weight is not None:
        # Use corresponding palm vertices directly. A partially observed
        # joint regressor would otherwise bias the seed toward the origin.
        palm = weight * reg.abs().sum(0)
        w = (palm / palm.sum(1, keepdim=True).clamp_min(1e-12))[..., None]
        a = (rest - (rest * w).sum(1, keepdim=True)) * w.sqrt()
        b = (target - (target * w).sum(1, keepdim=True)) * w.sqrt()
        uniform = (weight == weight[:, :1]).all(1)
        covariance = torch.where(uniform[:, None, None], covariance, b.mT @ a)
    u, s, vh = torch.linalg.svd(covariance)
    if (s[:, 1] < 1e-8).any():
        raise ValueError("Mesh palm anchors must span a plane")
    u[:, :, 2] *= (u @ vh).det().sign()[:, None]
    return u @ vh


def _check_contacts(model, contact_mode, contact_prior):
    if contact_mode is None and contact_prior is None:
        return
    from .surface import CONTACT_MODES

    if (
        model.pose_dim != 45
        or contact_mode not in CONTACT_MODES
        or not callable(contact_prior)
    ):
        raise ValueError(
            "Mesh contacts need 45D MANO, a contact mode and a fitted prior"
        )


def _mesh_step(max_pose_step, basis, shape_limit=None):
    """Project LM proposals before testing their actual surface objective."""
    if max_pose_step is None and shape_limit is None:
        return None
    end = 6 + (45 if basis is None else len(basis))

    def project(p, step):
        trial = p - step
        if max_pose_step is not None:
            dq = step[:, 6:end]
            full = dq if basis is None else dq @ basis
            length = full.unflatten(1, (15, 3)).norm(dim=-1, keepdim=True)
            scale = max_pose_step / length.clamp_min(max_pose_step)
            if basis is None:
                dq = (dq.unflatten(1, (15, 3)) * scale).flatten(1)
            else:
                # A common factor keeps the update in the PCA subspace.
                dq = dq * scale.amin(1)
            trial[:, 6:end] = p[:, 6:end] - dq
        if shape_limit is not None:
            trial[:, end:] = trial[:, end:].clamp(-shape_limit, shape_limit)
        return trial

    return project


@torch.no_grad()
def fit_mesh(
    model,
    vertices,
    *,
    unit="m",
    steps=20,
    batch_size=24,
    weights=None,
    max_pose_step=None,
    shape_limit=None,
    contact_mode=None,
    contact_prior=None,
):
    """Invert [B,778,3] vertices in MANO index order, in the input frame.

    Correspondences and hand side must already be known. Distances use the
    observed surface, with robust residuals and no pose or shape shrinkage.
    Optional [B,778] weights in [0,1] mask missing vertices at zero.
    max_pose_step caps each local joint update in radians, including PCA.
    shape_limit optionally bounds each shape coefficient. Only violating
    rows get up to ten extra LM iterations starting from the clipped shape.
    When enabled, shape_peak_before_refit and error_before_refit_mm retain
    the original maximum absolute coefficient and mean vertex residual.
    For 45D models the first half of the steps run in PCA space. A segment
    with a coherent offset above 1 mm triggers one independent full-pose retry.
    Optional contact refinement anchors the fitted joints. Report the final
    vertex residuals, excluding the separate contact penalty.
    """
    if not isinstance(model, Mano):
        raise TypeError("Mesh fitting requires a MANO model")
    _check_contacts(model, contact_mode, contact_prior)
    if unit not in ("m", "mm"):
        raise ValueError("unit must be 'm' or 'mm'")
    if any(type(n) is not int or n < 1 for n in (steps, batch_size)):
        raise ValueError("steps and batch_size must be positive integers")
    for name, value in (("max_pose_step", max_pose_step), ("shape_limit", shape_limit)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    v = torch.as_tensor(
        vertices, device=model.layer.v_template.device, dtype=torch.float32
    )
    if v.ndim != 3 or v.shape[1:] != (778, 3) or not len(v):
        raise ValueError("Expected [B,778,3] vertices in MANO order")
    confidence = None
    if weights is not None:
        w = _weights(weights, v.shape[:2], v.device)
        total = w.sum(1, keepdim=True)
        if (total == 0).any():
            raise ValueError("Each mesh needs observed vertices")
        if not (w == w[:, :1]).all():
            confidence = w / total
            v = torch.where(w[..., None] > 0, v, 0.0)
    if not v.isfinite().all():
        raise ValueError("Expected finite [B,778,3] vertices in MANO order")
    if unit == "mm":
        v = v / 1000

    def surface(q, b):
        return model.geometry(q, b)[1]

    def loss(local, goal, weight, q, b):
        return _metric(local, goal, weight, q[..., :0], b[..., :0])

    basis = model.layer.hand_components if model.layer.use_pca else None

    def solve(points, pca_init_steps, weight, seed_result=None):
        weighted = weight is not None
        center = points.mean(1, keepdim=True)
        if weighted:
            center = torch.where(
                (weight == weight[:, :1]).all(1)[:, None, None],
                center,
                (points * weight[..., None]).sum(1, keepdim=True),
            )
        goal = points - center
        if seed_result is None:
            q = v.new_zeros(len(points), model.pose_dim)
            b = v.new_zeros(len(points), model.shape_dim)
            axes = _palm_rotation(model.layer, surface(q, b), goal, weight)[
                :, :2
            ].contiguous()
        else:
            q = seed_result["pose"]
            b = seed_result["shape"].clamp(-shape_limit, shape_limit)
            axes = seed_result["rotation"][:, :2].contiguous()
        if not weighted:
            weight = v.new_full((len(points), 778), 1 / 778)
        if pca_init_steps:
            initial_basis = model.initial_basis
            axes, seed, b = _lm(
                lambda x, y: surface(x @ initial_basis, y),
                goal,
                weight,
                axes,
                q.new_zeros(len(points), len(initial_basis)),
                b,
                pca_init_steps,
                loss,
                project_step=_mesh_step(max_pose_step, initial_basis),
            )
            q = seed @ initial_basis
        count = steps - pca_init_steps if seed_result is None else min(10, steps)
        axes, q, b = _lm(
            surface,
            goal,
            weight,
            axes,
            q,
            b,
            count,
            loss,
            project_step=_mesh_step(
                max_pose_step, basis, shape_limit if seed_result is not None else None
            ),
        )
        rotation = _frame(axes)
        joints, mesh = model.geometry(q, b)
        residual, _, shift, _ = loss(mesh @ rotation.mT, goal, weight, q, b)
        trans = shift + center[:, 0]
        error = (mesh @ rotation.mT + trans[:, None] - points) * 1000
        distance = error.norm(dim=-1)
        if not distance.isfinite().all() or (rotation.det() < 0.999).any():
            raise ValueError(
                "Invalid mesh solution. Check hand side, units and vertex order."
            )
        return {
            "pose": q,
            "shape": b,
            "rotation": rotation,
            "translation_m": trans,
            "joints_m": joints @ rotation.mT + trans[:, None],
            "mean_error_mm": (distance * weight).sum(1)
            if weighted
            else distance.mean(1),
            "objective": residual.square().sum(-1),
        }, error

    seed_steps = steps // 2 if model.pose_dim == 45 else 0
    skin = model.layer.lbs_weights
    segment = (skin / skin.sum(0).clamp_min(1e-8)).T
    batches = []
    for start in range(0, len(v), batch_size):
        points = v[start : start + batch_size]
        w = None if confidence is None else confidence[start : start + batch_size]
        result, error = solve(points, seed_steps, w)
        if seed_steps:
            # Average vectors before taking the norm to suppress isolated noise.
            if w is None:
                avg = segment @ error
            else:
                avg = (skin.T @ (w[..., None] * error)) / (w @ skin).clamp_min(1e-12)[
                    ..., None
                ]
            idx = (avg.norm(dim=2).amax(1) > 1.0).nonzero().flatten()
            if len(idx):
                other, _ = solve(points[idx], 0, None if w is None else w[idx])
                better = other["objective"] < result["objective"][idx]
                for key, value in result.items():
                    value[idx[better]] = other[key][better]
        if shape_limit is not None:
            peak = result["shape"].abs().amax(1)
            before = result["mean_error_mm"].clone()
            idx = (peak > shape_limit).nonzero().flatten()
            if len(idx):
                seed = {k: result[k][idx] for k in ("pose", "shape", "rotation")}
                bounded, _ = solve(points[idx], 0, None if w is None else w[idx], seed)
                for key, value in result.items():
                    value[idx] = bounded[key]
            result["shape_peak_before_refit"] = peak
            result["error_before_refit_mm"] = before
        batches.append(result)
    out = {k: torch.cat([batch[k] for batch in batches]) for k in batches[0]}
    if contact_mode is None:
        return out
    return _finish_mesh(model, v, out, contact_mode, contact_prior, confidence)


@torch.no_grad()
def _finish_mesh(model, v, out, contact_mode, contact_prior, confidence=None):
    """Measure the final mesh against the per-frame target, after any contact pass."""
    pose = out["pose"]
    b, r, t, j = (out[k] for k in ("shape", "rotation", "translation_m", "joints_m"))
    if contact_mode is not None or contact_prior is not None:
        from .surface import refine_contacts

        obs = torch.cat((j, torch.ones_like(j[:, :, :1])), 2)
        pose, before, after = refine_contacts(
            model, pose, b, r, t, obs, contact_prior, mode=contact_mode
        )
        out.update(crossing_before_mm=before.sum(1), crossing_after_mm=after.sum(1))
    joints, verts = model.geometry(pose, b)
    xyz = verts @ r.mT + t[:, None]
    weight = v.new_full(v.shape[:2], 1 / 778) if confidence is None else confidence
    residual, _, _, delta = _score_metric(xyz, t, v, weight, pose[:, :0], b[:, :0])
    out.update(
        pose=pose,
        joints_m=joints @ r.mT + t[:, None],
        mean_error_mm=(delta.norm(dim=-1) * weight).sum(1)
        if confidence is not None
        else delta.norm(dim=-1).mean(1),
        objective=residual.square().sum(1),
    )
    return out


@torch.no_grad()
def export_mano45(model, result, *, principal=False):
    """Export native wrist transforms and optionally shorten local rotations.

    principal=True wraps the actual rotation vectors, then restores the
    offset convention. It does not enforce temporal continuity near pi.
    """
    if not isinstance(model, Mano):
        raise TypeError("Expected MANO parameters")
    q, b, r, t = (result[k] for k in ("pose", "shape", "rotation", "translation_m"))
    if q.ndim != 2 or q.shape[1] != model.pose_dim:
        raise ValueError("Pose dimensions do not match the source model")
    if model.joint_convention != "mano":
        raw = model.layer(hand_pose=q, betas=b, global_orient=q.new_zeros(len(q), 3))
        source = (model.regressor[:1] @ raw.vertices)[:, 0]
        t = t + ((raw.joints[:, 0] - source)[:, None] @ r.mT)[:, 0]
    full = q @ model.layer.hand_components if model.layer.use_pca else q
    if principal:
        mean = model.layer.hand_mean
        # Use double precision for large redundant turns. Leave in-range
        # offsets unchanged, including on devices without float64 support.
        device = "cpu" if full.device.type == "mps" else full.device
        offsets = full.to(device=device, dtype=torch.float64)
        center = mean.to(offsets)
        rot = (offsets + center).unflatten(1, (15, 3))
        angle = rot.norm(dim=2, keepdim=True)
        short = (angle + math.pi).remainder(2 * math.pi) - math.pi
        wrapped = rot * (short / angle.clamp_min(1e-30)) - center.reshape(15, 3)
        full = (
            torch.where(angle > math.pi, wrapped, offsets.reshape_as(rot))
            .flatten(1)
            .to(full)
        )
    return {
        "format": "manoify.mano45.v1",
        "side": model.side,
        "pose": full.tolist(),
        "shape": b.tolist(),
        "rotation": r.tolist(),
        "translation_m": t.tolist(),
    }


@torch.no_grad()
def replay_mano45(model, data):
    """Decode exported offsets on a native 45D model. Returns metre tensors."""
    if (
        not isinstance(model, Mano)
        or model.pose_dim != 45
        or model.joint_convention != "mano"
    ):
        raise ValueError("Replay requires native 45D MANO")
    if data.get("format") != "manoify.mano45.v1" or data.get("side") != model.side:
        raise ValueError("Incompatible format or hand side")
    q, b, r, t = (
        torch.as_tensor(
            data[k], device=model.layer.v_template.device, dtype=torch.float32
        )
        for k in ("pose", "shape", "rotation", "translation_m")
    )
    if (
        q.ndim != 2
        or not len(q)
        or q.shape[1] != 45
        or b.shape != (len(q), 10)
        or r.shape != (len(q), 3, 3)
        or t.shape != (len(q), 3)
        or not all(x.isfinite().all() for x in (q, b, r, t))
    ):
        raise ValueError("Invalid MANO parameter batches")
    if (r.det() <= 0).any() or not torch.allclose(
        r @ r.mT, torch.eye(3, device=q.device).expand_as(r), atol=1.0e-4
    ):
        raise ValueError("Expected proper rotation matrices")
    j, v = model.geometry(q, b)
    return {"joints_m": j @ r.mT + t[:, None], "vertices_m": v @ r.mT + t[:, None]}
