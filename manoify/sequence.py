"""Offline multi-frame MANO fitting from one hand's metric observations."""

import math

import torch

from .models import Mano
from .solver import _frame, _metric, _observations, _score_metric, fit_3d
from .surface import CONTACT_MODES, refine_contacts


def _schur(normal, gradient, dim):
    """Eliminate per-frame parameters before solving the shared block."""
    b = normal[:, :dim, dim:]
    factor, info = torch.linalg.cholesky_ex(normal[:, :dim, :dim])
    rhs = torch.cat((b, gradient[:, :dim]), dim=2)
    solved = torch.cholesky_solve(rhs, factor)
    reduced = (
        torch.cat((normal[:, dim:, dim:], gradient[:, dim:]), dim=2) - b.mT @ solved
    ).sum(0)
    shared_factor, status = torch.linalg.cholesky_ex(reduced[:, :-1])
    shared = torch.cholesky_solve(reduced[:, -1:], shared_factor)
    local = solved[:, :, -1:] - solved[:, :, :-1] @ shared
    return local.squeeze(-1), shared[:, 0], (info == 0).all() & (status == 0)


@torch.no_grad()
def fit_sequence(
    model,
    joints_3d,
    *,
    unit="m",
    mode="offsets",
    steps=30,
    prior_weight=10.0,
    offset_weight=0.25,
    initial_pose=None,
    contact_mode=None,
    contact_prior=None,
):
    """Jointly fit one subject, hand side and skeleton convention per call.

    'shape' shares only the ten betas. 'offsets' also estimates one local
    displacement per observed point. Local offsets are in the unposed MANO
    axes, attached to the parent bone. They never change the MANO surface.
    The offset penalty is offset_weight * mean(||offset_mm||^2).
    Steps include a first half of per-frame LM initialization. Each frame
    needs at least three visible non-collinear palm points.
    """
    needs_native = (
        mode == "offsets" or contact_mode is not None or contact_prior is not None
    )
    if not isinstance(model, Mano) or (
        needs_native and model.joint_convention != "mano"
    ):
        raise ValueError(
            "Use a Mano model. Offsets and contact refinement require native MANO joints"
        )
    if (contact_mode is not None or contact_prior is not None) and (
        model.pose_dim != 45
        or contact_mode not in CONTACT_MODES
        or not callable(contact_prior)
    ):
        raise ValueError(
            "Contact refinement requires 45D MANO, a contact mode and a fitted prior"
        )
    if mode not in ("shape", "offsets"):
        raise ValueError("Sequence mode must be shape or offsets")
    if type(steps) is not int or steps < 2:
        raise ValueError("Sequence fitting needs at least two steps")
    if not math.isfinite(offset_weight) or offset_weight <= 0:
        raise ValueError("offset_weight must be finite and positive")
    obs = torch.as_tensor(
        joints_3d, device=model.layer.v_template.device, dtype=torch.float32
    )
    if obs.ndim != 3 or len(obs) < 2:
        raise ValueError("Provide at least two frames of the same hand")
    seed = fit_3d(
        model,
        obs,
        unit=unit,
        solver="lm",
        steps=steps // 2,
        initial_pose=initial_pose,
        prior_weight=prior_weight,
    )
    target, w = _observations(obs, 3)
    target = target / (1000 if unit == "mm" else 1)
    weight = w / w.sum(1, keepdim=True)
    origin = (target * weight[..., None]).sum(1, keepdim=True)
    target = torch.where(w[..., None] > 0, target - origin, 0.0)
    local = torch.cat((seed["rotation"][:, :2].flatten(1), seed["pose"]), 1)
    shared = seed["shape"].mean(0)
    use_offsets = mode == "offsets"
    if use_offsets:
        shared = torch.cat((shared, shared.new_zeros(63)))
    evaluator = model._joint_evaluator(with_frames=use_offsets)
    prior = math.sqrt(prior_weight)
    # Store offset variables in centimetres for the finite differences.
    scale = 10 * math.sqrt(offset_weight / 21)
    dim = local.shape[1]
    eps = 0.001
    eye = torch.eye(dim + len(shared), device=obs.device)
    perturb = torch.cat((eye, -eye)) * eps

    def evaluate(p, goal, weights):
        a, q, b, offset = p.split((6, model.pose_dim, 10, len(shared) - 10), dim=-1)
        rot = _frame(a.reshape(-1, 2, 3))
        points = evaluator(q.flatten(0, 1), b.flatten(0, 1))
        if use_offsets:
            pts, frames = points
            pts = pts + (frames @ (offset.reshape(-1, 21, 3, 1) * 0.01)).squeeze(-1)
        else:
            pts = points
        pred = (pts @ rot.mT).unflatten(0, p.shape[:2])
        residual, _, trans, _ = _metric(pred, goal, weights, q * prior, b * prior)
        return torch.cat((residual, offset * scale), -1), trans

    def pack(a, b):
        return torch.cat((a, b.expand(len(a), -1)), 1)[:, None]

    p = pack(local, shared)
    res = evaluate(p, target[:, None], weight[:, None])[0]
    damping = p.new_full((len(p), 1), 0.01)
    for _ in range(steps - steps // 2):
        normals, grads = [], []
        for a, goal, conf, r in zip(
            p.split(48), target.split(48), weight.split(48), res.split(48)
        ):
            plus, minus = evaluate(a + perturb, goal[:, None], conf[:, None])[0].chunk(
                2, dim=1
            )
            jt = (plus - minus) / (2 * eps)
            normals.append(jt @ jt.mT)
            grads.append(jt @ r.mT)
        normal = torch.cat(normals)
        diag = normal.diagonal(dim1=1, dim2=2).clamp_min(0.01)
        dl, ds, ok = _schur(
            normal + torch.diag_embed(damping * diag), torch.cat(grads), dim
        )
        trial = pack(local - dl, shared - ds)
        new = evaluate(trial, target[:, None], weight[:, None])[0]
        # Compare each frame at identical candidate shape and offsets.
        # A large group's improvement must not hide a divergent pose step.
        kept = evaluate(pack(local, shared - ds), target[:, None], weight[:, None])[0]
        better = new.square().sum(-1) < kept.square().sum(-1)
        new = torch.where(better[..., None], new, kept)
        accept = ok & (new.square().sum() < res.square().sum())
        local = torch.where(accept & better, local - dl, local)
        shared = torch.where(accept, shared - ds, shared)
        res = torch.where(accept, new, res)
        p = pack(local, shared)
        damping = torch.where(accept & better, damping * 0.4, damping * 5).clamp(
            1e-5, 1e6
        )

    res, trans = evaluate(p, target[:, None], weight[:, None])
    q = local[:, 6:]
    shape = shared[:10].expand(len(q), -1).contiguous()
    rot = _frame(local[:, :6].reshape(-1, 2, 3))
    t = trans[:, 0] + origin[:, 0]
    if not res.isfinite().all() or (rot.det() < 0.999).any():
        raise ValueError("Invalid sequence solution. Check units and palm geometry.")
    diagnostics = {}

    def displacements(pose):
        if not use_offsets:
            return torch.zeros_like(target)
        frames = evaluator(pose, shape)[1]
        return (frames @ (shared[10:].reshape(21, 3, 1) * 0.01)).squeeze(-1) @ rot.mT

    if contact_mode:
        # Freeze observed offsets during the local contact pass. Only pose
        # changes. Recompute all reported landmarks at the final pose below.
        corrected = target + origin - displacements(q)
        q, before, after = refine_contacts(
            model,
            q,
            shape,
            rot,
            t,
            torch.cat((corrected, w[..., None]), dim=-1),
            contact_prior,
            mode=contact_mode,
        )
        diagnostics["crossing_before_mm"] = before.sum(1)
        diagnostics["crossing_after_mm"] = after.sum(1)
    native = model(q, shape) @ rot.mT + t[:, None]
    observed = native + displacements(q)
    residual, _, _, error = _score_metric(
        observed, t, target + origin, weight, q * prior, shape * prior
    )
    out = {
        "joints_m": native,
        "rotation": rot,
        "translation_m": t,
        "pose": q,
        "shape": shape,
        "mean_error_mm": (error.norm(dim=-1) * weight).sum(1),
        "objective": residual.square().sum(1) + (shared[10:] * scale).square().sum(),
        **diagnostics,
    }
    if use_offsets:
        out["offsets_m"] = shared[10:].view(21, 3) * 0.01
        out["observation_joints_m"] = observed
    return out
