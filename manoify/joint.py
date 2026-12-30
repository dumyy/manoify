"""Joint local pose refinement with landmark, kinematic and contact residuals."""

import torch
from torch.nn.functional import normalize

from .collision import _constraints, _jacobian
from .kinematics import PAIRS


def _components(layer):
    # Construct the axes once on the neutral template. Joint reports use
    # independent shaped axes and Euler angles instead of this decomposition.
    rest = layer.J_regressor @ layer.v_template
    fingers = rest[1:13].reshape(4, 3, 3)
    tips = layer.v_template[layer.vertex_joint_selector.extra_joints_idxs[[1, 2, 4, 3]]]
    direction = normalize(
        torch.cat((fingers[:, 1:], tips[:, None]), 1) - fingers, dim=-1
    ).reshape(12, 3)
    palm = normalize(torch.linalg.cross(rest[1] - rest[0], rest[7] - rest[0]), dim=0)
    hinge = normalize(torch.linalg.cross(direction, palm.expand_as(direction)), dim=-1)
    hinge = hinge * (hinge * layer.hand_mean[:36].reshape(12, 3)).sum().sign()
    axes = torch.stack((hinge, torch.linalg.cross(direction, hinge), direction), 1)

    def decompose(pose):
        v = (pose[:, :36] + layer.hand_mean[:36]).unflatten(1, (12, 3))
        a = v.norm(dim=-1) / 2
        q = (v.unsqueeze(-2) @ axes.mT).squeeze(-2) * (0.5 * torch.sinc(a / torch.pi))[
            ..., None
        ]
        x, y, z = q.unbind(-1)
        r = a.cos()
        twist = 2 * torch.atan2(torch.where(r < 0, -z, z), r.abs())
        h = (r * r + z * z).sqrt().clamp_min(1e-7)
        s = (x * x + y * y).sqrt()
        factor = (2 * torch.atan2(s, h) / s.clamp_min(1e-7)) / h
        return torch.stack(
            ((x * r - y * z) * factor, (y * r + x * z) * factor, twist), -1
        )

    return decompose


@torch.no_grad()
def fit_prior(model, training_offsets, scale=0.45):
    """Fit a swing/twist prior from full training-only MANO offsets in radians.

    Supply [N,45] training examples on the model device in the same convention
    as the fitted hand. The thumb is excluded from this anatomical prior.
    """
    if (
        training_offsets.ndim != 2
        or training_offsets.shape[1] != 45
        or len(training_offsets) < 2
    ):
        raise ValueError("Expected at least two rows of 45 training pose offsets")
    if not training_offsets.isfinite().all():
        raise ValueError("Expected finite training poses")
    decompose = _components(model.layer)
    samples = decompose(training_offsets)

    def robust(values):
        median = values.quantile(0.5, dim=0)
        mad = (values - median).abs().quantile(0.5, dim=0)
        return median, (1.4826 * mad).clamp_min(torch.pi / 36)

    center, spread = robust(samples)
    low, high = samples.quantile(samples.new_tensor([0.01, 0.99]), dim=0)
    pip, dip = samples[:, 1::3, 0], samples[:, 2::3, 0]
    slope = ((pip - pip.mean(0)) * (dip - dip.mean(0))).mean(0) / pip.var(
        0, correction=0
    ).clamp_min(1e-10)
    bias = dip.mean(0) - slope * pip.mean(0)
    _, coupling_scale = robust(dip - pip * slope - bias)

    def residuals(pose):
        u = decompose(pose)
        z = (u - center) / spread
        side = z[..., 1].unflatten(1, (4, 3))[:, :, 1:].flatten(1)
        limits = (u - u.clamp(min=low, max=high)) / spread
        coupling = (u[:, 2::3, 0] - u[:, 1::3, 0] * slope - bias) / coupling_scale
        return scale * torch.cat((z[..., 2], side, limits.flatten(1), coupling), 1)

    return residuals


def adaptive_weights(residuals, lengths):
    """Scale each standardized residual independently. Use fit_prior(scale=1)."""
    size = (residuals.abs() / 1.5).clamp_max(1)
    return 0.55 + 0.75 * size, torch.ones_like(lengths)


def twist_weights(residuals, lengths):
    """Keep twist penalties strong when long crossings compete with other terms.

    Requires the 60 residuals in fit_prior(scale=1) order. The first twelve
    are twists, and lengths contains the current crossing lengths in mm.
    """
    if residuals.shape[1] != 60:
        raise ValueError("Expected the 60 residuals from fit_prior")
    size = (residuals.abs() / 1.5).clamp_max(1)
    severity = (lengths.sum(1, keepdim=True) / 120).clamp(0, 1)
    scale = 0.55 + 0.35 * size - 0.25 * severity
    scale[:, :12] = 0.8 + 0.6 * size[:, :12]
    return scale, torch.ones_like(lengths)


def _linearize(prior, pose):
    # The output is a vector of scaled residuals, not a scalar loss.
    delta = torch.eye(45, device=pose.device, dtype=pose.dtype) * 0.001
    samples = pose[:, None] + torch.cat([delta, -delta])
    hi, lo = prior(samples.flatten(0, 1)).unflatten(0, (len(pose), 90)).chunk(2, 1)
    return prior(pose), (hi - lo).mT / 0.002


@torch.no_grad()
def joint_steps(
    model,
    detector,
    pose,
    shape,
    rotation,
    wrist,
    mesh,
    observations,
    prior,
    *,
    rounds=5,
    collision=10.0,
    anchor=2.0,
    stiffness=100.0,
    cap=None,
    clearance_step=0.0,
    continuation=1.0,
    weight_rule=None,
    surface=None,
    margin=0.08,
):
    """Yield (pose, vertices in metres, crossing lengths in mm) at each step.

    Use floating point batches as in collision.refine. The prior maps full MANO
    pose offsets to [B,K] scaled residuals. None disables the kinematic term.
    The incoming mesh must be the decode of the incoming pose. No mesh labels
    are used. Keeping the latest supporting planes avoids losing the contact
    constraint as soon as a pair separates.
    A weight_rule takes current prior residuals and crossing lengths, returning
    residual scales and per-pair collision multipliers. Both remain fixed for
    the Jacobian, cost and trial evaluation within each iteration.
    Optional surface queries provide a pair of barycentric points and a
    signed gap gradient per active region pair. Correspondences are frozen
    during the trial. Only gaps below the margin incur a surface penalty.
    """
    start, origin = pose, mesh
    # Native MANO joint centres are produced by forward kinematics. Other
    # conventions regress vertices, with landmarks reordered for the caller.
    native = model.joint_convention == "mano"
    if not native:
        reg = model.regressor[model.order]
    n = len(pose)
    w = observations[:, :, 3:]
    w = w / w.sum(1, keepdim=True)
    eye = torch.eye(45, device=pose.device, dtype=pose.dtype)
    row = torch.arange(n, device=pose.device)[:, None]
    sa = row.new_zeros(n, len(PAIRS))
    sb = torch.zeros_like(sa)
    normal = pose.new_zeros(n, len(PAIRS), 3)
    clearance = pose.new_full((n, len(PAIRS)), margin)
    if surface is not None:
        indices = row.new_zeros(n, len(PAIRS), 6)
        coefficients = pose.new_zeros(n, len(PAIRS), 6)
    damping = pose.new_full((n, 1, 1), 1.0)
    if weight_rule is not None and prior is None:
        raise ValueError("An adaptive rule needs a pose prior")

    def residuals(q, v):
        points = model(q, shape) @ rotation.mT + wrist[:, None] if native else reg @ v
        joint = (points - observations[:, :, :3]) * 1000.0
        if surface is None:
            diff = v[row, sb] - v[row, sa]
        else:
            diff = (v[row[:, :, None], indices] * coefficients[..., None]).sum(2)
        gap = (diff * normal).sum(-1) * 1000.0
        active = normal.square().sum(-1) > 0
        sep = torch.where(active, gap - clearance, 0.0)
        if surface is not None:
            sep = sep.clamp_max(0.0)
        delta = (v - origin) * 1000.0
        angle = prior(q) if prior is not None else q[:, :0]
        if weight_rule is not None:
            angle = angle * angle_scale
        cost = (
            delta.square().sum(2).mean(1)
            + stiffness * (q - start).square().sum(1)
            + anchor * (joint.square() * w).sum((1, 2))
            + angle.square().sum(1)
            + contact_weight * (sep.square() * pair_scale).sum(1)
        )
        return cost, delta, joint, sep

    for iteration in range(rounds + 1):
        lengths, contacts = detector(mesh, return_contacts=True)
        yield pose, mesh, lengths
        if iteration == rounds:
            break
        if len(contacts[0]) and surface is not None:
            f, h, ix, coeff, direction = surface(detector, mesh * 1000.0, contacts)
            indices[f, h], coefficients[f, h], normal[f, h] = ix, coeff, direction
        elif len(contacts[0]):
            f, h, a, b, direction, _ = _constraints(detector, mesh * 1000.0, contacts)
            clearance[f, h] += clearance_step * (normal[f, h].square().sum(-1) > 0)
            sa[f, h], sb[f, h], normal[f, h] = a, b, direction
        multiplier = continuation if iteration else 1.0
        contact_weight = collision * multiplier
        pair_scale = 1.0
        if weight_rule is not None:
            angle_scale, pair_scale = weight_rule(prior(pose), lengths)
        cost, delta, joint, sep = residuals(pose, mesh)
        if native:
            jac, jj = _jacobian(model, pose, shape, rotation, include_joints=True)
        else:
            jac = _jacobian(model, pose, shape, rotation)
        jv = jac.unflatten(1, (778, 3))
        if not native:
            jj = torch.einsum("kv,nvcd->nkcd", reg, jv)
        jt = (jj * w[..., None]).flatten(1, 2).mT
        if surface is None:
            d_jac = jv[row, sb] - jv[row, sa]
        else:
            d_jac = (jv[row[:, :, None], indices] * coefficients[..., None, None]).sum(
                2
            )
            d_jac = d_jac * (sep < 0)[..., None, None]
        contact = (d_jac * normal[..., None]).sum(2)
        hess = (
            jac.mT @ jac / 778
            + (stiffness + damping) * eye
            + anchor * jt @ jj.flatten(1, 2)
        )
        grad = (
            jac.mT @ delta.flatten(1)[:, :, None] / 778
            + stiffness * (pose - start)[:, :, None]
            + anchor * jt @ joint.flatten(1)[:, :, None]
        )
        if prior is not None:
            penalty, jk = _linearize(prior, pose)
            if weight_rule is not None:
                penalty = penalty * angle_scale
                jk = jk * angle_scale[..., None]
            hess += jk.mT @ jk
            grad += jk.mT @ penalty[:, :, None]
        # Increase damping along the smooth objective's local Hessian
        # while strengthening the surface constraints on later iterations.
        weighted = contact if weight_rule is None else contact * pair_scale[..., None]
        hess = multiplier * hess + contact_weight * weighted.mT @ contact
        grad = grad + contact_weight * weighted.mT @ sep[:, :, None]
        step, info = torch.linalg.solve_ex(hess, -grad)
        du = step.squeeze(-1)
        du *= 0.22 / du.norm(dim=1, keepdim=True).clamp_min(0.22)
        if cap is not None:
            # Limit the trial in the linearized mesh space. The caller still
            # verifies the exact displacement after decoding the new mesh.
            change = (jac @ du[:, :, None]).view_as(delta)
            lo, hi = du.new_zeros(n, 1, 1), du.new_ones(n, 1, 1)
            for _ in range(10):
                mid = (lo + hi) / 2
                ok = (delta + mid * change).norm(dim=2).mean(1) <= cap
                lo, hi = (
                    torch.where(ok[:, None, None], mid, lo),
                    torch.where(ok[:, None, None], hi, mid),
                )
            du *= lo.squeeze(-1)
        trial = pose + du
        v = model.geometry(trial, shape)[1] @ rotation.mT + wrist[:, None]
        better = (info == 0) & (residuals(trial, v)[0] < cost)
        pose = torch.where(better[:, None], trial, pose)
        mesh = torch.where(better[:, None, None], v, mesh)
        damping = (damping * torch.where(better, 0.5, 10.0)[:, None, None]).clamp(
            0.01, 1.0e5
        )
