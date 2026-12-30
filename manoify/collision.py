"""Experimental local collision refinement in MANO pose space."""

import torch
from torch.nn.functional import normalize

from .kinematics import PAIRS, Crossings


def _constraints(cross, mesh, contacts, *, with_patch=False):
    frame, i, j, size = contacts
    swap = cross.region[i] > cross.region[j]
    a, b = torch.where(swap, j, i), torch.where(swap, i, j)
    pair = cross.pairs[a, b]
    key, inv = torch.unique(frame * 15 + pair, return_inverse=True)
    row = key // 15

    # Estimate a separation axis by averaging normals along each contour.
    def reduce(x):
        return x.new_zeros(len(key), 3).index_add_(0, inv, x * size[:, None])

    def normal(t):
        return normalize(
            torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), dim=-1
        )

    u, v = [mesh[frame[:, None], cross.faces[h]] for h in (a, b)]
    direction = normalize(reduce(normal(u) - normal(v)), dim=-1)
    center = reduce((u + v).mean(1) * 0.5) / reduce(
        torch.ones_like(direction[inv])
    ).clamp_min(1e-7)
    # Include penetrating interior vertices as well as the crossed triangles.
    mask = torch.zeros((2, len(key), 778), device=mesh.device, dtype=torch.bool)
    for t, f in enumerate([a, b]):
        mask[t, inv[:, None], cross.faces[f]] = True
    labels = torch.tensor(PAIRS, device=mesh.device)[key % 15].T
    region = torch.zeros((6, 778), device=mesh.device, dtype=torch.bool)
    region[cross.region[:, None], cross.faces] = True
    offset = mesh[row] - center[:, None]
    mask |= region[labels] & (offset.square().sum(-1) < 12**2)
    # Search a local cone for a separating axis with minimal required travel.
    n = direction
    for amount in [0.32, 0.10, 0.03]:
        axes = torch.eye(3, device=mesh.device)
        e = normalize(torch.linalg.cross(n, axes[n.abs().argmin(1)]), dim=-1)
        f = torch.linalg.cross(n, e)
        grid = torch.arange(-1, 2, device=mesh.device)
        x, y = torch.cartesian_prod(grid, grid).T
        cand = normalize(
            n[:, None]
            + amount * (x[None, :, None] * e[:, None] + y[None, :, None] * f[:, None]),
            dim=-1,
        )
        proj = offset @ cand.mT
        top, ia = proj.masked_fill(~mask[0, :, :, None], -torch.inf).max(1)
        bottom, ib = proj.masked_fill(~mask[1, :, :, None], torch.inf).min(1)
        depth = top - bottom
        idx = torch.arange(len(row), device=mesh.device), depth.argmin(1)
        n = cand[idx]
    if with_patch:
        return row, key % 15, mask, n
    return row, key % 15, ia[idx], ib[idx], n, depth[idx]


def _jacobian(m, p, b, rot, *, include_joints=False):
    eye = torch.eye(45, device=p.device)
    basis = torch.cat([eye, -eye]) * 0.001
    q = (p[:, None] + basis).flatten(0, 1)
    joints, vertices = m.geometry(q, b.repeat_interleave(90, dim=0))

    def derivative(points):
        x = points.unflatten(0, (len(p), 90))
        j = ((x[:, :45] - x[:, 45:]) @ rot[:, None].mT) * 500000
        return j.flatten(2).mT.contiguous()

    if include_joints:
        return derivative(vertices), derivative(joints).unflatten(1, (21, 3))
    return derivative(vertices)


@torch.no_grad()
def steps(m, c, p, b, r, t, v, rounds, gain, obs, anchor, collision):
    """Yield the initial fit and each trial. Supply only frames with crossings.

    p, b, r, t are MANO pose offsets, shape, world rotation and wrist in metres.
    v is the corresponding world mesh. obs contains XYZ in metres and confidence.
    """
    # Reuse a central-difference Jacobian at the incoming fit, in mm/radian.
    J = _jacobian(m, p, b, r)
    H = J.mT @ J / 778 + torch.eye(45, device=p.device) * gain
    J = J.unflatten(1, (778, 3))
    # Regularize each update by its effects on vertices, pose and landmarks.
    reg = m.regressor[m.order]
    jq = torch.einsum("kv,nvcd->nkcd", reg, J)
    w = obs[:, :, 3:] / obs[:, :, 3:].sum(1, keepdim=True)
    jt = (jq * w[..., None]).flatten(1, 2).mT
    H = H + anchor * jt @ jq.flatten(1, 2)
    bias = anchor * jt @ ((obs[:, :, :3] - reg @ v) * 1000).flatten(1)[:, :, None]
    for step in range(rounds + 1):
        line, contacts = c(v, return_contacts=True)
        yield p, v, line
        if step == rounds or not len(contacts[0]):
            return
        f, h, a, z, n, depth = _constraints(c, v * 1000, contacts)
        A = p.new_zeros(len(p), 15, 45)
        A[f, h] = ((J[f, z] - J[f, a]) * n[:, :, None]).sum(1)
        target = p.new_zeros(len(p), 15, 1)
        target[f, h, 0] = depth.clamp(0, 6) + 0.08
        # Pull toward the observations only on the first step. Subsequent
        # iterations update contacts without repeatedly fitting the same noise.
        rhs = collision * A.mT @ target
        if step == 0:
            rhs = rhs + bias
        sol, info = torch.linalg.solve_ex(H + collision * A.mT @ A, rhs)
        du = torch.where((info == 0)[:, None], sol.squeeze(-1), 0.0)
        p = p + du * (0.22 / du.norm(dim=1, keepdim=True).clamp_min(0.22))
        v = m.geometry(p, b)[1] @ r.mT + t[:, None]


@torch.no_grad()
def refine(
    model,
    pose,
    shape,
    rotation,
    wrist,
    observations,
    *,
    max_move_mm=1.0,
    batch_size=40,
    joint_prior=None,
    weight_rule=None,
    surface=None,
    margin=0.08,
):
    """Return full pose offsets and intersection lengths before/after [B,15].

    Use a 45D MANO model with a vertex-to-landmark regressor. Pass wrist,
    XYZ and shape as for steps(). No reference surfaces are required.
    Supply a callable joint_prior to optimize angles, landmarks and contact
    together. Its output must be a per-frame vector of scaled residuals.
    For a one-sided penalty, pass surface.sdf or surface.depth and the
    desired local separation margin in millimetres.
    """
    if model.pose_dim != 45 or not hasattr(model, "joint_convention"):
        raise ValueError("Contact refinement requires 45D MANO")
    if model.joint_convention == "mano" and joint_prior is None:
        raise ValueError("The staged pass requires a vertex landmark regressor")
    if not (
        torch.isfinite(observations).all()
        and (observations[:, :, 3] >= 0).all()
        and (observations[:, :, 3].sum(1) > 0).all()
    ):
        raise ValueError(
            "Expected finite XYZ and nonnegative weights with some support"
        )
    if weight_rule is not None and joint_prior is None:
        raise ValueError("An adaptive rule needs a pose prior")
    if surface is not None and joint_prior is None:
        raise ValueError("Surface queries require joint refinement")
    cross = Crossings(model.layer)
    out = pose.clone()
    before = pose.new_empty(len(pose), len(PAIRS))
    after = torch.empty_like(before)
    for ix in torch.arange(len(pose), device=pose.device).split(batch_size):
        v = model.geometry(pose[ix], shape[ix])[1] @ rotation[ix].mT + wrist[ix, None]
        base = cross(v)
        before[ix] = after[ix] = base
        active = base.sum(1) > 0
        idx = ix[active]
        if not len(idx):
            continue
        ref = v[active]
        initial = base[active]

        def rank(line, move):
            return (line > 0).sum(1) * 1e5 + line.sum(1) + move

        best = rank(initial, 0.0)
        args = model, cross, pose[idx], shape[idx], rotation[idx], wrist[idx], ref
        if joint_prior is None:
            trials = steps(*args, 5, 100.0, observations[idx], 2.0, 10.0)
        else:
            from .joint import joint_steps

            trials = joint_steps(
                *args,
                observations[idx],
                joint_prior,
                cap=0.99 * max_move_mm,
                continuation=10.0,
                weight_rule=weight_rule,
                surface=surface,
                margin=margin,
            )
        for p, mesh, line in trials:
            move = ((mesh - ref) * 1000).norm(dim=2).mean(1)
            eligible = (
                (move <= max_move_mm)
                & ~((line > 0) & (initial == 0)).any(1)
                & (line.sum(1) <= initial.sum(1))
            )
            cost = rank(line, move)
            keep = eligible & (cost < best)
            best = torch.where(keep, cost, best)
            out[idx] = torch.where(keep[:, None], p, out[idx])
            after[idx] = torch.where(keep[:, None], line, after[idx])
    return out, before, after
