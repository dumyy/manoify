"""Independent batched fits to perspective or metric observations."""

import math

import torch
from torch.nn.functional import normalize

PALM = [0, 5, 9, 13, 17]


def _weights(values, shape, device):
    """Validate observation weights before masking coordinates or normalizing."""
    w = torch.as_tensor(values, dtype=torch.float32, device=device).detach()
    if w.shape != shape or not w.isfinite().all() or (w < 0).any() or (w > 1).any():
        raise ValueError(f"Expected finite weights in [0,1] with shape {tuple(shape)}")
    return w


def _observations(obs, dim):
    coords = obs[..., :dim]
    if obs.size(-1) == dim + 1:
        w = _weights(obs[..., dim], obs.shape[:2], obs.device)
        coords = torch.where(w[..., None] > 0, coords, 0.0)
    else:
        w = torch.ones_like(coords[..., 0])
    if not coords.isfinite().all():
        raise ValueError(
            "Expected finite coordinates for observations with positive weight"
        )
    return coords, w


def project(xyz, camera):
    """Camera rows contain fx, fy, cx, cy in pixels. Positive Z points away."""
    return camera[:, None, :2] * xyz[..., :2] / xyz[..., 2:] + camera[:, None, 2:]


def _frame(pair):
    x = normalize(pair[:, 0], dim=-1)
    z = normalize(torch.linalg.cross(x, pair[:, 1]), dim=-1)
    return torch.stack((x, torch.linalg.cross(z, x), z), 1)


def _seed(rest, uv, weight, camera):
    # Estimate a local palm plane. Fit a weak-perspective map in this plane,
    # then restore the missing depth row with both possible signs.
    ref = rest[:, PALM]
    observed = (uv[:, PALM] - camera[:, None, 2:]) / camera[:, None, :2]
    w = weight[:, PALM, None]
    w = w / w.sum(1, keepdim=True)
    center = (ref * w).sum(1, keepdim=True)
    ray = (observed * w).sum(1, keepdim=True)
    a = (ref - center) * w.sqrt()
    b = (observed - ray) * w.sqrt()
    _, _, axes = torch.linalg.svd(a, full_matrices=False)
    basis = _frame(axes[:, :2])
    plane = a @ basis[:, :2].mT
    transform = (torch.linalg.pinv(plane) @ b).mT
    u, s, vh = torch.linalg.svd(transform)
    if (s[:, 0] < 1e-6).any():
        raise ValueError("Palm landmarks have no measurable extent")
    scale = s[:, :1]
    xy = u @ torch.diag_embed(s / scale) @ vh
    dz = (1 - (s[:, 1:] / scale).square()).clamp_min(0).sqrt() * vh[:, 1]
    top = xy.repeat(2, 1, 1)
    bottom = torch.cat((dz, -dz))[:, None]
    orientation = _frame(torch.cat((top, bottom), 1).mT).mT @ basis.repeat(2, 1, 1)
    origin = torch.cat((ray[:, 0], torch.ones_like(scale)), -1) / scale
    shift = origin.repeat(2, 1) - (center.repeat(2, 1, 1) @ orientation.mT)[:, 0]
    return orientation, shift


def _relative(joints, weight=None):
    # The predictor's origin and hand size can differ from the target rig.
    if weight is not None:
        w = weight[..., None]
        centered = joints - (joints * w).sum(1, keepdim=True)
        rms = (centered.square() * w).sum((1, 2), keepdim=True).sqrt()
        return centered / rms.clamp_min(1e-8)
    centered = joints - joints.mean(dim=1, keepdim=True)
    rms = centered.square().sum(-1, keepdim=True).mean(1, keepdim=True).sqrt()
    return centered / rms.clamp_min(1e-8)


def _orient(rest, reference, weight=None):
    """Align the wrist and four knuckles with a proper rotation."""

    def palm(x):
        v = x[:, PALM]
        if weight is None:
            return v - v.mean(1, keepdim=True)
        w = weight[:, PALM, None]
        w = w / w.sum(1, keepdim=True)
        return (v - (v * w).sum(1, keepdim=True)) * w.sqrt()

    u, s, vh = torch.linalg.svd(palm(reference).mT @ palm(rest))
    if (s[:, 1] < 1e-8).any():
        raise ValueError("3D palm points must span a plane")
    u[:, :, 2] *= torch.linalg.det(u @ vh).sign()[:, None]
    return u @ vh


def _metric(local, target, weight, pose, shape):
    # Eliminate translation, reweighting once to reduce outlier leverage.
    offsets = target - local
    center = (offsets * weight[..., None]).sum(-2, keepdim=True)
    dist2 = ((offsets - center) * 1000).square().sum(-1)
    rw = weight * torch.rsqrt(1 + dist2 / 100)
    trans = (offsets * rw[..., None]).sum(-2) / rw.sum(-1, keepdim=True)
    xyz = local + trans[..., None, :]
    return _score_metric(xyz, trans, target, weight, pose, shape)


def _score_metric(xyz, trans, target, weight, pose, shape):
    delta = (xyz - target) * 1000
    # Square root of pseudo-Huber (10 mm), rationalized near zero.
    scale = (2 / (torch.sqrt(1 + delta.square().sum(-1) / 100) + 1)).sqrt()
    residual = delta * (weight.sqrt() * scale)[..., None]
    return (
        torch.cat((residual.flatten(-2), pose * 0.02**0.5, shape * 0.03**0.5), -1),
        xyz,
        trans,
        delta,
    )


@torch.no_grad()
def _lm(joints, target, weight, axes, pose, shape, steps, metric, *, project_step=None):
    sizes = (6, pose.size(1), shape.size(1))
    initial = torch.cat((axes.flatten(1), pose, shape), 1)
    dim = initial.size(1)
    eye = torch.eye(dim, device=initial.device)
    eps = 0.001
    perturb = torch.cat((eye, -eye)) * eps

    def evaluate(p, goal, w):
        a, q, b = p.flatten(0, 1).split(sizes, dim=1)
        local = joints(q, b) @ _frame(a.reshape(-1, 2, 3)).mT
        _, pose, shape = p.split(sizes, dim=2)
        return metric(local.unflatten(0, p.shape[:2]), goal, w, pose, shape)[0]

    # Limit temporary storage for the two-sided Jacobians. Each row has
    # its own damping, linear solve and accept/reject decision.
    results = []
    for p, goal, w in zip(
        initial.split(256), target[:, None].split(256), weight[:, None].split(256)
    ):
        damping = p.new_full((len(p), 1), 0.01)
        res = evaluate(p[:, None], goal, w)
        for _ in range(steps):
            plus, minus = evaluate(p[:, None] + perturb, goal, w).chunk(2, dim=1)
            jt = (plus - minus) / (2 * eps)
            normal = jt @ jt.mT
            scale = normal.diagonal(dim1=1, dim2=2).clamp_min(0.01)
            chol, info = torch.linalg.cholesky_ex(
                normal + torch.diag_embed(damping * scale)
            )
            step = torch.cholesky_solve(jt @ res.mT, chol).squeeze(-1)
            trial = p - step if project_step is None else project_step(p, step)
            candidate = evaluate(trial[:, None], goal, w)
            better = candidate.square().sum(-1) < res.square().sum(-1)
            accept = better & (info[:, None] == 0)
            p = torch.where(accept, trial, p)
            res = torch.where(accept[..., None], candidate, res)
            damping = torch.where(accept, damping * 0.4, damping * 5).clamp(1e-5, 1e6)
        results.append(p)
    a, q, b = torch.cat(results).split(sizes, dim=1)
    return a.reshape(-1, 2, 3), q, b


def fit_3d(
    model,
    joints_3d,
    *,
    unit="m",
    steps=None,
    initial_pose=None,
    solver="adam",
    pca_init_steps=0,
    prior_weight=1.0,
    contact_mode=None,
    contact_prior=None,
):
    """Fit [B,21,3] XYZ or [B,21,4] XYZ + confidence in a metric frame.

    Set unit to "m" or "mm". The output is in metres in the input frame.
    A zero confidence masks the coordinates, including NaN placeholders.
    Adam defaults to 180 steps, batched Levenberg-Marquardt (lm) to 15.
    For 45D MANO, pca_init_steps adds a preliminary 30D LM pose fit.
    prior_weight multiplies both squared pose and shape penalties.
    Optional contact_mode ("standard" or "annotation") requires a 45D MANO
    model and a callable contact_prior. Objective reports the original metric
    evaluated at the final pose, without the separate contact penalty.
    """
    if contact_mode is not None or contact_prior is not None:
        from .surface import CONTACT_MODES, refine_contacts

        if contact_mode not in CONTACT_MODES or not callable(contact_prior):
            raise ValueError(
                "Supply standard or annotation and a fitted contact_prior together"
            )
        if model.pose_dim != 45 or not hasattr(model, "joint_convention"):
            raise ValueError("Contact refinement requires 45D MANO")
    if (
        not isinstance(prior_weight, (int, float))
        or not math.isfinite(prior_weight)
        or prior_weight < 0
    ):
        raise ValueError("prior_weight must be finite and nonnegative")
    prior_scale = math.sqrt(prior_weight)

    def metric(local, goal, w, q, b):
        return _metric(local, goal, w, q * prior_scale, b * prior_scale)

    if solver not in ("adam", "lm"):
        raise ValueError("solver must be 'adam' or 'lm'")
    if type(pca_init_steps) is not int or pca_init_steps < 0:
        raise ValueError("pca_init_steps must be a nonnegative integer")
    if pca_init_steps and (
        solver != "lm"
        or not hasattr(model, "initial_basis")
        or initial_pose is not None
    ):
        raise ValueError("PCA initialization requires LM, 45D MANO and no initial_pose")
    if steps is None:
        steps = 15 if solver == "lm" else 180
    if unit not in ("m", "mm"):
        raise ValueError("unit must be 'm' or 'mm'")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    device = next(model.buffers()).device
    obs = torch.as_tensor(joints_3d, dtype=torch.float32, device=device).detach()
    if (
        obs.ndim != 3
        or not len(obs)
        or obs.shape[1] != 21
        or obs.shape[2] not in (3, 4)
    ):
        raise ValueError("Expected joints_3d with shape [B,21,3] or [B,21,4]")
    target, w = _observations(obs, 3)
    if ((w[:, PALM] > 0).sum(-1) < 3).any():
        raise ValueError("Need at least three observed palm landmarks")
    if unit == "mm":
        target = target / 1000
    n = len(target)
    pose = target.new_zeros(n, model.pose_dim)
    if initial_pose is not None:
        pose = (
            torch.as_tensor(initial_pose, dtype=target.dtype, device=device)
            .detach()
            .clone()
        )
        if pose.shape != (n, model.pose_dim) or not pose.isfinite().all():
            raise ValueError("Invalid initial pose")
    shape = target.new_zeros(n, model.shape_dim)
    with torch.no_grad():
        rot = _orient(model(pose, shape), target, w)
    axes = rot[:, :2].contiguous()
    weight = w / w.sum(1, keepdim=True)

    def evaluate():
        rotation = _frame(axes)
        local = model(pose, shape) @ rotation.mT
        residual, xyz, trans, delta = metric(local, target, weight, pose, shape)
        return residual.square().sum(-1), xyz, rotation, trans, delta

    if solver == "lm":
        joints = (
            model._joint_evaluator() if hasattr(model, "_joint_evaluator") else model
        )
        if pca_init_steps:
            basis = model.initial_basis
            _, seed, _ = _lm(
                lambda q, b: joints(q @ basis, b),
                target,
                weight,
                axes,
                pose.new_zeros(n, len(basis)),
                shape,
                pca_init_steps,
                metric,
            )
            # Re-estimate the palm frame as for a caller-supplied initial_pose.
            pose = seed @ basis
            axes = _orient(model(pose, shape), target, w)[:, :2].contiguous()
        axes, pose, shape = _lm(
            joints, target, weight, axes, pose, shape, steps, metric
        )
    else:
        params = [axes.requires_grad_(), pose.requires_grad_()]
        if model.shape_dim:
            params.append(shape.requires_grad_())
        optimizer = torch.optim.Adam(params, lr=0.05)
        for i in range(steps):
            optimizer.param_groups[0]["lr"] = 0.05 * (1 - 0.99 * i / steps)
            optimizer.zero_grad(set_to_none=True)
            evaluate()[0].sum().backward()
            optimizer.step()
    with torch.no_grad():
        cost, xyz, rotation, trans, delta = evaluate()
        if not cost.isfinite().all() or (rotation.det() < 0.999).any():
            raise ValueError("Invalid 3D solution. Check units and landmark geometry.")
        diagnostics = {}
        if contact_mode is not None:
            pose, before, after = refine_contacts(
                model,
                pose,
                shape,
                rotation,
                trans,
                torch.cat((target, w[..., None]), dim=-1),
                contact_prior,
                mode=contact_mode,
            )
            xyz = model(pose, shape) @ rotation.mT + trans[:, None]
            residual, _, _, delta = _score_metric(
                xyz, trans, target, weight, pose * prior_scale, shape * prior_scale
            )
            cost = residual.square().sum(-1)
            diagnostics = {
                "crossing_before_mm": before.sum(1),
                "crossing_after_mm": after.sum(1),
            }
        return {
            **diagnostics,
            "joints_m": xyz,
            "rotation": rotation,
            "translation_m": trans,
            "pose": pose.detach(),
            "shape": shape.detach(),
            "mean_error_mm": (delta.norm(dim=-1) * weight).sum(1),
            "objective": cost,
        }


def fit(
    model,
    points,
    camera,
    *,
    steps=180,
    initial_pose=None,
    joints_3d=None,
    guide_weight=0.15,
    on_iteration=None,
):
    """Fit [B,21,2 or 3] pixels and [B,4] intrinsics on the model's device.

    Optional last channel is confidence. initial_pose is a [B,pose_dim]
    warm start in the chosen backend's native units. Optional [B,21,3 or 4]
    predictions in camera axes guide the first third of the fit, then
    guide_weight controls their continuing influence (zero for init only).
    on_iteration(step, cost, pose, shape, rotation, translation) receives
    detached, read-only views of all candidates before each update and at
    the final step. Clone any tensors that need to outlive the callback.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    device = next(model.buffers()).device

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device).detach()

    points, camera = tensor(points), tensor(camera)
    if (
        points.ndim != 3
        or points.shape[1] != 21
        or points.shape[2] not in (2, 3)
        or not len(points)
    ):
        raise ValueError("points must have shape [B,21,2] or [B,21,3]")
    n = len(points)
    if (
        camera.shape != (n, 4)
        or not camera.isfinite().all()
        or (camera[:, :2] <= 0).any()
    ):
        raise ValueError(
            "Expected one finite [fx,fy,cx,cy] row per hand with positive focal lengths"
        )
    xy, w = _observations(points, 2)
    if ((w[:, PALM] > 0).sum(-1) < 4).any() or ((w[:, 0] == 0).any()):
        raise ValueError(
            "Need a visible wrist and at least three visible non-thumb knuckles"
        )
    pose = (
        xy.new_zeros(n, model.pose_dim)
        if initial_pose is None
        else tensor(initial_pose)
    )
    if pose.shape != (n, model.pose_dim) or not pose.isfinite().all():
        raise ValueError("Invalid initial pose")
    shape = xy.new_zeros(n, model.shape_dim)
    reference = None
    guide_confidence = None
    with torch.no_grad():
        rest = model(pose, shape)
        if joints_3d is None:
            rotation, shift = _seed(rest, xy, w, camera)
        else:
            hint = tensor(joints_3d)
            if hint.shape not in ((n, 21, 3), (n, 21, 4)):
                raise ValueError("Expected joints_3d with shape [B,21,3 or 4]")
            hint, conf = _observations(hint, 3)
            if ((conf[:, PALM] > 0).sum(1) < 3).any():
                raise ValueError("3D guide needs at least three observed palm points")
            if not (conf == conf[:, :1]).all():
                guide_confidence = conf / conf.sum(1, keepdim=True)
            if not 0 <= guide_weight < float("inf"):
                raise ValueError("guide_weight must be finite and non-negative")
            reference = _relative(hint, guide_confidence)
            rotation = _orient(rest, reference, guide_confidence)
            # Linear least squares for camera translation using all visible joints.
            rays = (xy - camera[:, None, 2:]) / camera[:, None, :2]
            local = rest @ rotation.mT
            rhs = local[..., :2] - rays * local[..., 2:]
            weights2d = w[..., None] / w.sum(1)[:, None, None]
            center = (rays * weights2d).sum(1, keepdim=True)
            spread = ((rays - center).square() * weights2d).sum((1, 2))
            if (spread < 1e-12).any():
                raise ValueError("2D landmarks have no measurable extent")
            distance = (
                ((rays - center) * rhs * weights2d).sum((1, 2)) / spread
            ).clamp_min(0.2)
            lateral = ((rays * distance[:, None, None] - rhs) * weights2d).sum(1)
            shift = torch.cat([lateral, distance[:, None]], 1)
    copies = len(rotation) // n
    # Depth is positive. Optimizing a wrist ray decouples lateral motion from depth.
    z = shift[:, 2:].clamp_min(0.2)
    offset = shift[:, :2] / z
    depth = z.log().requires_grad_()
    axes = rotation[:, :2].contiguous().requires_grad_()
    pose = pose.repeat(copies, 1).requires_grad_()
    shape = shape.repeat(copies, 1).requires_grad_(model.shape_dim > 0)
    radius = ((xy[:, PALM] - xy[:, :1]).norm(dim=-1) * (w[:, PALM] > 0)).max(1).values
    radius = radius.clamp_min(2).repeat(copies)
    focal = camera[:, :2].mean(1).repeat(copies)
    delta = torch.zeros_like(offset, requires_grad=True)
    cameras = camera.repeat(copies, 1)
    target = xy.repeat(copies, 1, 1)
    weights = w.repeat(copies, 1)
    params = [axes, delta, depth, pose]
    if model.shape_dim:
        params.append(shape)
    optimizer = torch.optim.Adam(params, lr=0.04)

    def evaluate(warm=False):
        rot = _frame(axes)
        direction = offset + delta * (radius / focal)[:, None]
        trans = torch.cat((direction, torch.ones_like(depth)), 1) * depth.exp()
        relative = model(pose, shape) @ rot.mT
        xyz = relative + trans[:, None]
        uv = project(xyz, cameras)
        error = (uv - target).norm(dim=-1)
        # Smooth L1-like penalty with transition at 8% of the palm radius.
        r = error / radius[:, None]
        robust = 2 * 0.08 * ((r.square() + 0.08**2).sqrt() - 0.08)
        cost = (robust * weights).sum(1) / weights.sum(1)
        if reference is not None:
            diff = (_relative(relative, guide_confidence) - reference).square().sum(-1)
            deviation = (
                diff.mean(1)
                if guide_confidence is None
                else (diff * guide_confidence).sum(1)
            )
            cost = cost + (1.0 if warm else guide_weight) * deviation
        cost = cost + 0.00012 * pose.square().sum(1)
        if model.shape_dim:
            cost = cost + 0.0003 * shape.square().sum(1)
        return cost, xyz, uv, error, rot, trans

    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 0.04 * (1 - 0.96 * step / steps)
        optimizer.zero_grad(set_to_none=True)
        cost, _, _, _, rot, trans = evaluate(warm=step < steps // 3)
        if on_iteration is not None:
            on_iteration(step, *(x.detach() for x in (cost, pose, shape, rot, trans)))
        cost.sum().backward()
        optimizer.step()
        with torch.no_grad():
            depth.clamp_(min=-1.6)
    with torch.no_grad():
        cost, xyz, uv, error, rot, trans = evaluate()
        cost = cost.masked_fill((xyz[..., 2] <= 0).any(1) | ~cost.isfinite(), torch.inf)
        if on_iteration is not None:
            on_iteration(steps, cost, pose.detach(), shape.detach(), rot, trans)
        best = cost.view(copies, n).argmin(0) * n + torch.arange(n, device=device)
        if not cost[best].isfinite().all():
            raise ValueError("No valid solution in front of the camera")
        mean = (error * weights).sum(1) / weights.sum(1)
        return {
            key: val[best]
            for key, val in {
                "joints_m": xyz,
                "projected_px": uv,
                "rotation": rot,
                "translation_m": trans,
                "pose": pose,
                "shape": shape,
                "mean_error_px": mean,
                "objective": cost,
            }.items()
        }
