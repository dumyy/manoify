"""Sequence refinement with optional metric geometry. Internal lengths are mm."""

import numpy as np
import torch
from torch.nn.functional import grid_sample

from manoify.collision import _constraints
from manoify.solver import _frame

from . import objects


@torch.no_grad()
def separation_planes(cross, vertices):
    """Refresh local separating planes in mm without differentiating pair selection."""
    planes = []
    for start in range(0, len(vertices), 32):
        mesh = vertices[start : start + 32]
        _, contacts = cross(mesh / 1000, return_contacts=True)
        if contacts[0].numel():
            row, _, a, b, axis, _ = _constraints(cross, mesh, contacts)
            planes.append((row + start, a, b, axis))
    if planes:
        return tuple(torch.cat(items) for items in zip(*planes))
    return None


def intervals(prob, vis, pool, owner, connected, centers=None):
    """Require consecutive distinct observations. Never bridge a missing fit."""
    mask = (prob >= 0.5) & (vis[:, None] >= 0.5)
    fingers = mask[:, pool].sum(-1) >= 4
    iou = (mask[1:] & mask[:-1]).sum(1) / np.maximum(1, (mask[1:] | mask[:-1]).sum(1))
    stable = np.r_[False, (iou >= 0.8) & ((fingers[1:] & fingers[:-1]).sum(1) >= 3)]
    spans = []
    start = None
    first = np.searchsorted(owner, owner)
    for i, k in enumerate(owner):
        if start is not None and (
            not connected[i - 1] or not stable[owner[i - 1] + 1 : k + 1].all()
        ):
            if owner[i - 1] > owner[start]:
                spans.append((start, i))
            start = None
        # With measured poses, wait for evidence of a lift. Keep the grip
        # through a later pause, until contact changes or tracking breaks.
        previous = first[i] - 1
        lifted = centers is None or (
            previous >= 0
            and connected[previous]
            and np.linalg.norm(centers[first[i]] - centers[first[previous]]) >= 0.005
        )
        if start is None and stable[k] and lifted and first[i] == i:
            start = i
    if start is not None and owner[-1] > owner[start]:
        spans.append((start, len(owner)))
    return spans, fingers[owner]


def distance_field(grid, bounds, xyz):
    # grid_sample indexes an array stored in Z,Y,X order by X,Y,Z.
    unit = 2 * (xyz - bounds[0]) / (bounds[1] - bounds[0]) - 1
    return grid_sample(
        grid, unit[None, None], padding_mode="border", align_corners=True
    ).reshape(xyz.shape[:2])


def locate_wrist(joints, observations, camera):
    """Perspective translation in metres, with fixed wrist-relative 3D joints.

    IRLS over two ray equations per joint. Outliers are weighted in image
    space. No image residual enters the subsequent native pose optimizer.
    """
    xyz = np.asarray(joints, dtype=float)
    uv = np.asarray(observations, dtype=float)
    k = np.asarray(camera, dtype=float)
    rays = (uv[:, :2] - k[2:]) / k[:2]
    A = np.zeros((len(xyz), 2, 3))
    A[:, :, :2] = np.eye(2)
    A[:, :, 2] = -rays
    rhs = rays * xyz[:, 2:] - xyz[:, :2]
    confidence = np.clip(uv[:, 2], 0, 1)
    weight = confidence
    for _ in range(8):
        w = np.sqrt(weight[:, None]) * k[:2]
        t, _, rank, _ = np.linalg.lstsq(
            (A * w[:, :, None]).reshape(-1, 3), (rhs * w).ravel(), rcond=None
        )
        depth = xyz[:, 2] + t[2]
        if rank < 3 or (depth <= 0).any() or (confidence > 0).sum() < 4:
            raise ValueError("二维观测无法确定可靠的腕部平移")
        e = (A @ t - rhs) * k[:2] / depth[:, None]
        weight = confidence / np.sqrt(1 + (e**2).sum(1) / 16) / depth**2
    return t


@torch.no_grad()
def contact_depth(t, vertices, R, C, grid, bounds, pads, active, spans, probability):
    """Resolve monocular scale ambiguity along the wrist ray before local descent."""
    result = t.clone()
    offsets = torch.linspace(-1, 1, 81, device=t.device)
    radius = 0.5 * (bounds[1] - bounds[0]).norm() + 100
    for ix in active.any(1).nonzero().flatten().split(8):
        if not len(ix):
            continue
        ray = t[ix] / t[ix, 2:]
        depth = C[ix, 2:] + offsets * radius
        candidates = depth[:, :, None] * ray[:, None]
        relative = vertices[ix] - t[ix, None]
        xyz = (candidates[:, :, None] + relative[:, None] - C[ix, None, None]) @ R[
            ix, None
        ]
        dist = distance_field(grid, bounds, xyz.flatten(0, 1)).view(*xyz.shape[:-1])
        near = dist[:, :, pads].abs().amin(-1)
        mask = active[ix, None]
        cost = (near * mask).sum(2) / mask.sum(2)
        # A single fingertip can match either side of a grasp. Resolve it
        # with the whole predicted contact patch, including the palm.
        weights = (probability[ix] - 0.5).relu()
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-6)
        cost += 2 * (weights[:, None] * dist.abs()).sum(-1)
        cost += 0.4 * (-dist.amin(-1)).relu()
        cost += 0.01 * (depth - t[ix, 2:]).abs()
        cost[depth + relative[:, :, 2].amin(1, keepdim=True) <= 0] = torch.inf
        best, indices = cost.min(1)
        good = best < 60
        result[ix[good]] = candidates[good, indices[good]]
    # Within each stable lift use one robust object-space wrist seed. Do not
    # propagate across tracking gaps, releases, or between separate lifts.
    for a, b in spans:
        local = (R[a:b].mT @ (result[a:b] - C[a:b]).unsqueeze(2)).squeeze(2)
        result[a:b] = C[a:b] + R[a:b] @ local.median(0).values
    return result


def refine(
    model,
    cross,
    frames,
    stride,
    owner,
    prob,
    vis,
    obj,
    update,
    *,
    implicit=False,
    native=False,
):
    device = model.layer.hand_mean.device

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def column(key):
        return tensor([f[key] for f in frames])

    q0, b, r0 = map(column, ("pose", "shape", "rotation"))
    t0 = column("translation_m") * 1000
    mapping = tensor([f["mapping"]["source_to_crop"] for f in frames])
    scale, offset = mapping[:, 0, 0:1], mapping[:, :, 2]
    points = column("points")
    if not native:
        xy = (points[:, :, :2] - offset[:, None]) / scale[:, None]
        wt = points[:, :, 2]
    camera = column("camera")
    focal, center = camera[:, :2] / scale, (camera[:, 2:] - offset) / scale
    with torch.no_grad():
        j, v = model.geometry(torch.zeros_like(q0[:1]), b[:1])
        pool = (
            (v[0, :, None] - j[0, None, 4::4])
            .norm(dim=-1)
            .topk(32, dim=0, largest=False)
            .indices.T.cpu()
            .numpy()
        )
    connected = np.diff([f["index"] for f in frames]) == stride
    spans, hit = intervals(
        prob, vis, pool, owner, connected, None if obj is None else obj[2][:, :3, 3]
    )
    pins = np.full((len(frames), 5), -1, dtype=np.int64)
    scene = None
    if obj is None and (not hit.any() or not spans):
        return pins, None

    if obj is not None:
        sdf, box, poses, intrinsics = obj
        grid = tensor(sdf)[None, None] * 1000
        bounds = tensor(box) * 1000
        R, C = tensor(poses[:, :3, :3]), tensor(poses[:, :3, 3]) * 1000
        K = tensor(intrinsics)
        if not native:
            t0[:, :2] += (center - K[2:]) * t0[:, 2:] / focal
            t0[:, 2:] *= K[0] / focal[:, :1]
        focal, center = K[:2].expand_as(focal), K[2:].expand_as(center)
        cameras = torch.cat((focal * scale, center * scale + offset), dim=1)
        points, faces = objects.surface(sdf, box)
        scene = {"points": points, "faces": faces, "poses": poses.tolist()}
        if not hit.any():
            for i, f in enumerate(frames):
                f.update(
                    camera=cameras[i].tolist(), translation_m=(t0[i] / 1000).tolist()
                )
            return pins, scene
    link = tensor(connected)
    active = torch.as_tensor(hit, device=device)
    pads = torch.as_tensor(pool, device=device)

    def geometry(q, t, r):
        j, v = model.geometry(q, b)
        return j @ r.mT * 1000 + t[:, None], v @ r.mT * 1000 + t[:, None]

    def local(v):
        return (v - C[:, None]) @ R

    j0, v0 = geometry(q0, t0, r0)
    if native:
        t0 = contact_depth(
            t0, v0, R, C, grid, bounds, pads, active, spans, tensor(prob[owner])
        )
        j0, v0 = geometry(q0, t0, r0)
    locks = []
    moving = obj is not None

    def solve(seed, start, stop):
        qs, ts, rs = seed
        q = qs.clone().requires_grad_()
        t = ts.clone().requires_grad_(moving)
        axes = rs.mT[:, :2].clone().requires_grad_(moving)
        params = [{"params": [q], "lr": 0.012 if moving else 0.004}]
        if moving:
            params.extend([{"params": [t], "lr": 1.0}, {"params": [axes], "lr": 0.012}])
        opt = torch.optim.Adam(params)

        def velocity(x):
            return (
                x.diff(dim=0).flatten(1).square().sum(1) * link
            ).sum() / link.sum().clamp_min(1)

        steps = 145 if moving else 60
        for i in range(steps):
            if i % 20 == 0:
                update(
                    start + (stop - start) * i // steps,
                    ("物体防滑" if locks else "表面贴合") + f" · {i}/{steps}"
                    if moving
                    else f"抓握稳定 · {i}/{steps}",
                )
            if i in (steps * 5 // 8, steps * 7 // 8):
                for group in opt.param_groups:
                    group["lr"] *= 0.25
            opt.zero_grad(set_to_none=True)
            r = _frame(axes).mT if moving else r0
            current = q if moving else torch.where(locked, q, q0)
            j, v = geometry(current, t, r)
            dq, dt = current - q0, t - t0
            if native:
                # Anchor the existing temporal solution in wrist space. The
                # measured image ray constrains translation alone, not fingers.
                delta = j - j0 - dt[:, None]
                ray = t0[:, :2] / t0[:, 2:]
                loss = 3 * delta.square().sum(-1).mean()
                loss += 0.15 * (dt[:, :2] - ray * dt[:, 2:]).square().sum(1).mean()
            else:
                e = (
                    j[:, :, :2] / j[:, :, 2:].clamp_min(1) * focal[:, None]
                    + center[:, None]
                    - xy
                )
                loss = (
                    ((e.square().sum(-1) + 9).sqrt() - 3) * 6 * wt
                ).sum() / wt.sum().clamp_min(1)
            loss += 20 * dq.square().sum(1).mean() + 15 * velocity(dq)
            loss += 0.004 * (v - v0).square().sum(2).mean()
            if i % 10 == 0 or i == steps - 5:
                planes = separation_planes(cross, v)
            if planes:
                rows, left, right, axis = planes
                depth = ((v[rows, left] - v[rows, right]) * axis).sum(1)
                loss += (
                    (3.5 if native else 0.7)
                    * torch.relu(depth + 0.25).square().sum()
                    / len(v)
                )
            if moving:
                loss += 0.005 * dt.square().sum(1).mean() + 0.035 * velocity(dt)
                if len(t) >= 3:
                    loss += (
                        0.25
                        * (
                            t.diff(n=2, dim=0).square().sum(1) * link[1:] * link[:-1]
                        ).mean()
                    )
                loss += 10 * (r - r0).square().sum((1, 2)).mean() + 40 * velocity(
                    R.mT @ r
                )
                loc = local(v)
                dist = distance_field(grid, bounds, loc)
                penalty = torch.relu(-dist).square().sum(1).mean()
                loss += (0.04 if native else 0.2) * penalty
                surface = dist[:, pads]
                if native:
                    surface = surface.abs()
                loss += (0.12 if native else 0.35) * surface.amin(2)[
                    active
                ].square().mean()
            for window, ids, reference in locks:
                if moving:
                    path = loc[window][:, ids]
                    slip = path.diff(dim=0)
                    drift = path - path.mean(0)
                    loss += 0.08 * dist[window][:, ids].square().mean()
                    loss += 5.2 * ((slip.square().sum(-1) + 16).sqrt() - 4).mean()
                    loss += 1.44 * ((drift.square().sum(-1) + 36).sqrt() - 6).mean()
                elif implicit:
                    loss += 0.6 * objects.rigid_loss(v[window][:, ids], reference)
                else:
                    # Pair distances are invariant to the unknown object's rigid motion.
                    path = v[window][:, ids]
                    dev = torch.cdist(path, path) - reference
                    loss += 2.0 * ((dev.square() + 4).sqrt() - 2).mean()
            loss.backward()
            opt.step()
        return q.detach(), t.detach(), _frame(axes.detach()).mT if moving else r0

    locked = None
    seed = (q0, t0, r0)
    if moving:
        seed = solve(seed, 47, 68)
        with torch.no_grad():
            _, warm = geometry(*seed)
            distances = distance_field(grid, bounds, local(warm)).abs().cpu().numpy()
    for start, end in spans:
        window = slice(start, end)
        p = prob[owner[start] : owner[end - 1] + 1, pool].mean(0)
        valid = p >= 0.5
        if moving:
            d = distances[window][:, pool]
            valid &= (d <= 4).mean(0) >= 0.5
            p *= np.exp(-d.mean(0) / 4)
        use = valid.any(1) & (hit[window].mean(0) >= 0.5)
        ids = pool[np.arange(5), np.where(valid, p, -1).argmax(1)][use]
        if len(ids) < (2 if moving else 3):
            continue
        ids = torch.as_tensor(ids, device=device)
        reference = None
        if moving:
            if not native:
                qs, ts, rs = seed
                rel = R[window] @ R[start].T
                ts[window] = C[window] + rel @ (ts[start] - C[start])
                rs[window] = rel @ rs[start]
                qs[window] = qs[start].clone()
        elif implicit:
            reference = objects.reference(v0[window][:, ids])
            if reference is None:
                continue
        else:
            path = v0[window][:, ids]
            reference = torch.cdist(path, path).median(0).values
        pins[window, use] = ids.cpu().numpy()
        locks.append((window, ids, reference))
    if not locks and not moving:
        return pins, None
    locked = torch.as_tensor((pins >= 0).any(1), device=device)[:, None]
    q, t, r = solve(seed, 69 if moving else 47, 92) if locks else seed
    for i, f in enumerate(frames):
        if moving or (pins[i] >= 0).any():
            f["pose"] = q[i].tolist()
        if moving:
            f.update(
                camera=cameras[i].tolist(),
                translation_m=(t[i] / 1000).tolist(),
                rotation=r[i].tolist(),
            )
    return pins, scene
