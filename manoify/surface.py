"""Local surface queries for the experimental MANO collision solver.

Inputs use millimetres. Each query returns the two barycentric witnesses
as six indices, six signed coefficients and a unit gap gradient.
"""

import torch
from torch.nn.functional import normalize

from .collision import _constraints
from .kinematics import PAIRS

CONTACT_MODES = ("standard", "annotation")


@torch.no_grad()
def refine_contacts(
    model,
    pose,
    shape,
    rotation,
    wrist,
    observations,
    prior,
    *,
    mode="standard",
    margin=0.25,
    max_move_mm=1.0,
    batch_size=40,
):
    """Refine 45D MANO offsets. Return offsets and before/after crossing lengths.

    Use a prior from fit_prior(..., scale=0.8) and [B,21,4] XYZ in metres
    plus confidence. Standard runs one depth pass. Annotation additionally
    retries unresolved frames from the original fit using a local SDF.

    The second candidate is used only for a fully cleared frame. Both solves
    share a displacement budget relative to the same input, without stacking
    two successive pose corrections.
    """
    from .collision import refine

    if mode not in CONTACT_MODES:
        raise ValueError("Contact mode must be standard or annotation")
    if not callable(prior):
        raise TypeError("Contact refinement needs a fitted pose prior")

    def solve(method, inputs):
        return refine(
            model,
            *inputs,
            joint_prior=prior,
            surface=method,
            margin=margin,
            max_move_mm=max_move_mm,
            batch_size=batch_size,
        )

    initial = pose, shape, rotation, wrist, observations
    out, before, after = solve(depth, initial)
    if mode == "standard":
        return out, before, after
    pending = (after.sum(1) > 0).nonzero().flatten()
    if len(pending):
        alt, _, other = solve(sdf, [x[pending] for x in initial])
        clear = other.sum(1) == 0
        out[pending[clear]] = alt[clear]
        after[pending[clear]] = other[clear]
    return out, before, after


def refine_with_retry(*args, **kwargs):
    """Compatibility entry point for the two-pass annotation mode."""
    return refine_contacts(*args, mode="annotation", **kwargs)


def _dot(a, b):
    return (a * b).sum(-1)


def _pick(group, values, count):
    """Index of the smallest finite value per group. Ties use the first."""
    best = values.new_full((count,), torch.inf)
    best.scatter_reduce_(0, group, values, reduce="amin")
    idx = torch.arange(len(values), device=values.device)
    winners = (values == best[group]) & values.isfinite()
    pick = group.new_full((count,), len(values))
    pick.scatter_reduce_(
        0, group, torch.where(winners, idx, len(values)), reduce="amin"
    )
    return pick[pick < len(values)]


def _closest(point, tri):
    """Closest point on one triangle for each query, including edges."""
    edge = tri.roll(-1, 1) - tri
    normal = normalize(torch.linalg.cross(edge[:, 0], edge[:, 1]), dim=-1)
    v = point[:, None] - tri
    area = _dot(torch.linalg.cross(edge, v), normal[:, None]).roll(-1, 1)
    inside = (area >= 0).all(1) & (area.sum(1) > 1e-9)
    bary = area / area.sum(1, keepdim=True).clamp_min(1e-12)
    t = (_dot(v, edge) / _dot(edge, edge).clamp_min(1e-12)).clamp(0, 1)
    d2 = (v - edge * t[:, :, None]).square().sum(-1)
    one = (d2.argmin(1)[:, None] == torch.arange(3, device=point.device)).to(tri.dtype)
    out = one * (1 - t) + (one * t).roll(1, 1)
    bary = torch.where(inside[:, None], bary, out)
    offset = point - (bary[..., None] * tri).sum(1)
    return bary, offset, normal


def _faces(cross):
    """Face lists per region, padded by repeating the first face."""
    if not hasattr(cross, "region_faces"):
        rows = [torch.where(cross.region == i)[0] for i in range(6)]
        width = max(map(len, rows))
        cross.region_faces = torch.stack(
            [torch.cat([r, r[:1].expand(width - len(r))]) for r in rows]
        )
    return cross.region_faces


def _edge_samples(cross, mesh, contacts, row, pair):
    """Sample inside crossed edges, even if neither endpoint is inside."""
    f, a, b, _ = contacts
    group = torch.searchsorted(row * 15 + pair, f * 15 + cross.pairs[a, b])
    side = (cross.region[a] > cross.region[b]).long()
    g = group.repeat(2)
    side = torch.cat((side, 1 - side))
    verts = cross.faces[torch.cat((a, b))]
    target = cross.faces[torch.cat((b, a))]
    lo = torch.minimum(verts, verts.roll(-1, 1))
    hi = torch.maximum(verts, verts.roll(-1, 1))
    x = mesh[row[g, None], lo]
    y = mesh[row[g, None], hi]
    tri = mesh[row[g, None], target]
    n = normalize(
        torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), dim=-1
    )
    dn = _dot(y - x, n[:, None])
    t = _dot(tri[:, :1] - x, n[:, None]) / torch.where(dn.abs() > 1.0e-7, dn, 1.0)
    q = x + t[..., None] * (y - x)
    d = torch.linalg.cross(
        (tri.roll(-1, 1) - tri)[:, None], q[:, :, None] - tri[:, None]
    )
    inside = (_dot(d, n[:, None, None]) >= -1.0e-4).all(2)
    i, j = (inside & (t > 0) & (t < 1) & (dn.abs() > 1.0e-7)).nonzero(as_tuple=True)
    entries = torch.stack([g[i], side[i], lo[i, j], hi[i, j]], 1)
    keys, inv = torch.unique(entries, dim=0, return_inverse=True)
    # An outward normal gives negative derivative on entry, positive on exit.
    begin = mesh.new_zeros(len(keys))
    end = mesh.new_ones(len(keys))
    begin.scatter_reduce_(
        0, inv, torch.where(dn[i, j] < 0, t[i, j], 0.0), reduce="amax"
    )
    end.scatter_reduce_(0, inv, torch.where(dn[i, j] > 0, t[i, j], 1.0), reduce="amin")
    good = begin < end
    return keys[good], (begin[good] + end[good]) * 0.5


def sdf(cross, mesh, contacts, *, edges=True):
    """Bidirectional local signed distance to the opposing triangle mesh.

    The surface is open at region boundaries. The nearest face normal gives
    the local sign, and a direction check rejects back-facing correspondences.
    """
    row, pair, mask, axis = _constraints(cross, mesh, contacts, with_patch=True)
    side, g, src = mask.nonzero(as_tuple=True)
    source = src[:, None].expand(-1, 3)
    weights = mesh.new_zeros(len(src), 3)
    weights[:, 0] = 1
    if edges:
        keys, t = _edge_samples(cross, mesh, contacts, row, pair)
        g = torch.cat([g, keys[:, 0]])
        side = torch.cat([side, keys[:, 1]])
        source = torch.cat([source, keys[:, [2, 3, 3]]])
        weights = torch.cat([weights, torch.stack([1 - t, t, torch.zeros_like(t)], 1)])
    ids = torch.tensor(PAIRS, device=mesh.device)[pair].T
    # The nearest centroid is an upper bound. Test exactly every face
    # whose enclosing box can beat that bound, not just the nearest vertex.
    tri = mesh[:, cross.faces]
    lo, hi, center = tri.amin(2), tri.amax(2), tri.mean(2)
    pts = (mesh[row[g, None], source] * weights[..., None]).sum(1)
    faces = _faces(cross)[ids[1 - side, g]]
    batch = row[g, None]
    bound = (center[batch, faces] - pts[:, None]).square().sum(2).amin(1)
    box = torch.maximum(
        lo[batch, faces] - pts[:, None], pts[:, None] - hi[batch, faces]
    )
    k, j = (box.clamp_min(0.0).square().sum(2) <= bound[:, None] + 1e-4).nonzero(
        as_tuple=True
    )
    target = faces[k, j]
    bary, offset, normal = _closest(pts[k], tri[row[g[k]], target])
    near = _pick(k, offset.square().sum(1), len(pts))
    k, target = k[near], target[near]
    offset, bary, normal = offset[near], bary[near], normal[near]
    dist = offset.norm(dim=1)
    sign = torch.where(_dot(offset, normal) < 0, -1.0, 1.0)
    grad = torch.where(
        (dist > 1e-5)[:, None], normalize(offset, dim=-1) * sign[:, None], normal
    )
    expected = axis[g[k]] * (2 * side[k, None] - 1)
    valid = (_dot(grad, expected) > 0.1) & (dist < 12) & (sign < 0)
    select = _pick(g[k], (sign * dist).masked_fill(~valid, torch.inf), len(row))
    item = k[select]
    group = g[item]
    ix = torch.cat([source[item], cross.faces[target[select]]], 1)
    coef = torch.cat([weights[item], -bary[select]], 1)
    return row[group], pair[group], ix, coef, grad[select]


def _cross2(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def _projected_gap(a, b):
    """Minimum B minus A height on the overlap of two projected triangles.

    Heights are affine, so the minimum is at a projected vertex inside the
    other triangle or an edge-edge intersection. Return both barycentric points.
    """
    eye = torch.eye(3, device=a.device, dtype=a.dtype).expand(len(a), 3, 3)

    def contained(x, y):
        edges = y.roll(-1, 1) - y
        area = _cross2(edges[:, None], x[:, :, None] - y[:, None]).roll(-1, 2)
        s = area.sum(2, keepdim=True)
        bary = area / torch.where(s.abs() > 1.0e-7, s, 1.0)
        ok = (bary >= -1e-5).all(2) & (s[:, :, 0].abs() > 1.0e-7)
        return bary, ok

    u, i = contained(a, b)
    v, j = contained(b, a)
    da = (a.roll(-1, 1) - a)[:, :, None]
    db = (b.roll(-1, 1) - b)[:, None]
    diff = b[:, None] - a[:, :, None]
    det = _cross2(da, db)
    good = det.abs() > 1.0e-7
    denom = torch.where(good, det, 1.0)
    s, t = _cross2(diff, db) / denom, _cross2(diff, da) / denom
    good &= (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    de = eye.roll(-1, 1) - eye
    wa = torch.cat(
        [eye, v, (eye[:, :, None] + de[:, :, None] * s[..., None]).flatten(1, 2)], 1
    )
    wb = torch.cat(
        [u, eye, (eye[:, None] + de[:, None] * t[..., None]).flatten(1, 2)], 1
    )
    valid = torch.cat([i, j, good.flatten(1)], 1)
    gap = _dot(wb, b[:, None, :, 2]) - _dot(wa, a[:, None, :, 2])
    value, pos = gap.masked_fill(~valid, torch.inf).min(1)
    idx = torch.arange(len(a), device=a.device), pos
    return value, wa[idx], wb[idx]


def depth(cross, mesh, contacts):
    """Most negative directional gap over locally opposing surface patches."""
    row, pair, mask, axis = _constraints(cross, mesh, contacts, with_patch=True)
    e = torch.eye(3, device=mesh.device)[axis.abs().argmin(1)]
    x = normalize(torch.linalg.cross(axis, e), dim=-1)
    frame = torch.stack([x, torch.linalg.cross(axis, x), axis], 2)
    coords = (mesh[row] - mesh[row, :1]) @ frame
    ids = torch.tensor(PAIRS, device=mesh.device)[pair].T
    face = _faces(cross)[ids]

    # Limit the broad phase to faces with at least one local vertex and
    # normals facing the opposing patch.
    def patch(side):
        h = face[side]
        f = cross.faces[h]
        ix = torch.arange(len(h), device=h.device)[:, None, None]
        tri = coords[ix, f]
        orient = _cross2(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0])
        keep = mask[side][ix, f].any(2) & (orient * (1 - 2 * side) > 1e-6)
        count = keep.sum(1)
        width = int(count.max())
        pos = keep.to(torch.int32).topk(width, dim=1).indices
        index = torch.arange(len(h), device=h.device)[:, None], pos
        return h[index], tri[index], keep[index]

    fa, a, ka = patch(0)
    fb, b, kb = patch(1)
    loa, hia = a.amin(2), a.amax(2)
    lob, hib = b.amin(2), b.amax(2)
    overlap = (
        (hia[:, :, None, :2] >= lob[:, None, :, :2])
        & (hib[:, None, :, :2] >= loa[:, :, None, :2])
    ).all(-1)
    g, i, j = (
        overlap
        & ka[:, :, None]
        & kb[:, None, :]
        & (hia[:, :, None, 2] >= lob[:, None, :, 2])
    ).nonzero(as_tuple=True)
    good = cross.pairs[fa[g, i], fb[g, j]] >= 0
    g, i, j = g[good], i[good], j[good]
    gap, wa, wb = _projected_gap(a[g, i], b[g, j])
    idx = _pick(g, gap.masked_fill(gap > 0, torch.inf), len(row))
    g, i, j = g[idx], i[idx], j[idx]
    ix = torch.cat([cross.faces[fa[g, i]], cross.faces[fb[g, j]]], 1)
    return row[g], pair[g], ix, torch.cat([-wa[idx], wb[idx]], 1), axis[g]
