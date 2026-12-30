"""Geometric checks for MANO fits. Angles are screening measures, in degrees."""

import itertools

import torch
from torch.nn.functional import normalize


def local_angles(layer, offsets, betas):
    """Four non-thumb fingers in index/middle/ring/little order, MCP/PIP/DIP.

    offsets are [N,45] axis-angle offsets from the layer's mean in radians.
    Returns [N,4,3,3] intrinsic XYZ angles (flexion, side, axial rotation)
    and [N,4,3] swing-twist roll for a second axial rotation convention.
    """
    from smplx.lbs import batch_rodrigues

    rest = layer.v_template + torch.einsum("nb,vcb->nvc", betas, layer.shapedirs)
    joints = layer.J_regressor @ rest
    roots = joints[:, 1:13].unflatten(1, (4, 3))
    tips = rest[:, layer.vertex_joint_selector.extra_joints_idxs[[1, 2, 4, 3]]]
    direction = normalize(
        torch.cat((roots[:, :, 1:], tips[:, :, None]), 2) - roots, dim=-1
    )
    palm = normalize(
        torch.linalg.cross(joints[:, 1] - joints[:, 0], joints[:, 7] - joints[:, 0]),
        dim=-1,
    )
    hinge = normalize(torch.linalg.cross(direction, palm[:, None, None]), dim=-1)
    # Resolve handedness once with the mean flexion direction.
    mean = layer.hand_mean[:36].reshape(4, 3, 3)
    hinge = hinge * (hinge * mean).sum((1, 2, 3), keepdim=True).sign()
    side = torch.linalg.cross(direction, hinge)
    basis = torch.stack((hinge, side, direction), dim=-2)
    v = (offsets[:, :36] + layer.hand_mean[:36]).reshape(-1, 4, 3, 3)
    rot = batch_rodrigues(v.reshape(-1, 3)).reshape(-1, 4, 3, 3, 3)
    local = basis @ rot @ basis.mT
    angles = torch.stack(
        (
            torch.atan2(-local[..., 1, 2], local[..., 2, 2]),
            torch.asin(local[..., 0, 2].clamp(-1, 1)),
            torch.atan2(-local[..., 0, 1], local[..., 0, 0]),
        ),
        dim=-1,
    )
    roll = torch.atan2(
        local[..., 1, 0] - local[..., 0, 1], local[..., 0, 0] + local[..., 1, 1]
    )
    return torch.rad2deg(angles[:, [0, 1, 3, 2]]), torch.rad2deg(roll[:, [0, 1, 3, 2]])


def excess_deg(angles, margin=0):
    """Per-joint excess over the chosen flexion and lateral screening ranges."""
    low = angles.new_tensor([-45, -30, -35]) - margin
    high = angles.new_tensor([110, 135, 95]) + margin
    span = angles.new_tensor([35, 20, 20]) + margin
    flex, side = angles[..., 0], angles[..., 1]
    return torch.stack(
        (torch.maximum(low - flex, flex - high), side.abs() - span), -1
    ).clamp_min(0)


def bend_from_points(xyz, valid):
    """Unsigned PIP/DIP bend and valid masks for [N,21,3] wrist-first landmarks."""
    fingers = xyz[:, 5:].reshape(-1, 4, 4, 3)
    bones = fingers.diff(dim=2)
    unit = normalize(bones, dim=-1)
    cosine = (unit[:, :, :-1] * unit[:, :, 1:]).sum(-1)
    present = valid[:, 5:].reshape(-1, 4, 4).unfold(2, 3, 1).all(-1)
    present = present & (bones.norm(dim=-1) > 1e-8).unfold(2, 2, 1).all(-1)
    return torch.rad2deg(cosine.clamp(-1, 1).acos()), present


def _plane_interval(tris, dist, axis):
    # Intersect each triangle with the other triangle's plane. Project the
    # two crossing points onto the common line to get a 1D interval.
    projection = (tris * axis[:, None]).sum(-1)
    next_dist = dist.roll(-1, 1)
    crossed = (dist < 0) != (next_dist < 0)
    frac = dist / torch.where(crossed, dist - next_dist, 1.0)
    pos = projection + frac * (projection.roll(-1, 1) - projection)
    return pos.masked_fill(~crossed, torch.inf).amin(1), pos.masked_fill(
        ~crossed, -torch.inf
    ).amax(1)


def crossing_length(a, b):
    """Length of a proper noncoplanar triangle crossing, in input units (mm)."""

    def normal(t):
        return normalize(
            torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), dim=-1
        )

    na, nb = normal(a), normal(b)
    da = ((a - b[:, :1]) * nb[:, None]).sum(2)
    db = ((b - a[:, :1]) * na[:, None]).sum(2)

    def straddles(dist):
        return (dist.amin(1) < -1.0e-6) & (dist.amax(1) > 1.0e-6)

    axis = normalize(torch.linalg.cross(na, nb), dim=-1)
    a0, a1 = _plane_interval(a, da, axis)
    b0, b1 = _plane_interval(b, db, axis)
    length = (torch.minimum(a1, b1) - torch.maximum(a0, b0)).clamp_min(0)
    return torch.where(straddles(da) & straddles(db) & (length > 1.0e-5), length, 0.0)


PARTS = ("palm", "thumb", "index", "middle", "ring", "little")
PAIRS = tuple(itertools.combinations(range(len(PARTS)), 2))


class Crossings:
    """Finger–finger and palm–finger surface intersection length per region pair."""

    def __init__(self, layer):
        device = layer.v_template.device
        faces = torch.as_tensor(layer.faces.astype("int64"), device=device)
        weights = layer.lbs_weights[faces].mean(1)
        influence = weights[:, 1:].unflatten(1, (5, 3)).sum(2)
        region = torch.cat((weights[:, :1], influence[:, [4, 0, 1, 3, 2]]), 1).argmax(1)
        # Faces with vertices at most two mesh edges apart are local neighbors.
        n = len(layer.v_template)
        adj = torch.eye(n, device=device)
        adj[faces, faces.roll(1, 1)] = 1
        adj[faces, faces.roll(-1, 1)] = 1
        incidence = adj[faces].amax(1)
        allowed = (incidence @ incidence.T) == 0
        table = torch.full(
            (len(PARTS), len(PARTS)), -1, device=device, dtype=torch.long
        )
        for i, (u, v) in enumerate(PAIRS):
            table[u, v] = i
            table[v, u] = i
        self.pairs = table[region[:, None], region[None]].masked_fill(~allowed, -1)
        self.faces = faces
        self.region = region
        # Cluster faces by resting position within each region for box culling.
        xyz = layer.v_template[faces].mean(1)
        key = region * 10.0 + xyz[:, 0]
        order = key.argsort()
        self.order = torch.cat(
            (order, order.new_full(((-len(order)) % 16,), len(faces)))
        )
        self.blocks = torch.triu_indices(
            len(self.order) // 16, len(self.order) // 16, device=device
        )

    def __call__(self, vertices_m, *, return_contacts=False):
        """Return [N,15] lengths in mm and optionally the intersecting face pairs.

        Contact columns are frame, first face, second face, length in mm.
        Use small batches to limit scratch space.
        """
        contacts = []
        triangles = vertices_m[:, self.faces] * 1000
        lo, hi = triangles.amin(2), triangles.amax(2)
        # Padding is ignored by the narrow phase.
        order = self.order.clamp_max(len(self.faces) - 1)
        bl = lo[:, order].unflatten(1, (-1, 16)).amin(2)
        bh = hi[:, order].unflatten(1, (-1, 16)).amax(2)
        i, j = self.blocks
        keep = ((bh[:, i] >= bl[:, j]) & (bh[:, j] >= bl[:, i])).all(-1)
        frame, block = keep.nonzero(as_tuple=True)
        result = vertices_m.new_zeros(len(vertices_m) * len(PAIRS))
        for rows in torch.arange(len(frame), device=vertices_m.device).split(4096):
            t = frame[rows]
            a, b = self.order.view(-1, 16)[self.blocks[:, block[rows]]]
            x, y = a.clamp_max(len(self.faces) - 1), b.clamp_max(len(self.faces) - 1)
            overlap = (
                (hi[t[:, None], x][:, :, None] >= lo[t[:, None], y][:, None])
                & (hi[t[:, None], y][:, None] >= lo[t[:, None], x][:, :, None])
            ).all(-1)
            # A pair in different blocks can be in either face index order.
            u, v = x[:, :, None], y[:, None, :]
            pair = self.pairs[u, v]
            unique = (self.blocks[0, block[rows]] != self.blocks[1, block[rows]])[
                :, None, None
            ] | (u < v)
            ok = (
                overlap
                & unique
                & (pair >= 0)
                & (a[:, :, None] < len(self.faces))
                & (b[:, None, :] < len(self.faces))
            )
            r, h, k = ok.nonzero(as_tuple=True)
            f = t[r]
            length = crossing_length(
                triangles[f, x[r, h]].double(), triangles[f, y[r, k]].double()
            )
            result.index_add_(0, f * len(PAIRS) + pair[r, h, k], length.float())
            if return_contacts:
                contacts.append((f, x[r, h], y[r, k], length.float()))
        if return_contacts:
            frame, left, right, size = (torch.cat(col) for col in zip(*contacts))
            hit = size > 0
            return result.view(len(vertices_m), -1), (
                frame[hit],
                left[hit],
                right[hit],
                size[hit],
            )
        return result.view(len(vertices_m), -1)


@torch.no_grad()
def evaluate(model, pose, shape, batch_size=64):
    """Per-fit checks for same-side MANO poses and shapes in native model units.

    All measures are invariant to global rigid motion. No camera is needed.
    """
    layer = model.layer
    options = {"device": layer.v_template.device, "dtype": layer.v_template.dtype}
    pose = torch.as_tensor(pose, **options)
    shape = torch.as_tensor(shape, **options)
    if (
        pose.ndim != 2
        or not len(pose)
        or pose.shape[1] != model.pose_dim
        or shape.shape != (len(pose), model.shape_dim)
        or not pose.isfinite().all()
        or not shape.isfinite().all()
    ):
        raise ValueError("Expected matching finite MANO pose and shape batches")
    detector = Crossings(layer)
    for q, b in zip(pose.split(batch_size), shape.split(batch_size)):
        offsets = q @ layer.hand_components if layer.use_pca else q
        angles, roll = local_angles(layer, offsets, b)
        vertices = layer(
            hand_pose=q, betas=b, global_orient=q.new_zeros(len(q), 3)
        ).vertices
        length = detector(vertices)
        invalid = excess_deg(angles).amax(-1) > 0
        large = angles[..., 2].abs() > 30
        for xyz, alt, mm, limit, twist in zip(
            angles.tolist(),
            roll.tolist(),
            length.tolist(),
            invalid.tolist(),
            large.tolist(),
        ):
            yield {
                "angles_deg": xyz,
                "twist_check_deg": alt,
                "range_count": sum(map(sum, limit)),
                "large_twist_count": sum(map(sum, twist)),
                "crossings_mm": {
                    f"{PARTS[i]}-{PARTS[j]}": v for (i, j), v in zip(PAIRS, mm) if v > 0
                },
            }
