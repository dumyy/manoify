"""Geometry for a measured object and for a local grasp inferred from contacts."""

import numpy as np
import torch


@torch.no_grad()
def align(template, path):
    """Proper rotations from a centered contact constellation to each frame."""
    center = path.mean(1, keepdim=True)
    u, _, vh = torch.linalg.svd((path - center).mT @ template)
    u[:, :, -1] *= torch.linalg.det(u @ vh)[:, None].sign()
    return u @ vh, center


@torch.no_grad()
def reference(path):
    """Generalized Procrustes mean. No prior scale or motion from the object."""
    if path.shape[1] < 3:
        return None
    centered = path - path.mean(1, keepdim=True)
    # Require two resolved directions in every frame, in millimetres.
    if (torch.linalg.svdvals(centered)[:, 1] < 2).any():
        return None
    template = centered[len(path) // 2]
    for _ in range(3):
        rot, _ = align(template, centered)
        template = (centered @ rot).mean(0)
    return template


def rigid_loss(path, template):
    # The least-squares minimizer for R,t can be held fixed for this derivative.
    rot, center = align(template, path)
    return (path - (template @ rot.mT + center)).square().sum(-1).mean()


def grip_track(frames, pins, stride):
    """Output segment-local transforms. Never extrapolate through a missing lock."""
    track = []
    start = 0
    while start < len(frames):
        ids = pins[start]
        end = start + 1
        while (
            end < len(frames)
            and np.array_equal(pins[end], ids)
            and frames[end]["index"] - frames[end - 1]["index"] == stride
        ):
            end += 1
        chosen = ids[ids >= 0]
        if len(chosen) >= 3 and end - start >= 2:
            path = torch.tensor(
                [np.asarray(f["v"])[chosen].tolist() for f in frames[start:end]],
                dtype=torch.float64,
            )
            template = reference(path * 1000)
            if template is not None:
                rot, center = align(template, path)
                poses = torch.eye(4, dtype=path.dtype).repeat(len(path), 1, 1)
                poses[:, :3, :3] = rot
                poses[:, :3, 3] = center[:, 0]
                track.append(
                    {
                        "start": start,
                        "poses": poses.tolist(),
                        "points": (template / 1000).tolist(),
                    }
                )
        start = end
    return track


def surface(sdf, bounds):
    """Surface nets on a bounded display grid. Fitting still uses the full SDF."""
    for limit in (41, 27, 17, 11):
        axes = [
            np.linspace(0, n - 1, min(limit, n)).round().astype(int)
            for n in sdf.shape[::-1]
        ]
        grid = sdf.T[np.ix_(*axes)]
        coords = [
            np.linspace(lo, hi, n)[a]
            for lo, hi, n, a in zip(*bounds, sdf.shape[::-1], axes, strict=True)
        ]
        shape = np.array(grid.shape) - 1
        total = np.zeros((*shape, 3))
        count = np.zeros(tuple(shape), dtype=int)
        quads = []
        for axis in range(3):
            step = np.eye(3, dtype=int)[axis]
            # Each sign-changing edge belongs to up to four adjacent cells.
            a = np.argwhere(np.diff(grid < 0, axis=axis))
            b = a + step
            va, vb = grid[tuple(a.T)], grid[tuple(b.T)]
            t = va / (va - vb)
            p = np.stack(
                [
                    c[a[:, k]] + t * (c[b[:, k]] - c[a[:, k]])
                    for k, c in enumerate(coords)
                ],
                1,
            )
            edges = []
            for shift in ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)):
                cell = a - np.roll(shift, axis)
                valid = ((cell >= 0) & (cell < shape)).all(1)
                idx = tuple(cell[valid].T)
                total[idx] += p[valid]
                count[idx] += 1
                edges.append(cell)
            ring = np.stack(edges, axis=1)
            ring[va >= 0] = ring[va >= 0, ::-1]
            quads.append(ring[((ring >= 0) & (ring < shape)).all((1, 2))])
        mask = count > 0
        if not mask.any() or mask.sum() > 5000:
            continue
        points = total[mask] / count[mask, None]
        ids = np.full(tuple(shape), -1)
        ids[mask] = np.arange(len(points))
        faces = ids[tuple(np.concatenate(quads).transpose(2, 0, 1))]
        if len(faces):
            return points.tolist(), np.concatenate(
                (faces[:, [0, 1, 2]], faces[:, [0, 2, 3]])
            ).tolist()
    # A thin feature may fall entirely between samples. Retain a point preview.
    spacing = (bounds[1] - bounds[0]) / (np.array(sdf.shape[::-1]) - 1)
    shell = np.argwhere(abs(sdf) <= 0.65 * max(spacing))[:, ::-1]
    shell = shell[:: max(1, int(np.ceil(len(shell) / 2400)))]
    return (bounds[0] + shell * spacing).tolist(), []


def validate_poses(poses, count):
    if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
        raise ValueError("物体轨迹与帧数不符")
    r = poses[:, :3, :3]
    if (
        not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-3)
        or not np.allclose(np.linalg.det(r), 1, atol=1e-3)
    ):
        raise ValueError("物体位姿需要刚性变换")


def restore_tool(saved, count):
    if not all(
        k in saved for k in ("object_vertices_m", "object_faces", "object_to_camera")
    ):
        raise ValueError("请提供物体顶点、三角形索引和逐帧位姿")
    poses = np.asarray(saved["object_to_camera"], dtype=float)
    validate_poses(poses, count)
    points = np.asarray(saved["object_vertices_m"], dtype=float)
    faces = np.asarray(saved["object_faces"])
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not 0 < len(points) <= 5000
        or not np.isfinite(points).all()
        or (
            faces.shape != (0,)
            and (
                faces.ndim != 2
                or faces.shape[1] != 3
                or not 0 < len(faces) <= 30000
                or faces.dtype.kind not in "iu"
                or faces.min() < 0
                or faces.max() >= len(points)
            )
        )
    ):
        raise ValueError("物体网格无效")
    return {"points": points.tolist(), "faces": faces.tolist(), "poses": poses.tolist()}
