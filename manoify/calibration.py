"""Estimate dataset-specific landmarks from paired MANO meshes and points."""

import numpy as np
import torch


def map_joints_3d(joints, joint_map):
    """Gather a source skeleton into 21 wrist-first XYZ-confidence slots.

    joint_map[destination] is a zero-based source index or -1 for a missing
    joint. Units and coordinate axes are unchanged. No positions are inferred.
    """
    src = torch.as_tensor(joints, dtype=torch.float32)
    if src.ndim != 3 or not len(src) or not src.size(1) or src.size(2) not in (3, 4):
        raise ValueError("Expected a nonempty [B,N,3 or 4] source skeleton")
    order = torch.as_tensor(joint_map, device=src.device)
    if order.shape != (21,) or order.dtype not in (torch.int32, torch.int64):
        raise ValueError("joint_map must contain 21 integer indices")
    if ((order < -1) | (order >= src.size(1))).any():
        raise ValueError("joint_map contains an out-of-range source index")
    indices = order[order >= 0]
    if len(indices.unique()) != len(indices):
        raise ValueError("Use -1 for missing joints instead of duplicating landmarks")
    rows = src[:, order.clamp_min(0)]
    if src.size(2) == 3:
        rows = torch.cat((rows, torch.ones_like(rows[:, :, :1])), dim=2)
    return rows.masked_fill((order < 0)[None, :, None], 0.0)


def calibrate_regressor(vertices_m, joints_m, *, neighbors=32, ridge_mm=5.0):
    """Return a [21, 778] affine map from posed vertices to observed landmarks.

    Supply aligned [N,778,3] MANO meshes and [N,21,3 or 4] points in metres
    in the same frame. Optional confidences weight each calibration pair.
    Use a separate calibration set with varied poses and hand shapes.
    """
    v = np.asarray(vertices_m, dtype=np.float64)
    x = np.asarray(joints_m, dtype=np.float64)
    if v.ndim != 3 or v.shape[1:] != (778, 3) or not len(v):
        raise ValueError("Expected nonempty [N,778,3] MANO vertices")
    if x.ndim != 3 or x.shape[:2] != (len(v), 21) or x.shape[2] not in (3, 4):
        raise ValueError("Expected paired [N,21,3] or [N,21,4] landmarks")
    return _local_map(v, x, neighbors, ridge_mm)


def calibrate_surface(vertices_m, mano_vertices_m, *, neighbors=32, ridge_mm=2.0):
    """Learn a [778,V] source-to-MANO matrix from paired training meshes.

    Use one consistent source topology, side and vertex order. Both batches
    must be in metres and aligned per pair. Apply the matrix to new source
    vertices, then use fit_mesh on the resulting estimates in MANO order.
    """
    v = np.asarray(vertices_m, dtype=np.float64)
    x = np.asarray(mano_vertices_m, dtype=np.float64)
    if v.ndim != 3 or v.shape[2] != 3 or v.shape[1] < 3 or not len(v):
        raise ValueError("Expected nonempty [N,V,3] source vertices")
    if x.shape != (len(v), 778, 3):
        raise ValueError("Expected paired [N,778,3] MANO vertices")
    return _local_map(v, x, neighbors, ridge_mm)


def _local_map(v, x, neighbors, ridge_mm, *, penalty_mm2=None):
    n_src, n_dst = v.shape[1], x.shape[1]
    if not np.isfinite(v).all() or not np.isfinite(x).all():
        raise ValueError("Expected finite vertices and landmarks")
    if type(neighbors) is not int or not 1 <= neighbors <= n_src:
        raise ValueError(f"neighbors must be an integer in [1,{n_src}]")
    if not np.isfinite(ridge_mm) or ridge_mm <= 0:
        raise ValueError("ridge_mm must be positive and finite")
    w = x[:, :, 3] if x.shape[2] == 4 else np.ones(x.shape[:2])
    if (w < 0).any() or (w > 1).any() or (w.sum(0) == 0).any():
        raise ValueError("Need confidence in [0,1] and observations for every landmark")

    # Rank vertices without forming a per-frame pairwise distance tensor.
    # The squared landmark norm is constant across candidate vertices.
    v = v * 1000
    points = x[:, :, :3] * 1000
    distance = w.T @ np.einsum("nvc,nvc->nv", v, v)
    distance -= (
        2
        * (points * w[..., None]).transpose(1, 0, 2).reshape(n_dst, -1)
        @ v.transpose(0, 2, 1).reshape(-1, n_src)
    )
    if penalty_mm2 is not None:
        distance += w.sum(0)[:, None] * penalty_mm2
    result = np.zeros((n_dst, n_src))
    for j, ids in enumerate(np.argsort(distance, axis=1)[:, :neighbors]):
        # Minimize squared offsets plus ridge, subject to sum(a) = 1.
        # This preserves translations even when some coefficients are negative.
        delta = v[:, ids] - points[:, j, None]
        delta *= np.sqrt(w[:, j, None, None])
        design = delta.transpose(0, 2, 1).reshape(-1, neighbors)
        gram = design.T @ design / w[:, j].sum()
        a = np.linalg.solve(gram + np.eye(neighbors) * ridge_mm**2, np.ones(neighbors))
        result[j, ids] = a / a.sum()
    return result
