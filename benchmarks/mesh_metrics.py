"""FreiHAND/HO3D-style similarity and surface metrics for single-hand rows.

Compare against the official evaluators separately from rotation-only PA.
Coordinates must be metres, with corresponding vertices in the same order.
"""

import numpy as np


def similarity(prediction, reference):
    x, y = (np.asarray(a, dtype=np.float64) for a in (prediction, reference))
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or not len(x):
        raise ValueError("Matching point arrays [N,3] required")
    x = x - x.mean(0)
    center = y.mean(0)
    y = y - center
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if not (np.isfinite(nx + ny) and min(nx, ny) > 1e-10):
        raise ValueError("Non-finite or collapsed geometry")
    x /= nx + 1e-8
    y /= ny + 1e-8
    left, s, right = np.linalg.svd(x.T @ y)
    rotation = left @ right
    return (x @ rotation) * (s.sum() * (ny + 1e-8)) + center, bool(
        np.linalg.det(rotation) < 0
    )


def surface_scores(aligned, reference):
    from scipy.spatial import cKDTree

    to_reference = cKDTree(reference).query(aligned)[0]
    to_prediction = cKDTree(aligned).query(reference)[0]
    results = {}
    for mm in (5, 15):
        p = np.mean(to_reference < mm / 1000)
        r = np.mean(to_prediction < mm / 1000)
        results[f"f{mm}"] = float(2 * p * r / (p + r)) if p + r else 0.0
    return results
