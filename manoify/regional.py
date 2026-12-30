"""Learn a source-specific vertex map with palm and regional corrections."""

from dataclasses import dataclass

import numpy as np

from .calibration import _local_map


def _align(vertices, template, mask):
    # Express the entire hand in this region's frame, removing translation
    # and proper rotation only. Shape and scale must remain observable.
    patch = vertices[:, mask]
    center = patch.mean(1, keepdims=True)
    ref = template[mask]
    cov = (patch - center).transpose(0, 2, 1) @ (ref - ref.mean(0))
    u, s, vh = np.linalg.svd(cov)
    if (s[:, 1] <= 1.0e-12).any():
        raise ValueError("Each region needs non-collinear source vertices")
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vh))[:, None]
    rot = u @ vh
    features = ((vertices - center) @ rot).reshape(len(vertices), -1)
    return features * (1000 / np.sqrt(vertices.shape[1])), rot


def _fit_correction(features, residual_mm, ridge_mm):
    # Solve on the smaller side of the design matrix. Fold the means into
    # an intercept so inference does not need the set of training pairs.
    n, p = features.shape
    mean = features.mean(0)
    target = residual_mm.reshape(n, -1)
    bias = target.mean(0)
    x = features - mean
    y = target - bias
    reg = n * ridge_mm**2
    if n < p:
        coef = x.T @ np.linalg.solve(x @ x.T + reg * np.eye(n), y)
    else:
        coef = np.linalg.solve(x.T @ x + reg * np.eye(p), x.T @ y)
    return np.vstack((coef, bias - mean @ coef))


@dataclass
class RegionalMap:
    """Callable source-to-MANO map for a fixed hand side and source order.

    The saved calibration includes a centered source template from the first
    training pair. Keep it with the local data from which it was estimated.
    """

    template: np.ndarray
    source_regions: np.ndarray
    target_regions: np.ndarray
    base: np.ndarray
    palm: np.ndarray
    local: np.ndarray

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**data)

    def __call__(self, vertices_m):
        """Map [B,V,3] source vertices in metres to [B,778,3] estimates."""
        v = np.asarray(vertices_m, dtype=np.float64)
        if (
            v.ndim != 3
            or v.shape[1:] != self.template.shape
            or not len(v)
            or not np.isfinite(v).all()
        ):
            raise ValueError("Expected a finite batch in calibrated source order")
        result = self.base @ v
        for region in np.unique(self.target_regions):
            x, r = _align(v, self.template, self.source_regions == region)
            if region == 0:
                palm = x @ self.palm[:-1] + self.palm[-1]
                result += palm.reshape(len(v), -1, 3) @ r.transpose(0, 2, 1) / 1000
            slots = self.target_regions == region
            coef = self.local[slots].reshape(-1, x.shape[1] + 1).T
            pred = x @ coef[:-1] + coef[-1]
            result[:, slots] += (
                pred.reshape(len(v), -1, 3) @ r.transpose(0, 2, 1) / 1000
            )
        return result.astype(np.float32)


def calibrate_regions(
    vertices_m,
    mano_vertices_m,
    source_weights,
    mano_weights,
    *,
    palm_ridge_mm=0.2,
    local_ridge_mm=0.2,
    blend=0.5,
    neighbors=32,
):
    """Learn from paired meshes in metres and comparable skinning weights.

    Both weight matrices use the same R anatomical columns, palm first.
    Provide [V,R] and [778,R] nonnegative weights with unit row sums.
    blend is the local contribution, a scalar or an array of R fractions.
    Use several subjects and poses, separately for each hand side.
    """
    v = np.asarray(vertices_m, dtype=np.float64)
    y = np.asarray(mano_vertices_m, dtype=np.float64)
    if v.ndim != 3 or v.shape[2] != 3 or len(v) < 2 or y.shape != (len(v), 778, 3):
        raise ValueError("Expected paired [N,V,3] and [N,778,3] training meshes")
    sw = np.asarray(source_weights, dtype=np.float64)
    tw = np.asarray(mano_weights, dtype=np.float64)
    if (
        sw.ndim != 2
        or sw.shape[0] != v.shape[1]
        or sw.shape[1] < 2
        or tw.shape != (778, sw.shape[1])
    ):
        raise ValueError("Expected matching [V,R] and [778,R] skinning weights")
    for w in (sw, tw):
        if (w < 0).any() or not np.allclose(w.sum(1), 1, atol=1.0e-5):
            raise ValueError("Skinning weights must be nonnegative and sum to one")
    if any(not np.isfinite(p) or p <= 0 for p in (palm_ridge_mm, local_ridge_mm)):
        raise ValueError("Ridge scales must be finite and positive")
    alpha = np.broadcast_to(np.asarray(blend, dtype=np.float64), (sw.shape[1],))
    if not np.isfinite(alpha).all() or (alpha < 0).any() or (alpha > 1).any():
        raise ValueError("Expected blend fractions in [0,1]")
    regions = tw.argmax(1)
    if 0 not in regions:
        raise ValueError("Column zero must identify the palm")
    # Penalize geometrically close but anatomically unrelated candidates.
    mismatch = 1 - np.sqrt(tw) @ np.sqrt(sw).T
    base = _local_map(v, y, neighbors, 2.0, penalty_mm2=20.0**2 * mismatch)
    template = v[0] - v[0].mean(0)
    source = np.full(v.shape[1], -1, dtype=np.int32)
    local = np.empty((778, 3, 3 * v.shape[1] + 1), dtype=np.float32)
    residual = (y - base @ v) * 1000
    for i in np.unique(regions):
        core = sw[:, i] > 0.65
        if core.sum() < 5:
            core = sw.argmax(1) == i
        if core.sum() < 3:
            raise ValueError(f"Too few source vertices for region {i}")
        source[core] = i
        x, r = _align(v, template, core)
        if i == 0:
            full = _fit_correction(x, residual @ r, palm_ridge_mm)
            palm = (full * np.repeat(1 - alpha[regions], 3)).astype(np.float32)
        slots = regions == i
        seg = _fit_correction(x, residual[:, slots] @ r, local_ridge_mm)
        local[slots] = alpha[i] * seg.T.reshape(-1, 3, x.shape[1] + 1)
    return RegionalMap(template, source, regions, base, palm, local)
