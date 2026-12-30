"""Offline temporal terms and optional error estimation for multiview MANO."""

import itertools
import math
from collections.abc import Mapping
from numbers import Real

import torch

from .kinematics import excess_deg, local_angles

WEAK_WEIGHT = 0.009533482308869776
QUALITY_FIELDS = (
    "median_view_residual_mm",
    "mean_view_residual_mm",
    "view_count",
    "sqrt_effective_views",
    "adjacent_speed_mm_per_interval",
)


def intervals(views, rows, device):
    """Keep the group order. A numeric sync ID can also be the frame number."""
    times = views.get("time", views["sync_id"])
    if torch.is_tensor(times):
        times = times.tolist()
    if not isinstance(times, (tuple, list)) or len(times) != len(views["sync_id"]):
        raise ValueError("Expected one time per view")
    if any(
        isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t)
        for t in (times[i] for group in rows for i in group)
    ):
        raise ValueError("Use numeric sync_id or provide finite views.time")
    if any(any(times[i] != times[group[0]] for i in group) for group in rows):
        raise ValueError("Synchronized views must have the same time")
    t = [times[group[0]] for group in rows]
    gaps = torch.tensor(
        [b - a for a, b in itertools.pairwise(t)], device=device, dtype=torch.float64
    )
    dt = (gaps / gaps.median()).float()
    if not (gaps > 0).all() or not dt.isfinite().all() or not (dt > 0).all():
        raise ValueError("Time must increase in order of first group appearance")
    return dt


def weak_penalty(model, pose, shape, vertices_mm, dt):
    # Normalize velocities to one typical sample interval. A robust penalty
    # limits the influence of rapid changes. Angles use a two-degree buffer.
    velocity = vertices_mm.diff(dim=0) / dt[:, None, None]
    change2 = velocity.diff(dim=0).square().sum(-1)
    motion = (72 * ((1 + change2 / 36).sqrt() - 1)).mean(1).sum()
    angles = local_angles(model.layer, pose, shape)[0]
    return WEAK_WEIGHT * motion + 0.04 * excess_deg(angles, margin=-2).square().sum()


def _coefficients(profile, device):
    if not isinstance(profile, Mapping) or profile.get("fields") != list(
        QUALITY_FIELDS
    ):
        raise ValueError("Invalid quality profile feature order")
    try:
        values = torch.tensor(
            [profile[k] for k in ("mean", "sd", "coef")],
            device=device,
            dtype=torch.float64,
        )
        offset = float(profile["offset"])
    except (KeyError, ValueError, TypeError, RuntimeError) as exc:
        raise ValueError("Invalid quality profile coefficients") from exc
    if (
        values.shape != (3, len(QUALITY_FIELDS))
        or not values.isfinite().all()
        or not (values[1] > 0).all()
        or not math.isfinite(offset)
    ):
        raise ValueError("Invalid quality profile coefficients")
    return (*values.unbind(), offset)


@torch.no_grad()
def estimate_error(profile, model, seed, views, index, camera_ids, dt):
    """Estimate MPVPE from observations and the independent LM seed only."""
    mean, sd, coef, offset = _coefficients(profile, views.device)
    v = model.geometry(seed["pose"], seed["shape"])[1] @ seed["rotation"].mT
    v = v + seed["translation_m"][:, None]
    init = (v - model.layer.J_regressor[:1] @ v) * 1000
    dist = (views * 1000 - init[index]).norm(dim=2).mean(1)
    counts = torch.bincount(index)
    median = torch.stack([d.quantile(0.5) for d in dist.split(counts.tolist())])

    def sums(x):
        return torch.segment_reduce(x, "sum", lengths=counts)

    # Camera reliability is only a feature. It does not reweight the fit.
    ratio = (dist + 1) / (median[index] + 1)
    reliability = torch.ones_like(dist)
    for camera in set(camera_ids):
        ids = [i for i, c in enumerate(camera_ids) if c == camera]
        value = ratio[ids].median().clamp(0.6, 2).rsqrt()
        reliability[ids] = 1 + (value - 1) * min(1.0, len(ids) / 8)
    reliability /= 1 + ((ratio - 1).relu() / 1.3).square()
    weights = reliability / sums(reliability)[index]
    speed = init.diff(dim=0).norm(dim=2).mean(1) / dt
    peak = torch.maximum(
        torch.nn.functional.pad(speed, (1, 0)), torch.nn.functional.pad(speed, (0, 1))
    )
    features = torch.stack(
        [
            median,
            sums(dist) / counts,
            counts.float(),
            sums(weights.square()).rsqrt(),
            peak,
        ],
        1,
    )
    score = (offset + ((features.double().log1p() - mean) / sd) @ coef).exp()
    if not score.isfinite().all() or not (score > 0).all():
        raise ValueError("Non-finite or non-positive predicted error")
    return score
