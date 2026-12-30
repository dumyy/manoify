"""Ordered prediction writers and joint PCK. Inputs are in camera metres."""

import json
from pathlib import Path

import numpy as np

# Positions in native MANO + thumb/index/middle/ring/little tips, in wrist-first order.
MANO_TO_HAND = [
    0,
    13,
    14,
    15,
    16,
    1,
    2,
    3,
    17,
    4,
    5,
    6,
    18,
    10,
    11,
    12,
    19,
    7,
    8,
    9,
    20,
]


def _order(expected, ids):
    expected, ids = list(expected), list(ids)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Expected a nonempty unique population")
    lookup = {key: i for i, key in enumerate(ids)}
    if len(lookup) != len(ids) or set(lookup) != set(expected):
        raise ValueError("Missing, duplicate or unknown prediction ID")
    return [lookup[k] for k in expected]


def _points(a, n, count):
    a = np.asarray(a)
    if a.shape != (n, count, 3) or a.dtype.kind not in "fi" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite [{n},{count},3] coordinates")
    return a


def write_hand_json(path, dataset, expected, ids, joints_m, vertices_m):
    """Stream two ordered arrays. For HO3D convert camera XYZ to OpenGL and native order.

    Use a separate official index to supply expected. A successful write checks
    coverage relative to that index only. No GT-based alignment is applied.
    """
    if dataset not in ("ho3d-v3", "freihand-v2"):
        raise ValueError("Expected ho3d-v3 or freihand-v2")
    ix = _order(expected, ids)
    j = _points(joints_m, len(ix), 21)
    v = _points(vertices_m, len(ix), 778)
    if dataset == "ho3d-v3" and (np.any(j[:, :, 2] <= 0) or np.any(v[:, :, 2] <= 0)):
        raise ValueError(
            "HO3D requires full camera coordinates with positive input depth"
        )
    inv = np.argsort(MANO_TO_HAND)
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        f.write("[[")
        for col, arr in enumerate((j, v)):
            if col:
                f.write("],[")
            for i, row in enumerate(ix):
                if i:
                    f.write(",")
                x = arr[row]
                if dataset == "ho3d-v3":
                    if not col:
                        x = x[inv]
                    x = x * np.array([1.0, -1.0, -1.0])
                f.write(json.dumps(x.tolist(), allow_nan=False, separators=(",", ":")))
        f.write("]]")
    tmp.replace(path)


def write_dex_csv(path, expected, ids, joints_m):
    """Use original integer dataset image indices including gaps for invalid GT."""
    expected = list(expected)
    if any(
        isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0
        for k in expected
    ):
        raise ValueError("DexYCB expects nonnegative integer image indices")
    ix = _order(expected, ids)
    arr = _points(joints_m, len(ix), 21)
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="ascii") as f:
        for idx, row in zip(expected, ix):
            mm = arr[row].astype(np.float64).ravel() * 1000
            f.write(str(idx) + "," + ",".join(format(v, ".12g") for v in mm) + "\n")
    tmp.replace(path)


def pck_auc(errors_mm):
    """Trapezoidal PCK integral over 100 inclusive thresholds from 0 to 50 mm."""
    a = np.asarray(errors_mm, dtype=float)
    if not a.size or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Expected nonempty finite nonnegative distances")
    x = np.sort(a.ravel())
    p = np.searchsorted(x, np.linspace(0, 50, 100), side="right") / x.size
    return float((p[1:] + p[:-1]).mean() / 2)
