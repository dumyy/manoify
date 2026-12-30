"""Compare saved hand predictions on identical sample IDs, without fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FIELDS = {"joints_m": ("mpjpe", 21), "vertices_m": ("mpvpe", 778)}


def _ids(values):
    ids = np.asarray(values)
    if ids.shape == (0,):
        return []
    if ids.ndim != 1 or ids.dtype.kind != "U" or any(not x.strip() for x in ids):
        raise ValueError("ids must be a vector of nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs")
    return ids.tolist()


def save_predictions(path, ids, *, joints_m=None, vertices_m=None, wrist_m=None):
    """Write NumPy arrays in metres. Missing predictions may omit the entire row."""
    arrays = {"ids": np.asarray(_ids(ids), dtype=str)}
    for key, x in (
        ("joints_m", joints_m),
        ("vertices_m", vertices_m),
        ("wrist_m", wrist_m),
    ):
        if x is not None:
            arrays[key] = np.asarray(x)
    _read(arrays, "none")
    with Path(path).open("wb") as f:
        np.savez_compressed(f, **arrays)


def _read(data, alignment):
    if "ids" not in data:
        raise ValueError("Missing sample ids")
    ids = _ids(data["ids"])
    fields = {}
    for key, (_, count) in FIELDS.items():
        if key in data:
            x = np.asarray(data[key], dtype=np.float64)
            if x.shape != (len(ids), count, 3):
                raise ValueError(f"Expected {key} with shape [N,{count},3]")
            fields[key] = x
    if not fields:
        raise ValueError("Provide joints_m or vertices_m")
    if "wrist_m" in data:
        wrist = np.asarray(data["wrist_m"], dtype=np.float64)
        if wrist.shape != (len(ids), 3):
            raise ValueError("Expected wrist_m with shape [N,3]")
    elif "joints_m" in fields:
        wrist = fields["joints_m"][:, 0]
    else:
        wrist = None
    if alignment == "wrist":
        if wrist is None:
            raise ValueError("Wrist alignment needs wrist_m or wrist-first joints_m")
        fields = {k: x - wrist[:, None] for k, x in fields.items()}
    return ids, fields


def _distance(x, y):
    return np.linalg.norm(x - y, axis=-1).mean(1) * 1000


def _pa(x, y):
    """Per-row similarity alignment, with proper rotations only."""
    a = x - x.mean(1, keepdims=True)
    b = y - y.mean(1, keepdims=True)
    u, s, vt = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, :, 2] *= sign[:, None]
    s[:, 2] *= sign
    norm = (a * a).sum((1, 2))
    # Do not report a PA success for a collapsed prediction.
    scale = np.divide(
        s.sum(1), norm, out=np.full_like(norm, np.nan), where=norm > 1e-20
    )
    return _distance((a @ (u @ vt)) * scale[:, None, None], b)


def _summary(x):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0, "mean_mm": None, "p90_mm": None}
    return {
        "n": len(x),
        "mean_mm": float(x.mean()),
        "p90_mm": float(np.percentile(x, 90)),
    }


def evaluate(reference, methods, *, alignment, include_pa_rows=False):
    """Score mappings of arrays. The first method is the paired baseline."""
    if alignment not in ("wrist", "none") or not methods:
        raise ValueError("Choose wrist or none alignment and at least one method")
    ids, gt = _read(reference, alignment)
    if not ids or not all(np.isfinite(x).all() for x in gt.values()):
        raise ValueError("Reference must be nonempty and finite")
    if any((np.ptp(x, axis=1).max(1) < 1e-10).any() for x in gt.values()):
        raise ValueError("Reference contains collapsed geometry")
    lookup = {key: i for i, key in enumerate(ids)}
    baseline = next(iter(methods))
    report = {
        "alignment": alignment,
        "samples": len(ids),
        "baseline": baseline,
        "methods": {},
    }
    base = {}
    for name, data in methods.items():
        keys, fields = _read(data, alignment)
        if not set(keys).issubset(lookup):
            raise ValueError(f"{name} has IDs outside the reference")
        if not fields.keys() & gt.keys():
            raise ValueError(f"{name} has no geometry in common with the reference")
        idx = np.array([lookup[k] for k in keys], dtype=int)
        row = {
            "submitted": len(keys),
            "missing_ids": sorted(set(ids) - set(keys)),
            "metrics": {},
        }
        for field, y in gt.items():
            if field not in fields:
                continue
            key = FIELDS[field][0]
            x = fields[field]
            valid = np.isfinite(x).all((1, 2))
            pos = idx[valid]
            x = x[valid]
            target = y[pos]
            errors = _distance(x, target)
            pa = _pa(x, target)
            summary = _summary(errors)
            summary.update(
                pa=_summary(pa),
                invalid_ids=[keys[i] for i in np.flatnonzero(~valid)],
                by_id_mm={ids[i]: float(e) for i, e in zip(pos, errors)},
            )
            if include_pa_rows:
                summary["pa"]["by_id_mm"] = {
                    ids[i]: float(e) for i, e in zip(pos, pa) if np.isfinite(e)
                }
            if name == baseline:
                base[key] = ({i: j for j, i in enumerate(pos)}, errors, x)
            elif key in base:
                order, old, source = base[key]
                match = np.array([i in order for i in pos], dtype=bool)
                loc = np.array([order[i] for i in pos[match]], dtype=int)
                if len(loc):
                    diff = errors[match] - old[loc]
                    summary["paired"] = {
                        "n": len(loc),
                        "baseline_mm": float(old[loc].mean()),
                        "method_mm": float(errors[match].mean()),
                        "delta_mm": float(diff.mean()),
                        "wins": int((diff < 0).sum()),
                        "distance_to_baseline_mm": float(
                            _distance(x[match], source[loc]).mean()
                        ),
                    }
                else:
                    summary["paired"] = {"n": 0}
            row["metrics"][key] = summary
        report["methods"][name] = row
    return report


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("ids", *FIELDS, "wrist_m") if k in z}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument(
        "--method",
        action="append",
        required=True,
        metavar="NAME=FILE",
        help="Repeat for each method, baseline first",
    )
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--alignment", required=True, choices=("wrist", "none"))
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    paths = {}
    for item in args.method:
        name, sep, value = item.partition("=")
        if not name.strip() or not sep or not value or name in paths:
            p.error("Each method needs a unique NAME=FILE")
        paths[name] = Path(value)
    if args.out.resolve() in {x.resolve() for x in [args.reference, *paths.values()]}:
        p.error("Output would overwrite an input")
    try:
        result = evaluate(
            _load(args.reference),
            {k: _load(v) for k, v in paths.items()},
            alignment=args.alignment,
        )
        result.update(
            dataset=args.dataset,
            split=args.split,
            reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        )
        for name, row in result["methods"].items():
            row["sha256"] = hashlib.sha256(paths[name].read_bytes()).hexdigest()
            for metric, s in row["metrics"].items():
                value = "n/a" if not s["n"] else f"{s['mean_mm']:.3f} mm"
                print(name, metric, value, f"({s['n']}/{result['samples']})")
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
