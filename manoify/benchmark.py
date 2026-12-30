"""Score consecutive prediction, conversion and refinement stages by sample ID."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .evaluate import FIELDS, _distance, _load, _read, evaluate


def _paired(previous, current):
    common = sorted(previous.keys() & current.keys())
    if not common:
        return {"n": 0}
    a, b = [np.array([x[i] for i in common]) for x in (previous, current)]
    diff = b - a
    return {
        "n": len(common),
        "before_mm": float(a.mean()),
        "after_mm": float(b.mean()),
        "delta_mm": float(diff.mean()),
        "p95_abs_delta_mm": float(np.percentile(abs(diff), 95)),
        "worse_over_1mm": int((diff > 1).sum()),
        "better_over_1mm": int((diff < -1).sum()),
    }


def stages(
    reference,
    *,
    prediction,
    original=None,
    converted=None,
    refined=None,
    alignment="wrist",
):
    """Each change is measured on valid paired IDs of two adjacent stages."""
    if refined is not None and converted is None:
        raise ValueError("Supply converted outputs before refinement")
    series = {
        k: v
        for k, v in (
            ("original", original),
            ("prediction", prediction),
            ("converted", converted),
            ("refined", refined),
        )
        if v is not None
    }
    if prediction is None or len(series) < 2:
        raise ValueError("Supply predictions and at least one adjacent stage")
    result = evaluate(reference, series, alignment=alignment, include_pa_rows=True)
    report = {
        "samples": result["samples"],
        "alignment": alignment,
        "pa": "proper_rotation",
        "stages": {},
        "transitions": {},
    }
    prev = None
    for name, info in result["methods"].items():
        record = {k: info[k] for k in ("submitted", "missing_ids")}
        report["stages"][name] = record
        for metric, stats in info["metrics"].items():
            record[metric] = {
                k: stats[k] for k in ("n", "mean_mm", "p90_mm", "invalid_ids")
            }
            record[metric]["pa"] = {
                k: stats["pa"][k] for k in ("n", "mean_mm", "p90_mm")
            }
            record[metric]["pa_excluded_ids"] = sorted(
                stats["by_id_mm"].keys() - stats["pa"]["by_id_mm"].keys()
            )
        if prev is not None:
            pairs = report["transitions"][prev + "_to_" + name] = {}
            earlier = result["methods"][prev]["metrics"]
            before_ids, a = _read(series[prev], alignment)
            after_ids, b = _read(series[name], alignment)
            pi = {v: i for i, v in enumerate(before_ids)}
            qi = {v: i for i, v in enumerate(after_ids)}
            for field, (metric, _) in FIELDS.items():
                if metric not in earlier or metric not in info["metrics"]:
                    continue
                first, last = earlier[metric], info["metrics"][metric]
                x, y = first["by_id_mm"], last["by_id_mm"]
                row = pairs[metric] = _paired(x, y)
                row["pa"] = _paired(first["pa"]["by_id_mm"], last["pa"]["by_id_mm"])
                common = sorted(x.keys() & y.keys())
                if common:
                    dist = _distance(
                        a[field][[pi[i] for i in common]],
                        b[field][[qi[i] for i in common]],
                    )
                    row.update(
                        shift_mean_mm=float(dist.mean()),
                        shift_p95_mm=float(np.percentile(dist, 95)),
                    )
        prev = name
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    keys = ("reference", "original", "prediction", "converted", "refined")
    for k in keys:
        p.add_argument("--" + k, type=Path, required=k in ("reference", "prediction"))
    p.add_argument("--alignment", choices=("none", "wrist"), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    paths = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
    if args.out.resolve() in {f.resolve() for f in paths.values()}:
        p.error("Output would overwrite an input")
    report = stages(**{k: _load(f) for k, f in paths.items()}, alignment=args.alignment)

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for part in iter(lambda: stream.read(1048576), b""):
                h.update(part)
        return h.hexdigest()

    report.update(
        dataset=args.dataset,
        split=args.split,
        sha256={k: digest(f) for k, f in paths.items()},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
