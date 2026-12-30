"""Evaluate saved outputs without feeding reference annotations to either model."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def align(x, y):
    # Umeyama similarity fit, forbidding reflections.
    a = x - x.mean(1, keepdims=True)
    b = y - y.mean(1, keepdims=True)
    u, s, vh = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    sign = np.sign(np.linalg.det(u @ vh))
    u[:, :, 2] *= sign[:, None]
    s[:, 2] *= sign
    scale = s.sum(1) / (a * a).sum((1, 2))
    return (a @ (u @ vh)) * scale[:, None, None] + y.mean(1, keepdims=True)


def metrics(x, y, uv, target):
    err = np.linalg.norm((x - x[:, :1]) - (y - y[:, :1]), axis=-1) * 1000
    pa = np.linalg.norm(align(x, y) - y, axis=-1).mean(1) * 1000
    pixels = np.linalg.norm(uv - target, axis=-1).mean(1)
    return {
        "mpjpe_mm": err.mean(1),
        "tip_mm": err[:, 4::4].mean(1),
        "pa_mm": pa,
        "pixels": pixels,
    }


def summarize(m):
    return {
        **{k: float(np.mean(v)) for k, v in m.items()},
        "p90_mm": float(np.percentile(m["mpjpe_mm"], 90)),
    }


def compare(new, base):
    d = new["mpjpe_mm"] - base["mpjpe_mm"]
    rng = np.random.default_rng(20261223)
    boot = rng.choice(d, (5000, len(d))).mean(1)
    return {
        "delta_mm": float(d.mean()),
        "wins": int((d < 0).sum()),
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "predictions", "fits", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    rows = json.loads(args.predictions.read_text())
    with ZipFile(args.archive) as z:
        gt = np.array(json.loads(z.read("evaluation_xyz.json")), dtype=np.float64)
        cam = np.array(json.loads(z.read("evaluation_K.json")))
    image = gt @ cam.transpose(0, 2, 1)
    target = image[:, :, :2] / image[:, :, 2:]
    fits = np.load(args.fits, allow_pickle=False)
    all_ids = np.array([r["id"] for r in rows])
    keep = np.array(["xyz" in r for r in rows])
    ids = all_ids[keep]
    assert np.array_equal(all_ids, fits["rtm2d_ids"])
    views = {
        k: np.array([r[k] for r in rows if "xyz" in r]) for k in ("mp", "rtm", "xyz")
    }
    terms = {"raw": metrics(views["xyz"], gt[ids], views["mp"], target[ids])}
    report = {
        "n": len(rows),
        "paired": len(ids),
        "missed": all_ids[~keep].tolist(),
        "rtm_all": summarize(
            metrics(
                fits["rtm2d_joints_m"],
                gt[all_ids],
                fits["rtm2d_projected_px"],
                target[all_ids],
            )
        ),
        "rtm_detector_px": float(
            np.linalg.norm(views["rtm"] - target[ids], axis=-1).mean()
        ),
    }
    for key in ("rtm2d", "mp2d", "init", "guided", "cross", "rtminit", "selected"):
        mask = keep if key == "rtm2d" else slice(None)
        assert np.array_equal(ids, fits[key + "_ids"][mask])
        terms[key] = metrics(
            fits[key + "_joints_m"][mask].astype(float),
            gt[ids],
            fits[key + "_projected_px"][mask],
            target[ids],
        )
    report["paired_metrics"] = {k: summarize(v) for k, v in terms.items()}
    report["comparisons"] = {
        k + "-" + b: compare(terms[k], terms[b])
        for k, b in (
            ("selected", "rtm2d"),
            ("rtminit", "rtm2d"),
            ("selected", "raw"),
            ("cross", "raw"),
            ("cross", "rtm2d"),
            ("cross", "guided"),
            ("guided", "raw"),
            ("init", "mp2d"),
            ("guided", "init"),
        )
    }
    report["selected_3d"] = int(fits["selected_3d"].sum())
    xyz = fits["rtm2d_joints_m"].copy()
    proj = fits["rtm2d_projected_px"].copy()
    xyz[keep] = fits["selected_joints_m"]
    proj[keep] = fits["selected_projected_px"]
    report["selected_all"] = summarize(metrics(xyz, gt[all_ids], proj, target[all_ids]))
    print(json.dumps(report, indent=1, allow_nan=False))
    report["by_image"] = [
        {
            "id": int(idx),
            **{
                k: {name: float(values[i]) for name, values in v.items()}
                for k, v in terms.items()
            },
        }
        for i, idx in enumerate(ids)
    ]
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
