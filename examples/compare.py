"""Offline fit and score demo. Run with the installed manoify package."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from manoify import Skeleton
from manoify.evaluate import save_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/comparison"))
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    rng = torch.Generator().manual_seed(17)
    n = 12
    ids = [f"synthetic-{i:02d}" for i in range(n)]
    model = Skeleton()
    reference = model(
        torch.randn(n, model.pose_dim, generator=rng) * 0.22,
        torch.zeros(n, model.shape_dim),
    )
    reference[..., 2] += 0.5
    observed = reference + torch.randn(reference.shape, generator=rng) * 0.003
    # Reference geometry stays out of the fitter's JSON.
    data = {
        "side": "right",
        "sample_ids": ids,
        "unit": "m",
        "joints_3d": observed.tolist(),
    }
    source = root / "observations.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    save_predictions(root / "raw.npz", ids, joints_m=observed.numpy())
    subprocess.run(
        [
            sys.executable,
            "-m",
            "manoify",
            str(source),
            "--out",
            str(root / "fit"),
            "--solver",
            "lm",
            "--save-npz",
            "--preview",
        ],
        check=True,
    )
    save_predictions(root / "reference.npz", ids, joints_m=reference.numpy())
    subprocess.run(
        [
            sys.executable,
            "-m",
            "manoify.evaluate",
            "--reference",
            str(root / "reference.npz"),
            "--method",
            f"raw={root / 'raw.npz'}",
            "--method",
            f"fit={root / 'fit' / 'predictions.npz'}",
            "--dataset",
            "Skeleton",
            "--split",
            "synthetic",
            "--alignment",
            "wrist",
            "--out",
            str(root / "report.json"),
        ],
        check=True,
    )
    print(root / "report.json")


if __name__ == "__main__":
    main()
