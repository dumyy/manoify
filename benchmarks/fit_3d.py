"""Measure MANO reconstruction from FreiHAND evaluation joints in metres."""

import argparse
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from manoify import Mano, fit_3d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "archive", type=Path, help="FreiHAND zip containing evaluation_xyz.json"
    )
    p.add_argument("vertices", type=Path, help="Matching evaluation vertices JSON")
    p.add_argument("mano", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--solver", choices=["adam", "lm"], default="adam")
    p.add_argument("--steps", type=int)
    p.add_argument("--joint-convention", choices=["mano", "freihand"], default="mano")
    p.add_argument("--pose-dim", type=int, default=30)
    p.add_argument("--pca-init-steps", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(3)
    ids = np.linspace(32, 3959, 256, dtype=int)
    with ZipFile(args.archive) as z:
        xyz = np.asarray(json.loads(z.read("evaluation_xyz.json")))[ids]
    vertices = json.loads(args.vertices.read_bytes())
    if len(vertices) != 3960:
        p.error("Expected 3960 evaluation meshes")
    mesh = np.array([vertices[i] for i in ids])
    del vertices
    model = Mano(
        args.mano, joint_convention=args.joint_convention, pose_dim=args.pose_dim
    ).to(args.device)
    if (
        model.side != "right"
        or mesh.shape != (256, 778, 3)
        or xyz.shape != (256, 21, 3)
    ):
        p.error("Check the right-hand model and evaluation arrays")
    args.out.mkdir(exist_ok=True, parents=True)
    summary = {}
    for mode in ("all", "masked"):
        obs = np.concatenate([xyz, np.ones_like(xyz[:, :, :1])], -1)
        if mode == "masked":
            obs[:, 4::4] = 0
        start = time.perf_counter()
        out = fit_3d(
            model,
            obs,
            solver=args.solver,
            steps=args.steps,
            pca_init_steps=args.pca_init_steps,
        )
        pred = out["joints_m"].cpu().numpy()
        seconds = time.perf_counter() - start
        with torch.no_grad():
            j, v = model.geometry(out["pose"], out["shape"])

            def world(x, out=out):
                return (
                    (x @ out["rotation"].mT + out["translation_m"][:, None])
                    .cpu()
                    .numpy()
                )

            np.testing.assert_allclose(world(j), pred, atol=1e-6)
            fitted = world(v)
        error = np.linalg.norm(pred - xyz, axis=-1) * 1000
        observed = (error * obs[:, :, 3]).sum(1) / obs[:, :, 3].sum(1)
        np.testing.assert_allclose(
            observed, out["mean_error_mm"].cpu().numpy(), atol=0.0001
        )
        np.testing.assert_allclose(out["rotation"].det().cpu().numpy(), 1, atol=1e-4)
        verror = np.linalg.norm(fitted - mesh, axis=-1).mean(1) * 1000
        tip = error[:, 4::4].mean(1)
        result = {
            "observed_mm": observed.mean(),
            "all_mm": error.mean(),
            "p90_mm": np.percentile(error.mean(1), 90),
            "max_mm": error.mean(1).max(),
            "tips_mm": tip.mean(),
            "vertices_mm": verror.mean(),
            "vertices_p90_mm": np.percentile(verror, 90),
            "hands_below_1mm": int((verror < 1).sum()),
            "seconds": seconds,
        }
        summary[mode] = result
        print(mode, result, flush=True)
        rows = [
            {
                "id": int(idx),
                "observed_mm": observed[i],
                "all_mm": error[i].mean(),
                "tips_mm": tip[i],
                "vertices_mm": verror[i],
            }
            for i, idx in enumerate(ids)
        ]
        (args.out / (mode + ".json")).write_text(
            json.dumps(rows, indent=2, allow_nan=False)
        )
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
