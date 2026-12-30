"""Fit all comparison arms from the same predictions. No labels are used."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from manoify import Mano, fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--mano", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(2)
    model = Mano(args.mano)
    if model.side != "right":
        raise ValueError("FreiHAND expects a right hand")
    rows = json.loads(args.predictions.read_text())
    a = {}
    for key, source, guide in [
        ("rtm2d", "rtm", None),
        ("mp2d", "mp", None),
        ("init", "mp", 0.0),
        ("guided", "mp", 0.15),
        ("cross", "rtm", 0.15),
        ("rtminit", "rtm", 0.0),
    ]:
        subset = rows if key == "rtm2d" else [r for r in rows if "xyz" in r]
        if not subset:
            raise ValueError("No detections")
        start = perf_counter()
        parts = []
        for ix in range(0, len(subset), args.batch):
            items = subset[ix : ix + args.batch]
            uv = np.array([r[source] for r in items])
            if source == "rtm":
                scores = np.array([r["score"] for r in items])
                confidence = np.clip(
                    scores / np.maximum(scores.max(1, keepdims=True), 1e-6), 0.05, 1.0
                )
                uv = np.dstack([uv, confidence])
            kw = (
                {}
                if guide is None
                else {"joints_3d": [r["xyz"] for r in items], "guide_weight": guide}
            )
            result = fit(model, uv, [r["camera"] for r in items], **kw)
            parts.append(result)
        a[key + "_ids"] = np.array([r["id"] for r in subset])
        for field in parts[0]:
            a[key + "_" + field] = torch.cat([part[field] for part in parts]).numpy()
        a[key + "_seconds"] = perf_counter() - start
        print(key, len(subset), round(a[key + "_seconds"], 2), "s", flush=True)
    paired = np.isin(a["rtm2d_ids"], a["rtminit_ids"])
    choose = a["rtminit_objective"] < a["rtm2d_objective"][paired]
    a["selected_ids"] = a["rtminit_ids"]
    a["selected_3d"] = choose
    for field in parts[0]:
        chosen = a["rtm2d_" + field][paired].copy()
        chosen[choose] = a["rtminit_" + field][choose]
        a["selected_" + field] = chosen
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out, **a)


if __name__ == "__main__":
    main()
