"""Recompute the published tables from anonymous scalar measurements, in mm."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent / "measurements"
STAGES = ("matched", "fusion", "shared", "smooth")
ADAPTERS = ("hamer", "wilor", "mobrecon", "graphormer")


def read(folder, name, columns, rows):
    path = folder / (name + ".csv")
    a = np.genfromtxt(path, names=True, delimiter=",", dtype=np.float64, ndmin=1)
    if a.dtype.names != tuple(columns) or len(a) != rows:
        raise ValueError(f"Unexpected columns or coverage in {path}")
    if not all(np.isfinite(a[k]).all() and (a[k] >= 0).all() for k in columns):
        raise ValueError(f"Invalid measurement in {path}")
    return a


def change(start, end, shift):
    delta = end - start
    return dict(before=start.mean(), after=end.mean(), shift=shift.mean(),
                p95_abs_delta=np.percentile(abs(delta), 95),
                worse_gt_1=int((delta > 1).sum()), better_gt_1=int((delta < -1).sum()))


def report(folder=ROOT):
    adapters = {}
    fields = ("frozen", "rerun", "converted", "adapter_shift", "fit_shift")
    for key in ADAPTERS:
        a = read(folder, key, fields, 48)
        adapters[key] = {k: a[k].mean() for k in fields}
    g = read(folder, "graphormer_tta",
             ("base", "mesh", "joint", "base_o", "mesh_o", "joint_o",
              "mesh_shift", "joint_shift", "mesh_wrist", "joint_wrist"), 3960)
    w = read(folder, "wilor_refine",
             ("base", "replay", "refined", "replay_shift", "refined_shift"), 3960)
    pairs = {
        "wilor_replay": change(w["base"], w["replay"], w["replay_shift"]),
        "wilor_2d": change(w["replay"], w["refined"], w["refined_shift"]),
        "mesh": change(g["base"], g["mesh"], g["mesh_shift"]),
        "joint": change(g["base"], g["joint"], g["joint_shift"]),
    }
    wins = g["joint"] < g["mesh"]
    wrist_wins = g["joint_wrist"] < g["mesh_wrist"]
    alignment = {
        "mesh_reflections_allowed": change(g["base_o"], g["mesh_o"], g["mesh_shift"]),
        "joint_reflections_allowed": change(g["base_o"], g["joint_o"], g["joint_shift"]),
        "affected_base_rows": int((abs(g["base"] - g["base_o"]) > 1e-6).sum()),
        "mesh_closer_to_source": int((g["mesh_shift"] < g["joint_shift"]).sum()),
        "joint_wins_pa": int(wins.sum()),
        "joint_wins_wrist": int(wrist_wins.sum()),
        "winner_changed": int((wrist_wins != wins).sum()),
        "median_shift_delta": np.median(g["joint_shift"] - g["mesh_shift"]),
        "median_pa_delta": np.median(g["joint"] - g["mesh"]),
    }
    fields = [s + "_" + k for s in STAGES for k in ("j", "v")]
    d = read(folder, "dexycb", ["n", *fields, "worse_gt_5", "fallback"], 200)
    n = d["n"]
    if (n < 1).any() or n.sum() != 13016 or any(
        (d[k] > n).any() or (d[k] % 1 != 0).any() for k in ("n", "worse_gt_5", "fallback")
    ):
        raise ValueError("Invalid DexYCB counts")
    # Input columns are sequence sums. Give every instant equal weight.
    multi = {s: {k: d[s + "_" + k].sum() / n.sum() for k in ("j", "v")} for s in STAGES}
    multi.update(instants=int(n.sum()), sequences=len(n), fallback=int(d["fallback"].sum()),
                 improved_sequences=int((d["smooth_v"] < d["shared_v"]).sum()),
                 worse_gt_5=int(d["worse_gt_5"].sum()))
    anyhand = {}
    for key in ("hamer", "wilor"):
        fields = ["j", "v", "f5", "f15", "replay_v"]
        a = read(folder, key + "_checkpoints", [s + "_" + f
                 for s in ("original", "anyhand") for f in fields], 3960)
        delta = a["anyhand_v"] - a["original_v"]
        anyhand[key] = {k: a[k].mean() for k in a.dtype.names}
        anyhand[key].update(improved=int((delta < 0).sum()), median_delta=np.median(delta))
    return {"adapters": adapters, "paired": pairs, "alignment": alignment,
            "dexycb": multi, "anyhand": anyhand}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(report(args.measurements), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
