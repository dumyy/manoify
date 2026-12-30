"""Reduce local predictions to paired error measurements. Never save input geometry."""
import argparse
from pathlib import Path

import numpy as np

from manoify.evaluate import _distance, _pa

from .report import STAGES


def write(folder, name, columns, data):
    rows = np.column_stack(data)
    if not len(rows) or rows.shape[1] != len(columns) or not np.isfinite(rows).all():
        raise ValueError(f"Incomplete or invalid rows for {name}")
    folder.mkdir(parents=True, exist_ok=True)
    # Keep pairing within a table. Do not preserve the input order or sample IDs.
    rows = rows[np.lexsort(rows.T[::-1])]
    np.savetxt(folder / (name + ".csv"), rows, fmt="%.11g", delimiter=",",
               comments="", header=",".join(columns))


def ids_for(archive, expected=None):
    ids = archive["ids"]
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected unique 1D sample IDs")
    if expected is not None and not np.array_equal(ids, expected):
        raise ValueError("Sample IDs or order differ")
    return ids


def surface(data, prefix=""):
    v, j = data[prefix + "v"], data[prefix + "j"]
    n = len(data["ids"])
    if v.shape != (n, 778, 3) or j.shape != (n, 21, 3):
        raise ValueError("Expected 778 vertices and 21 joints per sample")
    return v.astype(float) - j[:, :1].astype(float)


def orthogonal(x, y):
    """Historical alignment permits mirror transforms."""
    a = x - x.mean(1, keepdims=True)
    b = y - y.mean(1, keepdims=True)
    u, s, vt = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    norm = (a * a).sum((1, 2))
    if (norm < 1e-20).any():
        raise ValueError("Collapsed surface")
    return _distance((a @ (u @ vt)) * (s.sum(1) / norm)[:, None, None], b)


def paired(reference, graph, wilor, replay, out):
    with np.load(reference) as ref:
        ids = ids_for(ref)
        y = surface(ref)
    with np.load(graph) as g:
        ids_for(g, ids)
        x, a, b = (surface(g, tag) for tag in ("base_", "mesh_", "points_"))
        write(out, "graphormer_tta",
              ["base", "mesh", "joint", "base_o", "mesh_o", "joint_o",
               "mesh_shift", "joint_shift", "mesh_wrist", "joint_wrist"],
              [_pa(x, y), _pa(a, y), _pa(b, y), orthogonal(x, y),
               orthogonal(a, y), orthogonal(b, y), _distance(a, x),
               _distance(b, x), _distance(a, y), _distance(b, y)])
    with np.load(wilor) as w, np.load(replay) as r:
        ids_for(w, ids)
        ids_for(r, ids)
        x, a, b = surface(w, "base_"), surface(r), surface(w, "ua_")
        write(out, "wilor_refine", ["base", "replay", "refined", "replay_shift", "refined_shift"],
              [_pa(x, y), _pa(a, y), _pa(b, y), _distance(x, a), _distance(a, b)])


def dex(errors, observations, out):
    with np.load(observations) as data:
        ids = ids_for(data)
        hit = data["hit"]
        if hit.shape != (len(ids), 8) or not np.isin(hit, [0, 1]).all():
            raise ValueError("Expected eight detection flags per instant")
        fallback = hit.sum(1) < 2
    groups = [str(i).rsplit("/", 1)[0] for i in ids]
    _, index = np.unique(groups, return_inverse=True)

    def sums(x):
        if x.shape != ids.shape:
            raise ValueError("Expected one measurement per instant")
        return np.bincount(index, weights=x)

    cols = {"n": np.bincount(index)}
    vertices = {}
    for stage in STAGES:
        tag = stage if stage == "matched" else "mesh-" + stage
        with np.load(errors / (tag + ".npz")) as data:
            ids_for(data, ids)
            vertices[stage] = data["v"]
            for k in ("j", "v"):
                cols[stage + "_" + k] = sums(data[k])
    cols["worse_gt_5"] = sums(vertices["smooth"] - vertices["shared"] > 5)
    cols["fallback"] = sums(fallback)
    write(out, "dexycb", list(cols), list(cols.values()))


def checkpoints(folder, out):
    for model in ("hamer", "wilor"):
        columns, values, ids = [], [], None
        for variant in ("original", "anyhand"):
            with np.load(folder / f"{model}-{variant}-replay.npz") as data:
                ids = ids_for(data, ids)
                raw, replay = data["raw"], data["rep"]
                if raw.shape != (len(ids), 4) or raw.shape != replay.shape:
                    raise ValueError("Expected four scores for each checkpoint result")
                columns.extend(variant + "_" + s for s in ("j", "v", "f5", "f15", "replay_v"))
                values.extend([*raw.T, replay[:, 1]])
        write(out, model + "_checkpoints", columns, values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for fn, names in ((paired, ["reference", "graph", "wilor", "replay"]),
                      (dex, ["errors", "observations"]), (checkpoints, ["folder"])):
        p = commands.add_parser(fn.__name__)
        for name in names:
            p.add_argument("--" + name, required=True, type=Path)
        p.add_argument("--out", required=True, type=Path)
        p.set_defaults(run=fn)
    options = vars(parser.parse_args())
    run = options.pop("run")
    run(**options)
