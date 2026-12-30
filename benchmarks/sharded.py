"""Score a frozen, ordered population in resumable chunks of saved predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from manoify import evaluate as scorer

from . import mesh_metrics


def encoded(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encoded(obj))
    tmp.replace(path)


def load_part(root, item):
    path = root / item["path"]
    if digest(path) != item["sha256"]:
        raise ValueError(f"Changed archive: {path}")
    return path


def plan_checks(plan):
    if "fit_context" in plan:
        context = plan["fit_context"]
        if not isinstance(context, dict) or set(context) != {
            "track",
            "calibration",
            "additional_frames",
        }:
            raise ValueError("Expected track, calibration and additional_frames")
        frames, source = context["additional_frames"], context["calibration"]
        if type(frames) is not int or frames < 0:
            raise ValueError("Expected a nonnegative additional frame count")
        if source is not None and (not isinstance(source, str) or not source.strip()):
            raise ValueError("Expected a calibration identifier or null")
        track = (
            "subject-adapted"
            if frames
            else "dataset-calibrated"
            if source
            else "zero-shot"
        )
        if context["track"] != track:
            raise ValueError(f"Declared observations require track {track}")
    for k in ("dataset", "split", "unit", "protocol"):
        if not isinstance(plan[k], str) or not plan[k].strip():
            raise ValueError(f"Missing {k}")
    names = plan["methods"]
    if not names or len(names) != len(set(names)) or "reference" in names:
        raise ValueError("Expected unique methods in baseline-first order")
    ids = scorer._ids(plan["ids"])
    if (
        not ids
        or len(ids) != plan["expected"]
        or plan["alignment"] not in ("wrist", "none")
    ):
        raise ValueError("Population or alignment mismatch")
    if [key for part in plan["parts"] for key in part["ids"]] != ids:
        raise ValueError("Shard IDs differ from the frozen population")
    for part in plan["parts"]:
        if not part["ids"] or set(part["archives"]) != set(names) | {"reference"}:
            raise ValueError("Missing shard or method")


def get_chunk(root, part, names, alignment, cache, key, similarity_scores):
    paths = {name: load_part(root, item) for name, item in part["archives"].items()}
    if cache.is_file():
        try:
            state = json.loads(cache.read_bytes())
            payload = state["payload"]
            if state["sha256"] == hashlib.sha256(encoded([key, payload])).hexdigest():
                return payload, True
        except (ValueError, KeyError, TypeError):
            pass
    ref = scorer._load(paths["reference"])
    if scorer._ids(ref["ids"]) != part["ids"]:
        raise ValueError("Reference order differs from manifest")
    methods = {name: scorer._load(paths[name]) for name in names}
    report = scorer.evaluate(ref, methods, alignment=alignment, include_pa_rows=True)
    payload = report["methods"]
    if similarity_scores:
        positions = {k: i for i, k in enumerate(ref["ids"])}
        for name, method in methods.items():
            for field, (metric, _) in scorer.FIELDS.items():
                if field not in ref or field not in method:
                    continue
                entry = payload[name]["metrics"][metric]
                rows = entry["orthogonal"] = {}
                for k, x in zip(method["ids"], method[field]):
                    if k not in entry["pa"]["by_id_mm"]:
                        continue
                    y = ref[field][positions[k]]
                    aligned, flip = mesh_metrics.similarity(x, y)
                    row = {
                        "error_mm": float(
                            np.linalg.norm(aligned - y, axis=-1).mean() * 1000
                        ),
                        "reflection": flip,
                    }
                    if metric == "mpvpe":
                        row.update(mesh_metrics.surface_scores(aligned, y))
                    rows[k] = row
    write(
        cache,
        {
            "payload": payload,
            "sha256": hashlib.sha256(encoded([key, payload])).hexdigest(),
        },
    )
    return payload, False


def combine(pieces):
    def summarize(rows):
        return scorer._summary(np.concatenate([row["values"] for row in rows]))

    scores = summarize(pieces)
    scores["pa"] = summarize(p["pa"] for p in pieces)
    scores["invalid"] = sum(p["invalid"] for p in pieces)
    if "orthogonal" in pieces[0]:
        totals = {}
        count = 0
        for p in pieces:
            for row in p["orthogonal"].values():
                count += 1
                for k, v in row.items():
                    totals[k] = totals.get(k, 0) + v
        scores["orthogonal"] = dict(
            n=count,
            reflections=totals.pop("reflection", 0),
            **{k: v / count for k, v in totals.items()},
        )
    pairs = [p["paired"] for p in pieces if "paired" in p]
    if pairs:
        n = sum(p["n"] for p in pairs)
        paired = scores["paired"] = {"n": n}
        if n:
            for k in (
                "baseline_mm",
                "method_mm",
                "delta_mm",
                "distance_to_baseline_mm",
            ):
                paired[k] = sum(p["n"] * p[k] for p in pairs if p["n"]) / n
            paired["wins"] = sum(p.get("wins", 0) for p in pairs)
    return scores


def run(manifest, out):
    manifest, out = Path(manifest), Path(out)
    plan = json.loads(manifest.read_bytes())
    plan_checks(plan)
    code = [digest(Path(p)) for p in (__file__, scorer.__file__, mesh_metrics.__file__)]
    supplemental = plan.get("orthogonal", False)
    if not isinstance(supplemental, bool):
        raise TypeError("orthogonal must be a boolean")
    versions = {"numpy": np.__version__}
    if supplemental:
        import scipy

        versions["scipy"] = scipy.__version__
    key = hashlib.sha256(encoded([plan, code, versions])).hexdigest()
    folder = out / key
    final = folder / "summary.json"
    rows = {k: [] for k in plan["methods"]}
    reused = 0
    for i, part in enumerate(plan["parts"]):
        chunk, hit = get_chunk(
            manifest.parent,
            part,
            plan["methods"],
            plan["alignment"],
            folder / f"{i:06d}.json",
            [key, i],
            supplemental,
        )
        reused += int(hit)
        for name, row in chunk.items():
            if rows[name] and row["metrics"].keys() != rows[name][0]["metrics"].keys():
                raise ValueError(f"Inconsistent metrics across shards: {name}")
            # Keep only scalar errors across chunks. Per-ID evidence stays on disk.
            row.pop("missing_ids")
            for metric in row["metrics"].values():
                metric["invalid"] = len(metric.pop("invalid_ids"))
                for group in (metric, metric["pa"]):
                    group["values"] = np.fromiter(group.pop("by_id_mm").values(), float)
            rows[name].append(row)
    result = {
        k: plan[k]
        for k in ("dataset", "split", "unit", "protocol", "alignment", "expected")
    }
    result.update(
        baseline=plan["methods"][0],
        manifest_sha256=digest(manifest),
        code_sha256=code,
        versions=versions,
        parts=len(plan["parts"]),
    )
    result["methods"] = {}
    for name, chunks in rows.items():
        submitted = sum(r["submitted"] for r in chunks)
        metrics = {
            m: combine([r["metrics"][m] for r in chunks]) for m in chunks[0]["metrics"]
        }
        result["methods"][name] = {
            "submitted": submitted,
            "missing": plan["expected"] - submitted,
            "metrics": metrics,
        }
    if "fit_context" in plan:
        result["fit_context"] = plan["fit_context"]
    write(final, result)
    return final, reused


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path, hits = run(args.manifest, args.out)
    print(f"{path} ({hits} cached shards)")
