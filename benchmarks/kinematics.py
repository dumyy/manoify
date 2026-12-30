"""Screen a directory of fitted MANO meshes."""

import argparse
import json
from pathlib import Path

import torch

from manoify.kinematics import (
    PAIRS,
    PARTS,
    Crossings,
    bend_from_points,
    crossing_length,
    evaluate,
    excess_deg,
    local_angles,
)

__all__ = [
    "PAIRS",
    "PARTS",
    "Crossings",
    "bend_from_points",
    "crossing_length",
    "evaluate",
    "excess_deg",
    "local_angles",
]


def main():
    from manoify import Mano

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder with hand-*.json fits")
    parser.add_argument(
        "mano", type=Path, help="Trusted MANO model used for these fits"
    )
    parser.add_argument("output", type=Path, help="New report JSON")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(3)
    files = sorted(args.folder.glob("hand-*.json"))
    if not files:
        parser.error("No hand-*.json files")
    rows = [json.loads(f.read_bytes()) for f in files]
    model = Mano(args.mano, pose_dim=len(rows[0]["pose"])).to(args.device)
    if any(
        r["model"] != "mano"
        or r["side"] != model.side
        or len(r["pose"]) != model.pose_dim
        for r in rows
    ):
        parser.error("Use a single matching MANO side and pose dimension")
    scores = list(
        evaluate(model, [r["pose"] for r in rows], [r["shape"] for r in rows])
    )

    def finger_hit(s):
        return any(not k.startswith("palm-") for k in s["crossings_mm"])

    summary = {
        "frames": len(rows),
        "range_frames": sum(s["range_count"] > 0 for s in scores),
        "large_twist_frames": sum(s["large_twist_count"] > 0 for s in scores),
        "finger_crossing_frames": sum(map(finger_hit, scores)),
    }
    output = {"summary": summary, "hands": {p.name: s for p, s in zip(files, scores)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(output, stream, allow_nan=False, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
