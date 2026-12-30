"""Build input inventories independently of model predictions."""

import argparse
from pathlib import Path

import numpy as np

from .sharded import digest, write

CAMERAS = (
    "836212060125",
    "839512060362",
    "840412060917",
    "841412060263",
    "932122060857",
    "932122060861",
    "932122061900",
    "932122062010",
)


def _entry(root, path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return {"path": path.relative_to(root).as_posix(), "sha256": digest(path)}


def ordered_frames(source):
    keys = source.read_text(encoding="utf-8-sig").splitlines()
    for key in keys:
        parts = key.split("/")
        if (
            len(parts) != 2
            or not parts[0].replace("_", "").replace("-", "").isalnum()
            or not parts[1].isdigit()
        ):
            raise ValueError(f"Invalid sequence/frame: {key!r}")
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicate frame list")
    return keys


def image_index(root, dataset, split, *, frame_list=None):
    if dataset == "ho3d-v3":
        keys = ordered_frames(
            frame_list if frame_list is not None else root / f"{split}.txt"
        )
        if split == "evaluation" and len(keys) != 20137:
            raise ValueError("Incomplete HO3D v3 evaluation index")
        for key in keys:
            seq, frame = key.split("/")
            folder = root / split / seq
            yield {
                "id": key,
                "rgb": _entry(root, folder / "rgb" / f"{frame}.jpg"),
                "metadata": _entry(root, folder / "meta" / f"{frame}.pkl"),
            }
    elif dataset == "freihand-v2":
        folder = root / split / "rgb"
        paths = sorted(folder.glob("*.jpg"))
        if split == "evaluation" and len(paths) != 3960:
            raise ValueError("Incomplete FreiHAND evaluation index")
        for i, path in enumerate(paths):
            if path.name != f"{i:08d}.jpg":
                raise ValueError("Missing or unordered FreiHAND frame")
            yield {"id": path.stem, "rgb": _entry(root, path)}
    else:
        raise ValueError("Unknown image source")


def dex_index(root, split):
    """Reproduce S1 camera-major numbering before removing all-minus-one labels."""
    import yaml

    subjects = {"val": [7], "test": [8, 9], "train": [1, 2, 3, 4, 5, 6, 10]}[split]
    index = 0
    for person in subjects:
        matches = list(root.glob(f"*-subject-{person:02d}"))
        if len(matches) != 1:
            raise ValueError(f"Expected one folder for subject {person}")
        sequences = sorted(p for p in matches[0].iterdir() if p.is_dir())
        if len(sequences) != 100:
            raise ValueError(f"Incomplete sequence list for subject {person}")
        for seq in sequences:
            meta = yaml.safe_load((seq / "meta.yml").read_bytes())
            if set(meta["serials"]) != set(CAMERAS) or meta["num_frames"] < 1:
                raise ValueError(f"Incomplete camera or frame metadata: {seq}")
            (side,) = meta["mano_sides"]
            if side not in ("left", "right"):
                raise ValueError("Unknown hand side")
            for camera in CAMERAS:
                for frame in range(meta["num_frames"]):
                    base = seq / camera
                    label = base / f"labels_{frame:06d}.npz"
                    with np.load(label, allow_pickle=False) as a:
                        xyz = a["joint_3d"].reshape(21, 3)
                    if not np.isfinite(xyz).all():
                        raise ValueError(f"Invalid joint reference: {label}")
                    yield {
                        "id": index,
                        "side": side,
                        "valid": not bool(np.all(xyz == -1)),
                        "rgb": _entry(root, base / f"color_{frame:06d}.jpg"),
                        "label": _entry(root, label),
                    }
                    index += 1


def inventory(root, dataset, split):
    root = Path(root)
    allowed = {
        "freihand-v2": ("training", "evaluation"),
        "ho3d-v3": ("train", "evaluation"),
        "dexycb-s1": ("train", "val", "test"),
    }
    if split not in allowed.get(dataset, ()):
        raise ValueError("Invalid dataset/split combination")
    rows = list(
        dex_index(root, split)
        if dataset == "dexycb-s1"
        else image_index(root, dataset, split)
    )
    ids = [r["id"] for r in rows if r.get("valid", True)]
    if not ids:
        raise ValueError("No valid samples")
    return {
        "dataset": dataset,
        "split": split,
        "total": len(rows),
        "expected": len(ids),
        "ids": ids,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["freihand-v2", "ho3d-v3", "dexycb-s1"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write(args.out, inventory(args.root, args.dataset, args.split))
