"""Explicit model locations shared by the CLI, library and workbench."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

ENV = {
    "mano": "MANO_DIR",
    "rtmpose": "RTM_HAND",
    "mediapipe": "MEDIAPIPE_HAND",
    "wilor_detector": "WILOR_HAND",
    "freihand": "MANOIFY_FREIHAND",
    **{k: "MANOIFY_" + k.upper() for k in (
        "hamer", "wilor", "mobrecon", "graphormer", "a2j",
        "anyhand_hamer", "anyhand_wilor",
    )},
}
# IDs of the four original photo examples, in gallery order.
PHOTOS = (1792, 768, 1280, 2816)


def home():
    return Path(os.environ.get("MANOIFY_HOME") or Path.home() / ".manoify").expanduser()


def settings():
    file = home() / "paths.json"
    if not file.exists():
        return {}
    try:
        paths = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(paths, dict) or not all(
            isinstance(v, str) and Path(v).is_absolute() for v in paths.values()
        ):
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"Invalid paths in {file}. Expected absolute filenames.") from exc
    return paths


def locate(key, fallback=None):
    value = os.getenv(ENV[key]) or settings().get(key)
    return Path(value).expanduser().resolve() if value else fallback


def register(key, path):
    paths = settings()
    if path is None:
        paths.pop(key, None)
    else:
        paths[key] = str(path.resolve())
    folder = home()
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False, mode="w", encoding="utf-8") as f:
        json.dump(paths, f, indent=2, sort_keys=True)
    Path(f.name).replace(folder / "paths.json")


def photo_record(archive, number):
    """Read one official 224px JPEG and its matching camera, without extracting."""
    if number not in PHOTOS:
        raise ValueError("Unknown gallery sample")
    with ZipFile(archive) as z:
        def read(name, limit):
            if z.getinfo(name).file_size > limit:
                raise ValueError(f"Unexpected size for {name}")
            return z.read(name)

        camera = json.loads(read("evaluation_K.json", 8 << 20))[number]
        return read(f"evaluation/rgb/{number:08d}.jpg", 2 << 20), camera
