"""Manage trusted model paths. Only an explicit install makes a network request."""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
import zipfile

from .resources import ENV, PHOTOS, home, locate, photo_record, register

DOWNLOADS = {
    "rtmpose": (
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
        "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
        "45c9e1aa21b8fe33859973c49bce4647645d312e7a226e398a42f9137d44a56d",
        51270352,
    ),
    "mediapipe": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        7819105,
    ),
}


def install(key):
    url, digest, size = DOWNLOADS[key]
    target = home() / "downloads" / url.rsplit("/", 1)[1]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size == size and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            return target
        raise ValueError(f"Unexpected file at {target}. Move it aside before retrying.")
    print(f"Fetching {url}", flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / "download"
        h = hashlib.sha256()
        with urlopen(url, timeout=60) as response, part.open("wb") as f:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected an HTTPS download")
            while chunk := response.read(1 << 20):
                if f.tell() + len(chunk) > size:
                    raise ValueError("Download exceeds the pinned size")
                f.write(chunk)
                h.update(chunk)
        if part.stat().st_size != size or h.hexdigest() != digest:
            raise ValueError("Size or SHA-256 mismatch. Nothing was installed.")
        part.replace(target)
    return target


def validate(name, path, side=None, *, probe=False):
    if path is None:
        raise ValueError(f"Set {ENV[name]} or run manoify models use {name} PATH")
    if name == "mano":
        hands = [s for s in ("right", "left") if (path / f"MANO_{s.upper()}.pkl").is_file()]
        if not hands or (side and side not in hands):
            filename = f"MANO_{side.upper()}.pkl" if side else "MANO_RIGHT.pkl or MANO_LEFT.pkl"
            raise ValueError(f"Missing {filename} in {path}")
        if probe:
            from .models import Mano
            for s in [side] if side else hands:
                Mano(path / f"MANO_{s.upper()}.pkl", pose_dim=45)
        return ", ".join(hands)
    if not path.is_file():
        raise ValueError(f"Missing file {path}")
    if name == "freihand":
        for number in PHOTOS:
            photo_record(path, number)
        return "4 RGB samples and cameras"
    if name == "rtmpose":
        if path.suffix.lower() not in (".onnx", ".zip"):
            raise ValueError("Use a Hand5 ONNX model or the official ZIP")
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                if sum(Path(n).name == "end2end.onnx" for n in z.namelist()) != 1:
                    raise ValueError("Expected one end2end.onnx in ZIP")
        if probe:
            import numpy as np
            from .predictors import _rtm_session, simcc
            simcc(_rtm_session(path), np.zeros((1, 3, 256, 256), dtype=np.float32))
            return "ONNX CPU forward, 21 landmarks"
        return "Hand5"
    if name == "mediapipe":
        if path.suffix.lower() != ".task":
            raise ValueError("Expected a hand_landmarker.task file")
        if probe:
            import mediapipe as mp
            v = mp.tasks.vision
            with v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path))
            )):
                pass
        return "Hand Landmarker (requires mediapipe)"
    if path.suffix.lower() != ".torchscript":
        raise ValueError("Provide a .torchscript export. See docs/predictors.md")
    if probe:
        from .predictors import _load_inference_module
        _load_inference_module(name.removeprefix("anyhand_"), path, "cpu")
    return "TorchScript load only" if probe else "TorchScript"


def main(argv):
    p = argparse.ArgumentParser(prog="manoify models", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="Show configuration without loading files")
    use = sub.add_parser("use", help="Register a trusted local file or MANO directory")
    use.add_argument("name", choices=ENV)
    use.add_argument("path", type=Path)
    sub.add_parser("forget", help="Remove a saved path only").add_argument("name", choices=ENV)
    sub.add_parser("install", help="Download and verify an official artifact").add_argument(
        "name", choices=DOWNLOADS
    )
    check = sub.add_parser("check", help="Load trusted models (default: mano)")
    check.add_argument("names", nargs="*", metavar="NAME")
    check.add_argument("--side", choices=("right", "left"))
    a = p.parse_args(argv)
    try:
        if a.cmd == "list":
            print(f"Configuration: {home() / 'paths.json'}")
            for k, var in ENV.items():
                path = locate(k)
                action = "install" if k in DOWNLOADS else "use PATH"
                print(f"{k:16} {var:24} {path or '-'}" + ("" if path else f"  ({action})"))
            return
        if a.cmd == "check":
            failed = False
            for key in a.names or ["mano"]:
                if key not in ENV:
                    p.error(f"Unknown resource {key}. See manoify models list")
                try:
                    path = locate(key)
                    status = validate(key, path, a.side, probe=True)
                    print(f"OK {key}: {status} at {path}")
                except Exception as exc:
                    failed = True
                    print(f"ERROR {key}: {exc}")
            if failed:
                raise SystemExit(1)
            return
        if a.cmd == "forget":
            path = None
        else:
            path = install(a.name) if a.cmd == "install" else a.path.expanduser().resolve()
            validate(a.name, path)
        register(a.name, path)
        print(f"{a.name}: {path or 'registration removed'}")
        if os.getenv(ENV[a.name]):
            print(f"Override in effect: {ENV[a.name]}={os.getenv(ENV[a.name])}")
        print("Restart any running workbench to apply changes.")
    except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile) as exc:
        p.error(str(exc))
