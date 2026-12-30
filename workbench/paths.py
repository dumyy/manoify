"""Local model and optional example paths resolved at workbench startup."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = Path(os.getenv("MANOIFY_LOCAL", ROOT / "local"))

MODELS = Path(os.environ.get("MANO_DIR", ROOT / "models"))
RTM = Path(os.environ.get("RTM_HAND", LOCAL / "bench/rtm.zip"))
TRAIN = Path(os.environ.get("MANO_PRIOR", LOCAL / "metric/surface/modes/training.npy"))
SAMPLES = [14, 6, 10, 22]
CLIP = LOCAL / "metric/scale41/s07_01"
MP = Path(os.getenv("MEDIAPIPE_HAND", LOCAL / "bench/hand.task"))
YOLO = Path(os.getenv("WILOR_HAND", LOCAL / "workbench/wilor.torchscript"))
