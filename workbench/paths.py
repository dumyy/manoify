"""Local model and optional example paths resolved at workbench startup."""

import os
from pathlib import Path

from manoify.resources import PHOTOS, locate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = Path(os.getenv("MANOIFY_LOCAL", ROOT / "local"))

MODELS = locate("mano", ROOT / "models")
RTM = locate("rtmpose", LOCAL / "bench/rtm.zip")
TRAIN = Path(os.environ.get("MANO_PRIOR", LOCAL / "metric/surface/modes/training.npy"))
SAMPLES = PHOTOS
FREIHAND = locate("freihand")
CLIP = LOCAL / "metric/scale41/s07_01"
MP = locate("mediapipe", LOCAL / "bench/hand.task")
YOLO = locate("wilor_detector", LOCAL / "workbench/wilor.torchscript")
