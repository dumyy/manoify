"""Exercise the actual WiLoR loader without third-party model assets."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(find_spec("cv2"), "requires the workbench")
class DetectorTests(unittest.TestCase):
    def test_torchscript_box(self):
        if find_spec("manoify.workbench"):
            from manoify.workbench import detection
        else:
            from workbench import detection

        class OneHand(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "box", torch.tensor([320, 320, 128, 128, 0.04, 0.9]).view(1, 6, 1)
                )

            def forward(self, image):
                return self.box + image[0, 0, 0, 0] * 0

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "detector.torchscript"
            model = torch.jit.trace(OneHand(), torch.zeros(1, 3, 640, 640))
            model.save(str(path))
            with patch.object(detection, "YOLO", path):
                boxes = detection.HandDetector().detect(
                    np.zeros((320, 320, 3), dtype=np.uint8), "wilor"
                )
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0]["side"], "right")
            np.testing.assert_allclose(boxes[0]["roi"], [0.375, 0.375, 0.25, 0.25])
