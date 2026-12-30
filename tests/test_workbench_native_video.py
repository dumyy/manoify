"""Native tracking, fitting and contact contracts, without model assets."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

if find_spec("manoify.workbench"):
    from manoify.workbench import interaction
    from manoify.workbench import native_video as nv
else:
    from workbench import interaction
    from workbench import native_video as nv


def progress(*args):
    pass


class NativeVideoTest(unittest.TestCase):
    def setUp(self):
        self.seed = (
            torch.zeros(3, 45),
            torch.arange(3.0)[:, None].expand(-1, 10),
            torch.eye(3).repeat(3, 1, 1),
        )

    def test_native_direct_does_not_optimize(self):
        args = (None, None, self.seed)
        self.assertIs(nv.solve(*args, "direct", [0, 1, 2], 1, progress)[0], self.seed)
        with self.assertRaises(ValueError):
            nv.solve(*args, "independent", [0, 1, 2], 1, progress)

    def test_gaps_break_both_neighboring_accelerations(self):
        j = torch.tensor([0.0, 1.0, 4.0, 100.0, 101.0, 102.0])[:, None, None]
        links = torch.tensor([True, True, False, True, True])
        self.assertEqual(nv.acceleration(j, links).flatten().tolist(), [2.0, 0.0])
        self.assertEqual(nv.acceleration(j, ~links).numel(), 0)

    def test_shape_and_unsupported_grasp(self):
        def geometry(q, b):
            joints = q.view(3, 15, 3) * 0.001
            return joints, joints

        model = SimpleNamespace(geometry=geometry)
        args = (model, None, self.seed)
        options = ([1, 3, 5], 2, progress)
        smooth, _ = nv.solve(*args, "smooth", *options)
        shared, _ = nv.solve(*args, "temporal", *options)
        torch.testing.assert_close(smooth[1], self.seed[1])
        torch.testing.assert_close(shared[1], torch.ones_like(shared[1]))
        pins = np.full((3, 5), -1)
        with patch.object(nv, "anchors", return_value=(pins, [])):
            unchanged, _ = nv.solve(*args, "physical", *options, contact=())
        self.assertIs(unchanged, self.seed)

    def test_left_mirror_and_cache_scope(self):
        runner = nv.VideoPredictor()
        model = SimpleNamespace(
            side="left", layer=SimpleNamespace(hand_mean=torch.zeros(45))
        )
        crops = np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2)
        seen = []

        def run(x):
            seen.append(x.numpy().copy())
            rot = torch.tensor([[[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]])
            return rot[:, None].expand(-1, 15, -1, -1), rot, torch.zeros(1, 10)

        outputs = dict(zip(("pose", "shape", "rotation"), self.seed, strict=True))
        names = ["hamer", "anyhand_hamer"]
        with (
            patch.object(
                nv, "configured", return_value=dict.fromkeys(names, Path(__file__))
            ),
            patch.dict(nv.os.environ, MANOIFY_VIDEO_DEVICE="cpu"),
            patch.object(nv, "_load_inference_module", return_value=run),
            patch.object(nv, "native_mano45", return_value=outputs) as decode,
        ):
            for name in ["hamer", "hamer", "anyhand_hamer"]:
                runner.predict(name, crops, model, progress)
            self.assertEqual(len(seen), 2)
            np.testing.assert_array_equal(seen[0], crops[:, :, :, ::-1])
            result = decode.call_args.args[0]
            self.assertEqual(result["global_orient"][0, 0, 1], 1.0)
            self.assertEqual(result["hand_pose"][0, 0, 0, 1], 1.0)
            model.side = "right"
            runner.predict(name, crops, model, progress)
            np.testing.assert_array_equal(seen[2], crops)
            self.assertEqual(decode.call_args.args[0]["global_orient"][0, 0, 1], -1.0)
            runner.predict(name, crops + 1, model, progress)
            self.assertEqual(len(seen), 4)

    def test_absolute_contact_requires_camera(self):
        base = {
            "kind": "3d",
            "timeline": {"states": ["fit"]},
            "sequence": {"mode": "direct"},
        }
        for mode in ("object", "stable"):
            with self.assertRaises(ValueError):
                interaction.analyze(None, {"data": base}, None, mode, progress)
