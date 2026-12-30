"""Video association and sequence fitting without licensed model assets."""

import unittest
from importlib.util import find_spec

import numpy as np
import torch

from manoify.solver import project

if find_spec("manoify.workbench"):
    from manoify.workbench.video import (
        HandTrack,
        continuous_seed,
        refine_sequence,
        usable,
    )
else:
    from workbench.video import HandTrack, continuous_seed, refine_sequence, usable


def box(x, side="left"):
    return {"roi": [x, 0.3, 0.18, 0.2], "score": 0.9, "side": side}


class TrackingTests(unittest.TestCase):
    def test_seed_reordering_outage_and_reacquisition(self):
        t = HandTrack(roi=box(0.1)["roi"])
        wh = (640, 480)
        for x in (0.1, 0.14, 0.18):
            self.assertEqual(t.match([box(0.72), box(x)], wh), box(x)["roi"])
        self.assertIsNone(t.match([], wh))
        self.assertIsNone(t.match([box(0.78, "right")], wh))
        self.assertEqual(t.match([box(0.28)], wh), box(0.28)["roi"])
        self.assertEqual(t.inferred, "left")

    def test_requested_side_and_missing_wrist(self):
        t = HandTrack("right")
        self.assertIsNone(t.match([box(0.3)], (640, 480)))
        self.assertEqual(t.match([box(0.3, "right")], (640, 480)), box(0.3)["roi"])
        points = np.ones((21, 3))
        self.assertFalse(usable(points))
        points[5, 0] = 10
        self.assertTrue(usable(points))
        points[0, -1] = 0
        self.assertFalse(usable(points))

    def test_seed_path_and_shared_parameters(self):
        n = 4

        def model(q, b):
            x = torch.linspace(0, 0.1, 21)[None, :] * (1 + 0.1 * b)
            return torch.stack([x, x * 0.4, x * q], dim=-1)

        q = torch.tensor([[0.1]] * n + [[1.0]] * n)
        b = torch.linspace(0.01, 0.04, n).repeat(2)[:, None]
        r = torch.eye(3).repeat(2 * n, 1, 1)
        t = torch.tensor([[0.0, 0.0, 0.8]]).repeat(2 * n, 1)
        cost = torch.tensor([0, 0.001, 0, 0.001, 0.001, 0, 0.001, 0])
        seed = continuous_seed(model, (cost, q, b, r, t), np.array([1, 5, 1]))
        self.assertTrue(torch.equal(seed[0][0], seed[0][1]))
        self.assertTrue(torch.equal(seed[0][2], seed[0][3]))
        camera = torch.tensor([[400.0, 400.0, 160.0, 160.0]]).repeat(n, 1)
        xy = project(model(q[:n], b[:n]) + t[:n, None], camera)
        p = torch.cat([xy, torch.ones(n, 21, 1)], 2)
        out = refine_sequence(
            model, p, camera, seed, [0, 1, 6, 7], 1, True, lambda *_: None, steps=4
        )
        self.assertTrue(torch.equal(out["shape"], out["shape"][:1].expand(n, -1)))
        self.assertTrue(all(torch.isfinite(x).all() for x in out.values()))
        torch.testing.assert_close(torch.det(out["rotation"]), torch.ones(n))
