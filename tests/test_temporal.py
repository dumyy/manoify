import os
import unittest

import torch

from manoify import Mano, export_mano45, fit, replay_mano45
from manoify.adapters import _auto_input
from manoify.temporal import QUALITY_FIELDS, _coefficients, intervals


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "fields": list(QUALITY_FIELDS),
            "mean": [0] * 5,
            "sd": [1] * 5,
            "coef": [0, 0, 1, 0, 0],
            "offset": 0,
        }

    def test_time(self):
        groups = [[0, 2], [1], [3]]

        def f(times):
            return intervals(
                {"sync_id": ["a", "b", "a", "c"], "time": times}, groups, "cpu"
            )

        torch.testing.assert_close(f([1, 4, 1, 5]), torch.tensor([3.0, 1.0]))
        torch.testing.assert_close(
            f([10**18, 10**18 + 3, 10**18, 10**18 + 4]), torch.tensor([3.0, 1.0])
        )
        for times in (
            [0, 1, 2, 3],
            [1, 0, 1, 2],
            [1, 1, 1, 2],
            [0, 1, 0, float("nan")],
            ["a", "b", "a", "c"],
            [0, 1],
        ):
            with self.assertRaises(ValueError):
                f(times)

    def test_profile(self):
        _coefficients(self.profile, "cpu")
        for bad in [
            None,
            {},
            dict(self.profile, fields=list(reversed(QUALITY_FIELDS))),
            dict(self.profile, sd=[1, 1, 0, 1, 1]),
            dict(self.profile, coef=[0]),
            dict(self.profile, offset=float("inf")),
        ]:
            with self.assertRaises(ValueError):
                _coefficients(bad, "cpu")

    def test_unsupported(self):
        for src, seq, profile in [
            ("mesh", "smooth", None),
            ("mano45", None, self.profile),
            ("joints3d", "smooth", None),
            ("mesh", None, self.profile),
        ]:
            with self.assertRaises(ValueError):
                _auto_input({}, src, "right", seq, profile)

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_mesh_sequence(self):
        model = Mano(os.environ["MANO_FILE"], pose_dim=45)
        q = torch.randn(3, 45, generator=torch.Generator().manual_seed(12)) * 0.12
        vertices = model.geometry(q, torch.zeros(3, 10))[1]
        ids = [0, 1, 0, 2, 2]
        views = {
            "sync_id": ["abc"[i] for i in ids],
            "camera_id": [0, 0, 1, 0, 1],
            "hand_id": ["H"] * 5,
            "time": [2, 5, 2, 6, 6],
            "camera_to_world": torch.eye(3).repeat(5, 1, 1),
        }
        payload = {"mano_vertices": vertices[ids], "unit": "m", "views": views}

        def run(x, **kw):
            return fit(x, mode="auto", sequence="smooth", model=model, steps=3, **kw)

        with torch.inference_mode():
            r = run(payload, quality_profile=self.profile)
        self.assertEqual(r["route"]["sequence"], "smooth")
        torch.testing.assert_close(
            r["estimated_mpvpe_mm"], torch.tensor([3.0, 2.0, 3.0], dtype=torch.float64)
        )
        torch.testing.assert_close(r["shape"], r["shape"][:1].expand(3, -1))
        baseline = run(payload)
        self.assertNotIn("estimated_mpvpe_mm", baseline)
        torch.testing.assert_close(baseline["vertices_m"], r["vertices_m"])
        torch.testing.assert_close(
            replay_mano45(model, export_mano45(model, r))["vertices_m"], r["vertices_m"]
        )
        for patch in [
            {"time": [0, 0, 0, 2, 2]},
            {"time": None},
            {"sync_id": [0, 1, 0, 1, 1], "camera_id": [0, 0, 1, 1, 2]},
        ]:
            with self.assertRaises(ValueError):
                run(dict(payload, views=dict(views, **patch)))
