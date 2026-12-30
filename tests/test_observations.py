import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from manoify import Mano, Skeleton, adapt_input, fit, fit_3d
from manoify.multiview import prepare_views

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_keypoints(self):
        for dim, key, source, filename in [
            (2, "points", "joints2d", "hand.json"),
            (3, "joints_3d", "joints3d", "hand3d.json"),
        ]:
            data = json.loads((EXAMPLES / filename).read_text())
            x = torch.tensor(data[key], dtype=torch.float32)[..., :dim]
            # The existing inline confidence and the new mask are independent.
            c = torch.ones_like(x[..., :1])
            c[:, 8] = 0.5
            mask = torch.ones_like(x[..., 0], dtype=torch.bool)
            mask[:, 3:5] = False
            data[key] = torch.cat([x, c], -1)
            data["weights"] = mask
            packed = adapt_input(data, source=source)[key]
            self.assertEqual(float(packed[0, 8, -1]), 0.5)
            self.assertEqual(float(packed[0, 4, -1]), 0)
            model = Skeleton(data["side"])

            def run(pts, dim=dim, data=data, model=model):
                if dim == 2:
                    return fit(model, pts, data["camera"], steps=3)
                return fit_3d(model, pts, unit=data["unit"], solver="lm", steps=3)

            baseline = run(packed)
            packed[:, 3:5, :dim] = float("nan")
            masked = run(packed)
            torch.testing.assert_close(masked, baseline)
            packed[:, 6, :dim] = float("nan")
            with self.assertRaises(ValueError):
                run(packed)
            for bad in [mask[:, :20], -mask.float(), mask * 2, mask * float("nan")]:
                with self.assertRaises(ValueError):
                    adapt_input(dict(data, weights=bad), source=source)

    def test_independent_guide(self):
        data = json.loads((EXAMPLES / "hand.json").read_text())
        model = Skeleton(data["side"])
        x = model(torch.zeros(1, model.pose_dim), torch.zeros(1, model.shape_dim))
        guide = torch.cat([x, torch.ones_like(x[..., :1])], -1)
        guide[:, 5, 3] = 0

        def run():
            return fit(model, data["points"], data["camera"], joints_3d=guide, steps=5)

        baseline = run()
        guide[:, 5, :3] = float("nan")
        torch.testing.assert_close(baseline, run())
        guide[:, 5, 3] = 1
        with self.assertRaises(ValueError):
            run()

    def test_views(self):
        reg = torch.zeros(1, 778)
        reg[:, 0] = 1
        model = SimpleNamespace(
            layer=SimpleNamespace(J_regressor=reg, v_template=reg), pose_dim=45
        )
        x = torch.zeros(7, 778, 3)
        x[2, 1:, 0] = 0.08
        data = {"mano_vertices": x, "unit": "m"}
        views = {
            "hand_id": [1] * 7,
            "sync_id": [0, 1, 0, 2, 2, 3, 3],
            "camera_id": [0, 0, 1, 0, 1, 0, 1],
            "camera_to_world": torch.eye(3).repeat(7, 1, 1),
        }

        def run(w=None):
            route = {"sequence": "smooth", "quality": "estimated_mpvpe_mm"}
            return prepare_views(model, data, dict(views, weights=w), route), route

        base, _ = run()
        ones, _ = run([1] * 7)
        torch.testing.assert_close(base["mano_vertices"], ones["mano_vertices"])
        self.assertAlmostEqual(float(base["mano_vertices"][0, 1, 0]), 0.04, places=5)
        soft, _ = run([1, 1, 0.25, 1, 1, 1, 1])
        self.assertLess(float(soft["mano_vertices"][0, 1, 0]), 0.001)
        torch.testing.assert_close(
            soft["view_weights"], torch.tensor([0.8, 0.2, 1, 0.5, 0.5, 0.5, 0.5])
        )
        for bad in [[0] * 7, [1] * 6, [2] * 7, [-1] * 7, [float("nan")] * 7]:
            with self.assertRaises(ValueError):
                run(bad)
        x[1:3] = float("nan")
        views["camera_to_world"][1] = float("nan")
        out, route = run([1, 0, 0, 1, 1, 1, 1])
        self.assertEqual(route["input_rows"], [[0], [3, 4], [5, 6]])
        self.assertEqual(route["skipped_rows"], [1, 2])
        self.assertEqual(out["camera_ids"], [0, 0, 1, 0, 1])
        torch.testing.assert_close(out["intervals"], torch.tensor([2.0, 1.0]))
        self.assertTrue(out["mano_vertices"].isfinite().all())
        with self.assertRaises(ValueError):
            run()

        single_route = {}
        single = prepare_views(
            model, data, dict(views, weights=[1, 0, 0, 1, 0, 0, 1]), single_route
        )
        self.assertEqual(single_route["input_rows"], [[0], [3], [6]])
        torch.testing.assert_close(single["mano_vertices"], x[[0, 3, 6]])

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_partial_mesh_and_sequence(self):
        m = Mano(os.environ["MANO_FILE"], pose_dim=45)
        q = torch.randn(2, 45, generator=torch.Generator().manual_seed(39)) * 0.2
        xyz, v = m.geometry(q, torch.zeros(2, 10))
        for key, x in [("mano_vertices", v), ("joints_3d", xyz)]:
            opts = {"sequence": "shape"} if key == "joints_3d" else {}

            def run(obs, key=key, opts=opts, **kw):
                return fit(
                    {key: obs, "unit": "m"}, model=m, mode="auto", steps=4, **opts, **kw
                )

            w = torch.ones_like(x[..., 0])
            a = run(x)
            b = run(x, weights=w)
            torch.testing.assert_close(a["vertices_m"], b["vertices_m"])
            w[:, 3:5] = 0
            w[:, 8] = 0.2
            if key == "mano_vertices":
                w[:, ::5] = 0
            z = run(x, weights=w)
            for placeholder in [float("nan"), 1e5]:
                y = x.clone()
                y[w == 0] = placeholder
                out = run(y, weights=w)
                for field in [
                    "pose",
                    "shape",
                    "vertices_m",
                    "mean_error_mm",
                    "objective",
                ]:
                    torch.testing.assert_close(z[field], out[field])
            if key == "mano_vertices":
                mixed = run(x, weights=torch.stack((w[0], torch.ones_like(w[1]))))
                torch.testing.assert_close(mixed["vertices_m"][1], a["vertices_m"][1])
                dist = (z["vertices_m"] - v).norm(dim=-1) * 1000
                torch.testing.assert_close(
                    z["mean_error_mm"],
                    (dist * w).sum(1) / w.sum(1),
                    atol=0.0001,
                    rtol=1e-5,
                )
            with self.assertRaises(ValueError):
                run(x, weights=w * 0)
