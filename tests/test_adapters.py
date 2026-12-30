import os
import unittest
from types import SimpleNamespace

import torch

from manoify import Mano, adapt_input, export_mano45, fit, replay_mano45


class AdapterTests(unittest.TestCase):
    def test_auto_source_rules(self):
        from manoify.adapters import _auto_input

        def method(d, source=None):
            return _auto_input(d, source, "right", None)[2]["method"]

        xyz = torch.zeros(3, 21, 3)
        data = {"joints_3d": xyz, "unit": "m"}
        self.assertEqual(method(data), "joints3d")
        self.assertEqual(method({**data, "track_id": 0}), "sequence")
        self.assertEqual(
            method({**data, "track_id": 0, "joints_3d": xyz[:1]}), "joints3d"
        )
        self.assertEqual(method({**data, "vertices": [], "faces": []}), "surface")
        self.assertEqual(
            method({"points": [], "camera": [], "joints_3d": xyz}), "joints2d"
        )
        self.assertEqual(method({"hand_world_landmarks": xyz}), "joints3d")
        self.assertEqual(
            method({"world_coord": torch.zeros(42, 3), "joint_valid": torch.ones(42)}),
            "joints3d",
        )
        self.assertEqual(
            method({"source": "umetrack", "unit": "mm", "joints_3d": xyz[:, :20]}),
            "joints3d",
        )
        for bad in (
            {"pred_vertices": xyz},
            {**data, "mano_vertices": []},
            {**data, "track_id": ["A", "B", "C"]},
        ):
            with self.assertRaises(ValueError):
                method(bad)

    def test_auto_mesh_grouping_and_units(self):
        from manoify.multiview import prepare_views

        reg = torch.zeros(1, 778)
        reg[:, 0] = 1
        model = SimpleNamespace(layer=SimpleNamespace(J_regressor=reg, v_template=reg))
        x = torch.randn(5, 778, 3, generator=torch.Generator().manual_seed(3))
        x[:, 0] = 0
        x[2] = x[0]
        x[4] = x[1]
        r = torch.eye(3).repeat(5, 1, 1)
        r[2] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        data = {"mano_vertices": (x @ r + 3) * 1000, "unit": "mm"}
        views = {
            "hand_id": ["A", "B", "A", "A", "B"],
            "sync_id": [7, 7, 7, 9, 7],
            "camera_id": [1, 1, 2, 1, 2],
            "camera_to_world": r,
        }
        route = {}
        out = prepare_views(model, data, views, route)
        self.assertEqual(route["input_rows"], [[0, 2], [1, 4], [3]])
        self.assertEqual(out["unit"], "m")
        torch.testing.assert_close(
            out["mano_vertices"], x[[0, 1, 3]], atol=1e-6, rtol=1e-5
        )
        for key in views:
            partial = views.copy()
            del partial[key]
            route = {}
            self.assertIs(prepare_views(model, data, partial, route), data)
            self.assertIn(key, route["reason"])
        self.assertIs(
            prepare_views(model, data, {**views, "sync_id": range(5)}, {}), data
        )
        for bad in (
            {"camera_id": [1] * 5},
            {"camera_to_world": -r},
            {"hand_id": ["A"]},
        ):
            with self.assertRaises(ValueError):
                prepare_views(model, data, {**views, **bad}, {})

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_auto_and_parameter_replay(self):
        model = Mano(os.environ["MANO_FILE"], pose_dim=45)
        _, v = model.geometry(torch.zeros(1, 45), torch.zeros(1, 10))
        v = v.repeat(2, 1, 1)
        raw = {"mano_vertices": v, "unit": "m"}
        out = fit(raw, mode="auto", model=model, steps=3)
        manual = fit(raw, source="mesh", model=model, steps=3)
        torch.testing.assert_close(out["vertices_m"], manual["vertices_m"])
        self.assertEqual(out["route"]["method"], "mesh")
        raw["views"] = {
            "hand_id": [1, 1],
            "sync_id": [0, 0],
            "camera_id": [1, 2],
            "camera_to_world": torch.eye(3).repeat(2, 1, 1),
        }
        fused = fit(raw, mode="auto", model=model, steps=3)
        self.assertEqual(fused["route"]["input_rows"], [[0, 1]])
        payload = export_mano45(model, fused)
        replay = fit(payload, mode="auto", model=model)
        torch.testing.assert_close(replay["vertices_m"], fused["vertices_m"])
        self.assertEqual(replay["route"]["method"], "replay")
        self.assertEqual(export_mano45(model, replay), payload)
        with self.assertRaises(ValueError):
            fit(payload, mode="auto", model=model, steps=1)

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_shared_shape_multiview(self):
        model = Mano(os.environ["MANO_FILE"], pose_dim=45)
        generator = torch.Generator().manual_seed(1281)
        q = torch.randn(3, 45, generator=generator) * 0.09
        beta = torch.randn(1, 10, generator=generator).expand(3, -1) * 0.25
        v = model.geometry(q, beta)[1]
        index = [2, 1, 2, 0, 0]
        x = v[index] + torch.randn(5, 778, 3, generator=generator) * 0.0002
        views = {
            "hand_id": [1] * 5,
            "sync_id": index,
            "camera_id": [0, 0, 1, 1, 0],
            "camera_to_world": torch.eye(3).repeat(5, 1, 1),
        }
        data = {"mano_vertices": x * 1000, "unit": "mm", "views": views}
        with torch.inference_mode():
            out = fit(data, model=model, mode="auto", sequence="shape", steps=5)
        self.assertEqual(out["route"]["input_rows"], [[0, 2], [1], [3, 4]])
        self.assertEqual(out["route"]["sequence"], "shape")
        self.assertTrue(
            torch.equal(out["shape"], out["shape"][:1].expand_as(out["shape"]))
        )
        self.assertLess(out["mean_error_mm"].max().item(), 1.0)
        decoded = replay_mano45(model, export_mano45(model, out))
        torch.testing.assert_close(decoded["vertices_m"], out["vertices_m"])
        for patch in [
            {"hand_id": [1, 1, 1, 2, 2]},
            {"sync_id": list(range(5))},
            {"camera_id": None},
        ]:
            with self.assertRaises(ValueError):
                fit(
                    {**data, "views": {**views, **patch}},
                    model=model,
                    mode="auto",
                    sequence="shape",
                )
        with self.assertRaises(ValueError):
            fit(data, model=model, mode="auto", sequence="offsets")

    def test_rgb_frames_and_mirroring(self):
        x = torch.ones(2, 778, 3)
        t = torch.tensor([[1, 2, 3], [4, 5, 6]])
        data = {"pred_vertices": x, "pred_cam_t": t}
        for name in ["hamer", "wilor"]:

            def convert(side, name=name, **opts):
                return adapt_input({**data, **opts}, source=name, side=side)[
                    "mano_vertices"
                ]

            torch.testing.assert_close(convert("right"), x)
            torch.testing.assert_close(
                convert("left", mirror_x=True, frame="crop_camera"),
                (x + t[:, None]) * torch.tensor([-1, 1, 1]),
            )
            with self.assertRaises(ValueError):
                convert("left")
            with self.assertRaises(ValueError):
                convert("right", frame="image")
            with self.assertRaises(ValueError):
                convert("right", frame="crop_camera", pred_cam_t=t[:1])
        self.assertTrue((x == 1).all())

    def test_raw_interhand_both_sides(self):
        raw = torch.arange(42.0)[:, None].repeat(1, 3)
        w = torch.ones(42, 1)
        w[24] = 0
        data = {"world_coord": raw, "joint_valid": w}
        for side, idx in [("right", [20, 3, 2, 1, 0]), ("left", [41, 24, 23, 22, 21])]:
            out = adapt_input(data, source="interhand", side=side)
            self.assertEqual(out["unit"], "mm")
            self.assertEqual(out["joints_3d"][0, :5, 0].tolist(), idx)
            self.assertEqual(out["joints_3d"][0, 1, 3].item(), int(side == "right"))

    def test_umetrack_drops_extra_palm(self):
        for n in (20, 21):
            x = torch.arange(n)[None, :, None].expand(2, -1, 3)
            y = adapt_input(
                {"joints_3d": x, "unit": "m", "side": "right"}, source="umetrack"
            )["joints_3d"]
            self.assertEqual(
                y[0, :, 0].tolist(),
                [
                    5,
                    0,
                    6,
                    7,
                    0,
                    8,
                    9,
                    10,
                    1,
                    11,
                    12,
                    13,
                    2,
                    14,
                    15,
                    16,
                    3,
                    17,
                    18,
                    19,
                    4,
                ],
            )
            self.assertEqual(y[0, :, 3].sum().item(), 20)
            self.assertEqual(y[0, 1, 3].item(), 0)

    def test_mediapipe_separates_image_and_world(self):
        hand = [SimpleNamespace(x=0.5, y=0.25, z=-0.5)] * 21
        raw = SimpleNamespace(hand_world_landmarks=[hand])
        d = adapt_input(raw, source="mediapipe", side="right")
        self.assertEqual(d["joints_3d"][0, 0].tolist(), [0.5, 0.25, -0.5])
        im = {
            "hand_landmarks": [hand],
            "image_size": [640, 480],
            "camera": [[610, 610, 320, 240]],
        }
        p = adapt_input(im, source="mediapipe2d", side="right")
        self.assertEqual(p["points"][0, 0].tolist(), [320, 120])
        with self.assertRaises(ValueError):
            adapt_input(im, source="mediapipe", side="right")
        with self.assertRaises(ValueError):
            adapt_input({"hand_world_landmarks": []}, source="mediapipe", side="right")

    def test_invalid_source_or_side(self):
        with self.assertRaises(ValueError):
            adapt_input({}, source="guess")
        with self.assertRaises(ValueError):
            adapt_input({"side": "left"}, source="mesh", side="right")
        with self.assertRaises(ValueError):
            adapt_input(
                {
                    "side": "right",
                    "pred_vertices": torch.zeros(1, 778, 3),
                    "unit": "mm",
                },
                source="hamer",
            )
        with self.assertRaises(ValueError):
            adapt_input({"side": "right", "joints_3d": []}, source="joints3d")

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_common_fit_and_replay(self):
        m = Mano(os.environ["MANO_FILE"], pose_dim=45)
        joints, v = m.geometry(torch.zeros(1, 45), torch.zeros(1, 10))
        for src, data in [
            ("mesh", {"mano_vertices": v, "unit": "m"}),
            ("hamer", {"pred_vertices": v, "mirror_x": False}),
            ("wilor", {"pred_vertices": v, "mirror_x": False}),
            ("mediapipe", {"hand_world_landmarks": joints}),
            ("joints3d", {"joints_3d": joints, "unit": "m"}),
        ]:
            out = fit(data, source=src, model=m, steps=3)
            rep = replay_mano45(m, export_mano45(m, out))
            torch.testing.assert_close(out["vertices_m"], rep["vertices_m"])
