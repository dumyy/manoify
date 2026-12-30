import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import manoify
from manoify.benchmark import stages
from manoify.export_predictor import export_predictor
from manoify.predictors import Predictor, prepare_rgb

CV = importlib.util.find_spec("cv2") is not None


class Predictors(unittest.TestCase):
    def test_native_trace_device_literals(self):
        from manoify.predictors import _move_device_literals

        class Bias(torch.nn.Module):
            def forward(self, x):
                return x + torch.ones(x.shape, device=x.device)

        x = torch.zeros(1, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "bias.torchscript")
            shared = Bias()
            torch.jit.trace(torch.nn.Sequential(shared, shared), x).save(path)
            net = torch.jit.load(path)
            _move_device_literals(net, "cpu", "cuda:0")
            self.assertIn("cuda:0", str(net.inlined_graph))
            self.assertNotIn('value="cpu"', str(net.inlined_graph))
            if torch.cuda.is_available():
                torch.testing.assert_close(net(x.cuda(0)).cpu(), x + 2)
            # A fresh load has no cached CUDA plan.
            net = torch.jit.load(path)
            _move_device_literals(net, "cpu", "cuda:0")
            _move_device_literals(net, "cuda", "cpu")
            torch.testing.assert_close(net(x), x + 2)

    def test_model_selection(self):
        with self.assertRaises(ValueError):
            manoify.load_predictor("unknown")
        with self.assertRaises(FileNotFoundError):
            manoify.load_predictor("hamer", weights="absent.torchscript")

    @unittest.skipUnless(CV, "requires OpenCV")
    def test_preprocessing(self):
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.arange(224)
        for name, size in [
            ("graphormer", (224, 224)),
            ("hamer", (256, 192)),
            ("wilor", (256, 192)),
            ("mobrecon", (128, 128)),
            ("rtmpose", (256, 256)),
        ]:
            a = prepare_rgb(name, rgb)
            self.assertEqual(a.shape, (3, *size))
            self.assertEqual(a.dtype, np.float32)
            self.assertTrue(a.flags.c_contiguous)
            np.testing.assert_array_equal(
                a[:, :, ::-1], prepare_rgb(name, rgb, side="left")
            )
            # ViT inputs include vertical padding above and below a square ROI.
            self.assertGreater(a[0, size[0] // 2, -1], a[0, size[0] // 2, 0])
        with self.assertRaises(ValueError):
            prepare_rgb("hamer", rgb, box=[0, 1, 0, 2])

    @unittest.skipUnless(CV, "requires OpenCV")
    def test_a2j_placement_and_depth(self):
        from manoify.predictors import _a2j_points, _a2j_transform

        im = np.full((300, 400, 3), 255, np.uint8)
        box = np.array([120, 110, 280, 190])
        x = prepare_rgb("a2j", im, box=box)
        self.assertEqual(x.shape, (3, 256, 256))
        np.testing.assert_array_equal(x, 1)
        with self.assertRaises(ValueError):
            prepare_rgb("a2j", im, side="left")
        _, inv = _a2j_transform(box)
        np.testing.assert_allclose(
            inv, [[200 / 256, 0, 100], [0, 200 / 256, 50]], atol=1e-10
        )
        # Construct observations with an exactly recoverable 0.5 m wrist.
        raw = torch.full((1, 21, 3), 128.0)
        raw[0, :, 0] += torch.arange(21) - 20
        raw[0, 0, 2] += 16
        palm = np.zeros((21, 3))
        palm[[5, 9, 13, 17], 0] = np.array([-13, -9, -5, -1]) * (200 / 256) / 1000
        k = np.array([500, 500, 200, 150])
        pts = _a2j_points(raw, inv, k, palm)
        self.assertEqual(pts.shape, (1, 21, 3))
        np.testing.assert_allclose(pts[0, 0], [0, 0, 0.5], atol=1e-7)
        np.testing.assert_allclose(
            pts[0, 4], [-20 * 200 / 256 * 0.525 / 500, 0, 0.525], atol=1e-7
        )
        raw[0, 0, 2] = float("nan")
        with self.assertRaises(ValueError):
            _a2j_points(raw, inv, k, palm)

    @unittest.skipUnless(CV and os.environ.get("MANO_FILE"), "requires OpenCV and MANO")
    def test_a2j_export_and_joint_route(self):
        class JointNet(torch.nn.Module):
            def forward(self, inputs, targets, meta, mode):
                x = inputs["img"]
                return {"joint_coord": self.points + x.mean()}

        model = manoify.Mano(os.environ["MANO_FILE"], pose_dim=45)
        net = JointNet()
        rest = model(torch.zeros(1, 45), torch.zeros(1, 10)).detach()
        xyz = rest + torch.tensor([0.0, 0.0, 0.5])
        uv = 128 + 500 * xyz[..., :2] / xyz[..., 2:]
        coord = torch.cat((uv, 128 + rest[..., 2:] * 640), -1)
        order = [*np.arange(1, 21).reshape(5, 4)[:, ::-1].ravel(), 0]
        net.register_buffer(
            "points", torch.cat([coord[:, order], torch.zeros_like(coord)], 1)
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = export_predictor("a2j", net, Path(tmp) / "joint.torchscript")
            with self.assertRaises(ValueError):
                manoify.load_predictor("a2j", weights=p)
            pred = manoify.load_predictor("a2j", weights=p, model=model)
            im = np.zeros((256, 256, 3), dtype=np.uint8)
            with self.assertRaises(ValueError):
                pred(im)
            obs = pred(im, camera=[625, 625, 128, 128])
            self.assertEqual(set(obs), {"joints_3d", "side", "unit"})
            np.testing.assert_allclose(obs["joints_3d"], xyz.numpy(), atol=1e-6)
            result = manoify.fit(obs, model=model, mode="auto")
            self.assertEqual(result["route"]["method"], "joints3d")
            self.assertEqual(tuple(result["vertices_m"].shape), (1, 778, 3))

    @unittest.skipUnless(CV, "requires OpenCV")
    def test_simcc_returns_source_pixels(self):
        class Dummy:
            name = "in"

            def get_inputs(self):
                return [self]

            def run(self, _, inputs):
                u = np.zeros((1, 21, 512), dtype="f")
                u[:, :, 128] = 0.8
                return u, np.roll(u, 128, axis=-1)

        model = Predictor("rtmpose", Dummy(), "cpu", None)
        im = np.zeros((180, 300, 3), np.uint8)
        out = model(im, box=(100, 40, 200, 140), camera=[250, 250, 150, 90])
        np.testing.assert_allclose(out["points"][0, 0], [125, 90, 0.8])
        with self.assertRaises(ValueError):
            model(im)

    @unittest.skipUnless(CV and hasattr(torch.jit, "load"), "needs inference extra")
    def test_export_and_load(self):
        class Tiny(torch.nn.Module):
            def forward(self, x):
                v = x.mean((2, 3))[:, None].expand(-1, 778, -1)
                return {"mesh_pred": v}

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.torchscript"
            export_predictor("mobrecon", Tiny(), p)
            im = np.full((224, 224, 3), 255, np.uint8)
            net = manoify.load_predictor("mobrecon", weights=p)
            out = net(im)
            self.assertEqual(out["mano_vertices"].shape, (1, 778, 3))
            self.assertAlmostEqual(float(out["mano_vertices"].mean()), 0.2, places=6)
            self.assertAlmostEqual(
                float(net(im, side="left")["mano_vertices"][0, 0, 0]), -0.2, places=6
            )
            with self.assertRaises(ValueError):
                manoify.load_predictor("graphormer", weights=p)

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_native_bypasses_solver(self):
        model = manoify.Mano(os.environ["MANO_FILE"], pose_dim=45)
        x = {
            "hand_pose": torch.eye(3).repeat(2, 15, 1, 1),
            "global_orient": torch.eye(3).repeat(2, 1, 1, 1),
            "betas": torch.zeros(2, 10),
        }
        wrist = torch.tensor([[1.0, 2.0, 3.0], [0.1, 0.2, 0.3]])
        d = manoify.native_mano45(x, model=model, wrist_m=wrist)
        with patch("manoify.adapters.fit_prepared_mesh", side_effect=AssertionError):
            out = manoify.fit(d, model=model, mode="auto")
        self.assertEqual(out["route"]["method"], "replay")
        restored = manoify.fit(
            {**d, "source": "hand.png", "mano_vertices": out["vertices_m"]},
            model=model,
            mode="auto",
        )
        self.assertEqual(restored["route"]["method"], "replay")
        torch.testing.assert_close(out["joints_m"][:, 0], wrist)
        torch.testing.assert_close(out["pose"], -model.layer.hand_mean.expand(2, -1))
        x["global_orient"][0, 0, 1, 1] = -1
        with self.assertRaises(ValueError):
            manoify.native_mano45(x, model=model)

    def test_separate_stage_denominators(self):
        rng = np.random.default_rng(3)
        xyz = rng.normal(size=(4, 21, 3)) * 0.03
        ref = {"ids": list("abcd"), "joints_m": xyz}
        noisy = xyz.copy()
        noisy[0] = 0
        noisy[1] = np.nan
        y = {"ids": list("cab"), "joints_m": noisy[[2, 0, 1]]}
        z = {"ids": ["d", "c"], "joints_m": xyz[[3, 2]]}
        r = stages(ref, original=ref, prediction=y, converted=z, refined=ref)
        t = r["transitions"]
        self.assertEqual(t["original_to_prediction"]["mpjpe"]["n"], 2)
        self.assertEqual(t["original_to_prediction"]["mpjpe"]["pa"]["n"], 1)
        self.assertEqual(t["prediction_to_converted"]["mpjpe"]["n"], 1)
        self.assertEqual(t["converted_to_refined"]["mpjpe"]["n"], 2)
        self.assertEqual(r["stages"]["prediction"]["mpjpe"]["pa_excluded_ids"], ["a"])
        self.assertEqual(r["stages"]["prediction"]["missing_ids"], ["d"])
        with self.assertRaises(ValueError):
            stages(ref, prediction=y, refined=ref)
