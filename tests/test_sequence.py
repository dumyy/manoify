import os
import unittest

import torch

from manoify import Mano, export_mano45, fit, fit_sequence, replay_mano45
from manoify.sequence import _schur


class SequenceTests(unittest.TestCase):
    def test_schur_matches_dense(self):
        gen = torch.Generator().manual_seed(453)
        x = torch.randn(3, 10, 6, generator=gen, dtype=torch.float64)
        h = x.mT @ x + torch.eye(6)
        g = torch.randn(3, 6, 1, generator=gen, dtype=torch.float64)
        frame, shared, ok = _schur(h, g, 4)
        self.assertTrue(ok)
        blocks = torch.cat((torch.eye(12).reshape(3, 4, 12), torch.zeros(3, 4, 2)), 2)
        mask = torch.cat((blocks, torch.eye(14)[-2:].expand(3, -1, -1)), 1).double()
        dense = torch.linalg.solve((mask.mT @ h @ mask).sum(0), (mask.mT @ g).sum(0))
        torch.testing.assert_close(torch.cat((frame.flatten(), shared)), dense[:, 0])


@unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
class SequenceModelTests(unittest.TestCase):
    def setUp(self):
        self.model = Mano(os.environ["MANO_FILE"], pose_dim=30)
        self.q = torch.randn(6, 30, generator=torch.Generator().manual_seed(981)) * 0.15
        self.xyz = self.model(self.q, torch.zeros(6, 10))
        self.xyz[:, :, 2] += 0.6

    def test_shared_parameters_and_export(self):
        x = torch.cat((self.xyz, torch.ones(6, 21, 1)), 2)
        x[:, 1] = 0
        x[:, 0, 0] += 0.012
        x[0, 8] = 0
        data = {"joints_3d": x, "unit": "m"}
        out = fit(
            data, model=self.model, source="joints3d", sequence="offsets", steps=12
        )
        self.assertEqual(tuple(out["offsets_m"].shape), (21, 3))
        torch.testing.assert_close(out["offsets_m"][1], torch.zeros(3))
        torch.testing.assert_close(
            out["shape"], out["shape"][:1].expand_as(out["shape"])
        )
        prediction = out["observation_joints_m"]
        w = x[..., 3]
        mean = ((prediction - x[..., :3]).norm(dim=2) * w).sum(1) / w.sum(1) * 1000
        torch.testing.assert_close(mean, out["mean_error_mm"], atol=0.0001, rtol=0.0001)
        self.assertGreater(out["offsets_m"][0].norm().item(), 0.001)
        replay = replay_mano45(
            Mano(os.environ["MANO_FILE"], pose_dim=45), export_mano45(self.model, out)
        )
        for k in ["vertices_m", "joints_m"]:
            torch.testing.assert_close(out[k], replay[k])

    def test_local_offsets_follow_parent(self):
        pts, frames = self.model._joint_evaluator(with_frames=True)(
            self.q, torch.zeros(6, 10)
        )
        torch.testing.assert_close(
            pts, self.xyz - self.xyz[:, :1], atol=1e-6, rtol=1e-5
        )
        for j in [0, 1, 5, 9, 13, 17]:
            torch.testing.assert_close(frames[:, j], torch.eye(3).expand(6, -1, -1))
        self.assertGreater((frames[:, 8] - frames[:, 5]).abs().max().item(), 0.01)
        torch.testing.assert_close(frames @ frames.mT, torch.eye(3).expand_as(frames))

    def test_shape_only_mm_and_rotation(self):
        r = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        a = fit_sequence(self.model, self.xyz, mode="shape", steps=12)
        b = fit_sequence(
            self.model, (self.xyz @ r) * 1000, mode="shape", unit="mm", steps=12
        )
        self.assertNotIn("offsets_m", a)
        self.assertLess(
            (a["joints_m"] @ r - b["joints_m"]).norm(dim=-1).mean().item(), 0.0005
        )

    def test_shape_with_calibrated_landmarks(self):
        reg = torch.cat(
            (self.model.layer.J_regressor, torch.eye(778)[[744, 320, 443, 554, 671]])
        )[self.model.order]
        reg[0] = 0.9 * reg[0] + 0.1 * reg[9]
        model = Mano(os.environ["MANO_FILE"], pose_dim=30, joint_regressor=reg)
        xyz = model(self.q, torch.zeros(6, 10)) + 0.2
        out = fit(
            {"joints_3d": xyz, "unit": "m"},
            model=model,
            mode="auto",
            sequence="shape",
            steps=8,
        )
        torch.testing.assert_close(out["shape"], out["shape"][:1].expand(6, 10))
        torch.testing.assert_close(reg @ out["vertices_m"], out["joints_m"])
        self.assertLess(out["mean_error_mm"].mean().item(), 3.0)
        replay = replay_mano45(
            Mano(os.environ["MANO_FILE"], pose_dim=45), export_mano45(model, out)
        )
        torch.testing.assert_close(replay["vertices_m"], out["vertices_m"])
        with self.assertRaisesRegex(ValueError, "native MANO"):
            fit_sequence(model, xyz, mode="offsets")
        with self.assertRaisesRegex(ValueError, "native MANO"):
            fit_sequence(model, xyz, mode="shape", contact_mode="standard")

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            fit_sequence(self.model, self.xyz[:1])
        with self.assertRaises(ValueError):
            fit_sequence(self.model, self.xyz, offset_weight=0)
        with self.assertRaises(ValueError):
            fit_sequence(self.model, self.xyz, mode="frames")
        with self.assertRaises(ValueError):
            fit_sequence(self.model, self.xyz, contact_mode="standard")
        with self.assertRaises(ValueError):
            fit(
                {"points": [], "camera": []},
                source="joints2d",
                model=self.model,
                sequence="offsets",
            )
