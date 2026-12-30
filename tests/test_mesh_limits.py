import math
import os
import unittest

import torch

from manoify import Mano, export_mano45, fit, fit_mesh, replay_mano45
from manoify.mesh import _mesh_step


class MeshStepTests(unittest.TestCase):
    def test_full_and_pca_step(self):
        self.assertIsNone(_mesh_step(None, None))
        for basis in (None, torch.eye(45)[:30]):
            end = 6 + (45 if basis is None else 30)
            p = torch.zeros(2, end + 10)
            step = torch.full_like(p, 0.1)
            step[0, 6:9] = torch.tensor([3.0, -4.0, 0.0])
            step[0, end:] = -4.0
            trial = _mesh_step(0.5, basis, 2.0)(p, step)
            torch.testing.assert_close(trial[:, :6], -step[:, :6])
            torch.testing.assert_close(trial[1], -step[1])
            torch.testing.assert_close(trial[0, 6:9], torch.tensor([-0.3, 0.4, 0.0]))
            self.assertAlmostEqual(trial[0, 9].item(), -0.1 if basis is None else -0.01)
            self.assertEqual(trial[0, end:].max().item(), 2.0)


@unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
class MeshLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Mano(os.environ["MANO_FILE"], pose_dim=45)

    def test_export_wraps_actual_rotation_and_preserves_inputs(self):
        m = self.model
        rot = torch.zeros(2, 15, 3)
        rot[0, :3] = torch.tensor([[8.0, -2.0, 4.0], [0.0, 0.0, -20.0], [0, 3, 0]])
        pose = rot.flatten(1) - m.layer.hand_mean
        batch = {
            "pose": pose.clone(),
            "shape": torch.zeros(2, 10),
            "rotation": torch.eye(3).repeat(2, 1, 1),
            "translation_m": torch.zeros(2, 3),
        }
        raw = export_mano45(m, batch)
        wrapped = export_mano45(m, batch, principal=True)
        self.assertEqual(raw["pose"], pose.tolist())
        torch.testing.assert_close(batch["pose"], pose)
        q = torch.tensor(wrapped["pose"]) + m.layer.hand_mean
        self.assertLessEqual(q.reshape(-1, 3).norm(dim=1).max(), math.pi + 1e-6)
        self.assertEqual(raw["pose"][1], wrapped["pose"][1])
        torch.testing.assert_close(
            replay_mano45(m, raw)["vertices_m"],
            replay_mano45(m, wrapped)["vertices_m"],
            rtol=0,
            atol=1e-6,
        )

    def test_refit_only_out_of_bounds_rows(self):
        m = self.model
        shape = torch.zeros(2, 10)
        shape[1, 0] = 3
        _, vertices = m.geometry(torch.zeros(2, 45), shape)
        weights = torch.ones(2, 778)
        weights[:, -12:] = 0
        data = {"mano_vertices": vertices, "weights": weights, "unit": "m"}
        before = fit(data, model=m, mode="auto", max_pose_step=0.5)
        after = fit(data, model=m, mode="auto", max_pose_step=0.5, shape_limit=1)
        self.assertGreater(before["shape"][1].abs().max().item(), 1)
        self.assertLessEqual(after["shape"].abs().max().item(), 1)
        self.assertNotIn("shape_peak_before_refit", before)
        torch.testing.assert_close(
            after["shape_peak_before_refit"], before["shape"].abs().amax(1)
        )
        torch.testing.assert_close(
            after["error_before_refit_mm"], before["mean_error_mm"]
        )
        for name in ("shape", "pose", "rotation", "translation_m", "vertices_m"):
            self.assertTrue(torch.equal(before[name][0], after[name][0]))
        dist = (after["vertices_m"] - vertices).norm(dim=-1)
        error = (dist * weights).sum(1) * 1000 / weights.sum(1)
        torch.testing.assert_close(after["mean_error_mm"], error, rtol=1e-4, atol=1e-4)

    def test_invalid_limits(self):
        for name in ("shape_limit", "max_pose_step"):
            for value in (True, 0, -1, math.nan, math.inf):
                with self.assertRaisesRegex(ValueError, name):
                    fit_mesh(self.model, torch.zeros(1, 778, 3), **{name: value})
