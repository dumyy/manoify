"""Synthetic object surfaces and grip trajectories. No model weights required."""

import hashlib
import io
import unittest
from importlib.util import find_spec

import numpy as np
import torch

if find_spec("manoify.workbench"):
    from manoify.workbench import interaction, objects
else:
    from workbench import interaction, objects


class ObjectTest(unittest.TestCase):
    def test_rigid_motion_and_gradients(self):
        xyz = torch.tensor(
            [[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [5.0, 20.0, 0.0], [0.0, 0.0, 10.0]],
            dtype=torch.float64,
        )
        rot = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=xyz.dtype
        )
        path = torch.stack((xyz, xyz @ rot.T + 7, xyz + 2))
        template = objects.reference(path)
        r, c = objects.align(template, path)
        torch.testing.assert_close(r[1] @ r[0].T, rot)
        torch.testing.assert_close(template @ r.mT + c, path)
        path[1, 0, 1] += 5
        path.requires_grad_()
        loss = objects.rigid_loss(path, template)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(path.grad).all())
        torch.testing.assert_close(path.grad.sum(1), torch.zeros_like(path[:, 0]))
        self.assertTrue((torch.linalg.det(r) > 0).all())

    def test_no_rotation_for_degenerate_contacts(self):
        p = torch.arange(36, dtype=torch.float32).reshape(3, 4, 3)
        self.assertIsNone(objects.reference(p))
        self.assertIsNone(objects.reference(p[:, :2]))

    def test_no_interpolation_when_a_grip_is_lost(self):
        frames = [
            {"index": k, "v": [[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0]]}
            for k in [0, 2, 6, 8, 10, 12, 14]
        ]
        pins = np.array([[0, 1, 2, -1, -1]] * 7)
        pins[4] = -1
        track = objects.grip_track(frames, pins, 2)
        self.assertEqual(
            [(g["start"], len(g["poses"])) for g in track], [(0, 2), (2, 2), (5, 2)]
        )

    def test_ellipsoid_surface_axes_and_winding(self):
        z, y, x = np.mgrid[-1:1:24j, -1:1:26j, -1:1:32j]
        sdf = (x / 0.75) ** 2 + (y / 0.5) ** 2 + (z / 0.25) ** 2 - 1
        v, f = objects.surface(sdf, np.array([[-1.0] * 3, [1.0] * 3]))
        v = np.array(v)
        np.testing.assert_allclose(v.max(0), [0.75, 0.5, 0.25], atol=0.04)
        a, b, c = v[np.asarray(f)].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        self.assertTrue(((normal * a).sum(1) > 0).all())

    def test_mesh_only_needs_valid_indices_and_synced_calibration(self):
        buf = io.BytesIO()
        packet = {
            "object_vertices_m": np.eye(3),
            "object_faces": [[0, 1, 2]],
            "object_to_camera": np.repeat(np.eye(4)[None], 3, axis=0),
            "camera": [100, 100, 40, 40],
            "video_sha256": hashlib.sha256(b"abc").hexdigest(),
        }
        np.savez(buf, **packet)
        args = buf.getvalue(), b"abc", [{"index": 1}], 3
        scene, k = interaction.object_data(*args, display_only=True)
        self.assertEqual(len(scene["poses"]), 1)
        self.assertEqual(scene["faces"], [[0, 1, 2]])
        self.assertEqual(len(k), 4)
        with self.assertRaises(ValueError):
            interaction.object_data(*args)
        with self.assertRaises(ValueError):
            objects.restore_tool(dict(packet, object_faces=[[0, -1, 2]]), 3)
        packet["object_to_camera"][1, 1, 1] = -1.0
        with self.assertRaises(ValueError):
            objects.restore_tool(packet, 3)
