"""Synthetic clip checks without model assets or the optional TactoHand environment."""

import hashlib
import io
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import torch

if find_spec("manoify.workbench"):
    from manoify.workbench import grasp, interaction
else:
    from workbench import grasp, interaction


def predictions():
    p = np.zeros((1, 3, 2, 778))
    p[0, :, 1, 9] = [0, 0.75, 0.95]
    return {
        "source_frame_indices": np.array([0, 3, 6]),
        "contact_prob": p,
        "hand_visibility_prob_10hz": np.ones((1, 3, 2)),
    }


class InteractionTest(unittest.TestCase):
    def test_native_translation_recovers_perspective_without_changing_joints(self):
        rng = np.random.default_rng(19)
        xyz = rng.uniform(-0.07, 0.07, (21, 3))
        original = xyz.copy()
        t = np.array([0.1, -0.07, 0.88])
        k = np.array([800, 790, 230, 190])
        j = xyz + t
        obs = np.ones_like(xyz)
        obs[:, :2] = j[:, :2] / j[:, 2:] * k[:2] + k[2:]
        obs[0] = (500, 900, 0)
        np.testing.assert_allclose(grasp.locate_wrist(xyz, obs, k), t, atol=1e-6)
        np.testing.assert_array_equal(xyz, original)
        with self.assertRaises(ValueError):
            grasp.locate_wrist(xyz, np.zeros_like(obs), k)

    def test_native_contact_depth_corrects_only_observed_wrist(self):
        t = torch.tensor([[0.0, 0.0, 840.0], [0.0, 0.0, 820.0]])
        c = torch.tensor([[0.0, 0.0, 1000.0]]).expand(2, -1)
        rot = torch.eye(3).expand(2, -1, -1)
        box = torch.tensor([[-200.0] * 3, [200.0] * 3])
        plane = torch.linspace(-200, 200, 5).view(1, 1, 5, 1, 1).expand(1, 1, 5, 2, 2)
        active = torch.tensor([[True], [False]])
        result = grasp.contact_depth(
            t,
            t[:, None],
            rot,
            c,
            plane,
            box,
            torch.tensor([[0]]),
            active,
            [],
            torch.ones(2, 1),
        )
        torch.testing.assert_close(result[0], c[0])
        torch.testing.assert_close(result[1], t[1])

    def test_no_contact_keeps_parameters_and_stops_before_solver(self):
        from types import SimpleNamespace

        class Template:
            layer = SimpleNamespace(hand_mean=torch.zeros(45))

            def geometry(self, pose, beta):
                return torch.zeros(1, 21, 3), torch.zeros(1, 778, 3)

        frames = [
            {
                "index": i,
                "pose": [0.0] * 45,
                "shape": [0.0] * 10,
                "translation_m": [0.0, 0.0, 1.0],
                "rotation": np.eye(3).tolist(),
                "mapping": {"source_to_crop": np.eye(3)[:2].tolist()},
                "points": np.zeros((21, 3)).tolist(),
                "camera": [600, 600, 320, 240],
            }
            for i in range(3)
        ]
        before = repr(frames)
        pins, scene = grasp.refine(
            Template(),
            None,
            frames,
            1,
            np.arange(3),
            np.zeros((3, 778)),
            np.ones(3),
            None,
            None,
        )
        self.assertEqual(repr(frames), before)
        self.assertTrue((pins == -1).all())
        self.assertIsNone(scene)

    def test_side_and_repeated_samples(self):
        pred = predictions()
        pred["source_frame_indices"][1] = 0
        ix, p, _ = interaction.observations(pred, "right", 7)
        np.testing.assert_array_equal(ix, [0, 6])
        np.testing.assert_allclose(p[:, 9], [0.75, 0.95])
        self.assertFalse(interaction.observations(pred, "left", 7)[1].any())
        with self.assertRaises(ValueError):
            interaction.observations(pred, "right", 6)

    def test_map_uses_source_indices_and_does_not_mutate_input(self):
        frames = [{"index": i} for i in (2, 4, 5, 7)]
        parent = {
            "source": b"video",
            "initial": [],
            "prediction": predictions(),
            "data": {
                "timeline": {"states": ["fit"] * 8},
                "name": "test.mp4",
                "side": "right",
                "sequence": {"mode": "temporal"},
                "frames": frames,
                "seconds": 1,
            },
        }
        with patch.object(interaction, "predict", side_effect=AssertionError):
            result = interaction.analyze(None, parent, b"", "map", lambda *_: None)
        self.assertTrue(all("observation" not in f for f in frames))
        self.assertEqual([f["observation"] for f in result["frames"]], [0, 1, 1, 2])
        saved = {"interaction_" + k: v for k, v in result["interaction"].items()}
        data = {"sequence": parent["data"]["sequence"], "frames": frames}
        interaction.restore(data, saved)
        self.assertEqual(data["frames"], result["frames"])
        saved["interaction_anchors"][0][0] = 778
        with self.assertRaises(ValueError):
            interaction.restore(data, saved)

    def test_stable_grip_requires_distinct_samples_and_releases(self):
        p = np.ones((9, 778))
        vis = np.ones(9)
        vis[4] = 0
        ids = np.arange(160).reshape(5, 32)
        owner = np.repeat(np.arange(9), 3)
        link = np.ones(26, dtype=bool)
        spans, hit = grasp.intervals(p, vis, ids, owner, link)
        self.assertEqual(spans, [(3, 12), (18, 27)])
        self.assertFalse(hit[12:15].any())
        link[8] = False
        self.assertEqual(
            grasp.intervals(p, vis, ids, owner, link)[0], [(3, 9), (18, 27)]
        )
        self.assertFalse(grasp.intervals(p * 0, vis, ids, owner, link)[0])
        self.assertFalse(grasp.intervals(p, vis, ids, owner[3:6], link[:2])[0])

    def test_lift_trigger_and_pause(self):
        p = np.ones((5, 778))
        centers = np.zeros((5, 3))
        args = (
            p,
            np.ones(5),
            np.arange(160).reshape(5, 32),
            np.arange(5),
            np.ones(4, dtype=bool),
        )
        self.assertFalse(grasp.intervals(*args, centers)[0])
        centers[2:, 0] = 0.007
        self.assertEqual(grasp.intervals(*args, centers)[0], [(2, 5)])
        p[:, 64:] = 0
        self.assertFalse(grasp.intervals(*args, centers)[0])

    def test_sdf_xyz_and_gradient(self):
        x = torch.tensor([[[0.25, 0.0, 0.0]]], requires_grad=True)
        grid = torch.tensor([-1.0, 0.0, 1.0]).expand(1, 1, 2, 2, 3)
        sample = grasp.distance_field(grid, torch.tensor([[-1.0] * 3, [1.0] * 3]), x)
        self.assertAlmostEqual(sample.item(), 0.25)
        sample.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[1.0, 0.0, 0.0]]]))

    def test_object_bound_to_source_and_pose_order(self):
        def packet(pose):
            buf = io.BytesIO()
            np.savez(
                buf,
                video_sha256=hashlib.sha256(b"original").hexdigest(),
                object_to_camera=pose,
                camera=[600, 600, 320, 240],
                bounds_m=[[-1.0] * 3, [1.0] * 3],
                sdf_m=np.arange(8).reshape(2, 2, 2) - 3,
            )
            return buf.getvalue()

        pose = np.tile(np.eye(4), (4, 1, 1))
        pose[:, 0, 3] = np.arange(4)
        frames = [{"index": 0}, {"index": 3}]
        raw = packet(pose)
        with self.assertRaises(ValueError):
            interaction.object_data(raw, b"other", frames, 4)
        actual = interaction.object_data(raw, b"original", frames, 4)
        np.testing.assert_array_equal(actual[2][:, 0, 3], [0, 3])
        pose[1, 0, 0] = -1
        with self.assertRaises(ValueError):
            interaction.object_data(packet(pose), b"original", frames, 4)
