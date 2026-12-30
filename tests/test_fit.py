import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from manoify import Mano, Skeleton, calibrate_regressor, fit, fit_3d
from manoify.solver import project

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "hand.json"


class FittingTests(unittest.TestCase):
    def test_invalid_tip_vertices(self):
        for ids in (
            [1, 2],
            [1, 2, 3, 4, 4],
            [0, 1, 2, 3, 778],
            [1, 2, 3, 4, -1],
            [1, 2, 3, 4, 5.0],
            [True, 2, 3, 4, 5],
        ):
            with self.assertRaisesRegex(ValueError, "tip vertices"):
                Mano("MANO_RIGHT.pkl", tip_vertices=ids)
        for option in ({"joint_convention": "freihand"}, {"joint_regressor": []}):
            with self.assertRaisesRegex(ValueError, "native MANO"):
                Mano("MANO_RIGHT.pkl", tip_vertices=range(5), **option)

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_tip_vertices(self):
        path = os.environ["MANO_FILE"]
        ids = [745, 317, 444, 556, 673]
        for dim in (30, 45):
            custom = Mano(path, pose_dim=dim, tip_vertices=ids)
            default = Mano(path, pose_dim=dim)
            pose = torch.linspace(-0.15, 0.15, 2 * dim).reshape(2, dim)
            shape = torch.linspace(-0.5, 0.5, 20).reshape(2, 10)
            j, v = custom.geometry(pose, shape)
            orig, mesh = default.geometry(pose, shape)
            torch.testing.assert_close(mesh, v)
            keep = [i for i in range(21) if i not in range(4, 21, 4)]
            torch.testing.assert_close(j[:, keep], orig[:, keep])
            torch.testing.assert_close(j[:, 4::4], v[:, ids])
            torch.testing.assert_close(custom._joint_evaluator()(pose, shape), j)

    def test_regional_calibration(self):
        from manoify import RegionalMap, calibrate_regions

        rng = np.random.default_rng(48)
        source = rng.normal(0, 0.03, (22, 16, 3))
        ids = np.arange(778) % 16
        sw = np.eye(2)[np.arange(16) // 8]
        target = source[:, ids] + 0.1 * (source[:, (ids + 1) % 16] - source[:, ids])
        weights = sw[ids]
        mapping = calibrate_regions(source[:20], target[:20], sw, weights, neighbors=6)
        v = source[20:]
        estimate = mapping(v)
        self.assertEqual(estimate.shape, (2, 778, 3))
        rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(
            mapping(v @ rot + 0.4), estimate @ rot + 0.4, atol=1e-6
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.npz"
            mapping.save(path)
            loaded = RegionalMap.load(path)
            np.testing.assert_allclose(loaded(v[:1]), estimate[:1], atol=1e-7)
        with self.assertRaises(ValueError):
            mapping(v[:, :15])
        with self.assertRaises(ValueError):
            calibrate_regions(source, target, sw, weights, blend=2, neighbors=6)
        with self.assertRaises(ValueError):
            calibrate_regions(source, target, sw * 0, weights, neighbors=6)

    def test_soft_wrist_crop(self):
        from manoify.transfer import _wrist_weights

        x = torch.zeros(4, 21, 4)
        x[:, :, 3] = 1.0
        x[:, [5, 9, 13, 17], 1] = 0.1
        x[1, 0, 3] = 0
        x[2, [5, 9], 3] = 0
        x[3, 5, 3] = 0
        x[3, 5, :3] = -100
        v = torch.tensor(
            [[[0.0, -0.05, 0.0], [0.0, 0.0, 0.0], [0.0, 0.04, 0.0]]]
        ).expand(4, -1, -1)
        w = _wrist_weights(v, x)
        torch.testing.assert_close(w.mean(1), torch.ones(4))
        self.assertTrue((w[0].diff() > 0).all())
        torch.testing.assert_close(w[1:3], torch.ones_like(w[1:3]))
        torch.testing.assert_close(w[3], w[0])
        rot = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        y = x.clone()
        y[:, :, :3] = x[:, :, :3] @ rot * 1000 + 25
        torch.testing.assert_close(_wrist_weights(v @ rot * 1000 + 25, y), w)

    def test_surface_map(self):
        from manoify import calibrate_surface

        rng = np.random.default_rng(23)
        x = rng.normal(size=(5, 37, 3)) * 0.03
        order = np.arange(778) % 37
        mat = calibrate_surface(x, x[:, order], neighbors=3, ridge_mm=0.01)
        np.testing.assert_allclose(mat.sum(1), 1)
        np.testing.assert_allclose(mat @ (x + 1), x[:, order] + 1, atol=1e-6)
        with self.assertRaises(ValueError):
            calibrate_surface(x, x[:1, order])

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_anchored_surface(self):
        from manoify import export_mano45, fit_surface, replay_mano45

        m = Mano(os.environ["MANO_FILE"], pose_dim=15)
        j, v = m.geometry(torch.zeros(1, 15), torch.zeros(1, 10))
        f = m.layer.faces_tensor.clone().long()
        # Subdivide one triangle and reverse all vertex IDs.
        a, b, c = f[0].tolist()
        v = torch.cat((v, v[:, f[0]].mean(1, keepdim=True)), 1).flip(1)
        f = 778 - torch.cat(
            (f[1:], torch.tensor([[a, b, 778], [b, c, 778], [c, a, 778]])), 0
        )
        args = {"steps": 100, "init_steps": 180}
        out = fit_surface(m, v, f, j, **args)
        other = fit_surface(m, v * 1000, f, j * 1000, unit="mm", **args)
        self.assertLess(out["chamfer_mm"].item(), 0.15)
        self.assertLess(other["chamfer_mm"].item(), 0.15)
        torch.testing.assert_close(
            out["joints_m"], other["joints_m"], atol=0.0002, rtol=0
        )
        r = replay_mano45(
            Mano(os.environ["MANO_FILE"], pose_dim=45), export_mano45(m, out)
        )
        torch.testing.assert_close(r["joints_m"], out["joints_m"])
        for faces in (f.float(), f + 1, f * 0):
            with self.assertRaises(ValueError):
                fit_surface(m, v, faces, j, **args)

    def test_joint_map(self):
        from manoify import map_joints_3d

        src = torch.arange(120).reshape(2, 20, 3)
        order = [19, -1, *range(19)]
        out = map_joints_3d(src, order)
        self.assertEqual(out.shape, (2, 21, 4))
        torch.testing.assert_close(out[:, 0, :3], src[:, 19].float())
        self.assertEqual(out[:, 1].count_nonzero(), 0)
        self.assertEqual(out[:, :, 3].sum(), 40)
        with self.assertRaises(ValueError):
            map_joints_3d(src, list(range(21)))
        with self.assertRaises(ValueError):
            map_joints_3d(src, [0] * 21)

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_mesh_roundtrip(self):
        from manoify import export_mano45, fit_mesh, replay_mano45

        native = Mano(os.environ["MANO_FILE"], pose_dim=45)
        reg = torch.eye(778)[:21]
        pca = Mano(os.environ["MANO_FILE"], pose_dim=30, joint_regressor=reg)
        q = torch.linspace(-0.15, 0.15, 60).reshape(2, 30)
        shape = torch.linspace(-0.45, 0.45, 20).reshape(2, 10)
        r = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]).expand(
            2, -1, -1
        )
        t = torch.tensor([[0.1, -0.2, 0.5], [0.03, 0.1, 0.65]])
        src = pca.geometry(q, shape)[1] @ r.mT + t[:, None]
        payload = export_mano45(
            pca, {"pose": q, "shape": shape, "rotation": r, "translation_m": t}
        )
        restored = replay_mano45(native, json.loads(json.dumps(payload)))
        torch.testing.assert_close(restored["vertices_m"], src, atol=1e-6, rtol=0.0)
        out = fit_mesh(native, src * 1000, unit="mm", batch_size=1)
        self.assertLess(out["mean_error_mm"].max().item(), 0.005)
        dec = replay_mano45(native, export_mano45(native, out))
        torch.testing.assert_close(dec["joints_m"], out["joints_m"])
        torch.testing.assert_close(
            (dec["vertices_m"] - src).norm(dim=-1).mean(1) * 1000,
            out["mean_error_mm"],
            atol=1e-4,
            rtol=0.0,
        )
        with self.assertRaises(ValueError):
            fit_mesh(native, src[:, :777])
        with self.assertRaises(ValueError):
            fit_mesh(native, torch.zeros_like(src))
        with self.assertRaises(ValueError):
            replay_mano45(native, {**payload, "side": "unknown"})

    def test_contact_mode_dispatch(self):
        from unittest.mock import patch

        from manoify import refine_contacts
        from manoify.surface import depth, sdf

        pose = torch.arange(3.0)[:, None]

        def trial(model, q, *args, surface, **options):
            if surface is depth:
                return q + 10, torch.ones(3, 15), torch.tensor([[0.0], [1.0], [2.0]])
            self.assertIs(surface, sdf)
            torch.testing.assert_close(q, pose[1:])
            return q + 20, torch.ones(2, 15), torch.tensor([[0.0], [1.0]])

        with patch("manoify.collision.refine", side_effect=trial) as run:
            args = (None, pose, pose, pose, pose, pose, torch.abs)
            first = refine_contacts(*args, mode="standard")
            self.assertEqual(run.call_count, 1)
            torch.testing.assert_close(first[0], pose + 10)
            final, _, lengths = refine_contacts(*args, mode="annotation")
            self.assertEqual(run.call_count, 3)
            torch.testing.assert_close(final[:, 0], torch.tensor([10.0, 21.0, 12.0]))
            torch.testing.assert_close(lengths[:, 0], torch.tensor([0.0, 0.0, 2.0]))
            with self.assertRaises(ValueError):
                refine_contacts(*args, mode="invalid")

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_contact_modes_match_export(self):
        from manoify import fit_prior

        for convention in ("mano", "freihand"):
            m = Mano(os.environ["MANO_FILE"], pose_dim=45, joint_convention=convention)
            poses = torch.linspace(-0.2, 0.2, 450).reshape(10, 45)
            prior = fit_prior(m, poses, scale=0.8)
            xyz = m(poses[:2], torch.zeros(2, 10)) * 1000
            for mode in ("standard", "annotation"):
                output = fit_3d(
                    m,
                    xyz,
                    unit="mm",
                    solver="lm",
                    steps=2,
                    contact_mode=mode,
                    contact_prior=prior,
                )
                world = (
                    m(output["pose"], output["shape"]) @ output["rotation"].mT
                    + output["translation_m"][:, None]
                )
                torch.testing.assert_close(output["joints_m"], world)
                torch.testing.assert_close(
                    output["mean_error_mm"],
                    (world * 1000 - xyz).norm(dim=2).mean(1),
                    atol=1e-4,
                    rtol=1e-5,
                )
                self.assertTrue(
                    (output["crossing_after_mm"] <= output["crossing_before_mm"]).all()
                )

    def test_sdf_crossed_edge_sample(self):
        from types import SimpleNamespace

        from manoify.surface import _edge_samples

        # Edge 0--1 crosses a slab, but both of its endpoints are outside.
        mesh = torch.tensor(
            [
                [
                    [0.0, 0.0, -3.0],
                    [0.0, 0.0, 3.0],
                    [3.0, 0.0, -3.0],
                    [-2.0, -2.0, -1.0],
                    [0.0, 2.0, -1.0],
                    [2.0, -2.0, -1.0],
                    [-2.0, -2.0, 1.0],
                    [2.0, -2.0, 1.0],
                    [0.0, 2.0, 1.0],
                ]
            ]
        )
        cross = SimpleNamespace(
            faces=torch.arange(9).reshape(3, 3),
            region=torch.tensor([1, 2, 2]),
            pairs=torch.full((3, 3), 5),
        )
        contacts = (
            torch.zeros(2, dtype=torch.long),
            torch.tensor([0, 0]),
            torch.tensor([1, 2]),
            torch.ones(2),
        )
        keys, t = _edge_samples(
            cross, mesh, contacts, torch.tensor([0]), torch.tensor([5])
        )
        i = (keys == torch.tensor([0, 0, 0, 1])).all(1)
        torch.testing.assert_close(t[i], torch.tensor([0.5]))

    def test_surface_distances(self):
        from manoify.surface import _closest, _projected_gap

        tri = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        points = torch.tensor(
            [[1.0, 2.0, -1.0], [1.0, -1.0, 0.0], [4.0, 1.0, 3.0], [-1.0, -1.0, 1.0]]
        )
        bary, offset, normal = _closest(points, tri.expand(4, -1, -1))
        expected = torch.tensor(
            [[1.0, 2.0, 0.0], [1.0, 0.0, 0.0], [3.5, 0.5, 0.0], [0.0, 0.0, 0.0]]
        )
        torch.testing.assert_close(bary @ tri, expected)
        torch.testing.assert_close(offset, points - expected)
        torch.testing.assert_close(normal[:, 2], torch.ones(4))
        inside = torch.tensor([[0.1, 0.5, -1.0], [0.2, 0.6, -2.0], [1.0, 0.5, -3.0]])
        # No projected vertex lies inside the opposite triangle here.
        other = torch.tensor([[1.0, -1.0, -2.0], [1.0, 5.0, -2.0], [2.0, 5.0, -2.0]])
        b = torch.stack((inside, other, other + 10))
        gap, a_weight, b_weight = _projected_gap(tri.expand_as(b), b)
        torch.testing.assert_close(gap, torch.tensor([-3.0, -2.0, torch.inf]))
        delta = (b_weight[:2, None] @ b[:2]).squeeze(1) - a_weight[:2] @ tri
        torch.testing.assert_close(delta[:, :2], torch.zeros(2, 2))
        torch.testing.assert_close(delta[:, 2], gap[:2])

    def test_adaptive_weights(self):
        from manoify.joint import adaptive_weights, twist_weights

        z = torch.zeros(2, 60)
        z[:, :4] = torch.tensor([0.0, -0.75, 1.5, -5.0])
        lengths = torch.zeros(2, 15)
        lengths[1, :2] = 80
        smooth, pairs = adaptive_weights(z, lengths)
        torch.testing.assert_close(
            smooth[0, :4], torch.tensor([0.55, 0.925, 1.30, 1.30])
        )
        torch.testing.assert_close(smooth[0], smooth[1])
        torch.testing.assert_close(pairs, torch.ones_like(lengths))
        twist, _ = twist_weights(z, lengths)
        torch.testing.assert_close(twist[0, :12], twist[1, :12])
        torch.testing.assert_close(twist[:, 12], torch.tensor([0.55, 0.30]))
        torch.testing.assert_close(twist[0, :4], torch.tensor([0.8, 1.1, 1.4, 1.4]))

    def test_joint_prior_jacobian(self):
        from manoify.joint import _linearize

        pose = torch.linspace(-0.25, 0.25, 90, dtype=torch.float64).reshape(2, 45)

        def prior(q):
            return torch.stack((q[:, 0].square(), q[:, 1] - 2 * q[:, 3]), dim=1)

        value, jac = _linearize(prior, pose)
        expected = pose.new_zeros(2, 2, 45)
        expected[:, 0, 0] = 2 * pose[:, 0]
        expected[:, 1, 1] = 1
        expected[:, 1, 3] = -2
        torch.testing.assert_close(value, prior(pose))
        torch.testing.assert_close(jac, expected)

    def test_contact_indices_and_lengths(self):
        from types import SimpleNamespace

        from manoify.kinematics import Crossings

        points = (
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [0.0, 4.0, 0.0],
                    [1.0, -2.0, -1.0],
                    [1.0, 6.0, -1.0],
                    [1.0, 0.0, 1.0],
                ]
            )
            / 1000
        )
        weights = torch.zeros(6, 16)
        weights[:3, 1] = weights[3:, 4] = 1
        detector = Crossings(
            SimpleNamespace(
                faces=np.arange(6).reshape(2, 3), lbs_weights=weights, v_template=points
            )
        )
        batch = points.repeat(2, 1, 1)
        batch[1, 3:, 0] += 0.01
        lengths, (frame, i, j, sizes) = detector(batch, return_contacts=True)
        self.assertEqual(frame.tolist(), [0])
        self.assertEqual({i.item(), j.item()}, {0, 1})
        torch.testing.assert_close(sizes, torch.tensor([3.0]))
        torch.testing.assert_close(detector(batch), lengths)
        torch.testing.assert_close(lengths.sum(1), torch.tensor([3.0, 0.0]))

    def test_crossing_length_and_touch(self):
        from manoify.kinematics import crossing_length

        a = torch.tensor([[0.0, 0, 0], [4, 0, 0], [0, 4, 0]])
        b = torch.tensor([[1.0, -2, -1], [1.0, 6, -1], [1.0, 0, 1]])
        # At z=0, the second triangle spans y in [-1,3].
        pair = torch.stack(
            [b, b + torch.tensor([5.0, 0, 0]), b + torch.tensor([0.0, 0, 1]), a]
        )
        expected = torch.tensor([3.0, 0.0, 0.0, 0.0])
        torch.testing.assert_close(crossing_length(a.expand_as(pair), pair), expected)
        torch.testing.assert_close(crossing_length(pair, a.expand_as(pair)), expected)

    def test_motion_screen(self):
        from manoify.kinematics import bend_from_points, excess_deg

        a = torch.zeros(2, 4, 3, 3)
        a[0, 0, 0, 0] = 111
        a[1, 1, 1, 1] = -25
        self.assertEqual(excess_deg(a).sum().item(), 6.0)
        self.assertEqual(excess_deg(a, 5).sum().item(), 0.0)
        x = torch.zeros(1, 21, 3)
        x[0, 5:9] = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0]])
        bends, valid = bend_from_points(x, torch.ones(1, 21, dtype=torch.bool))
        self.assertEqual(valid.sum().item(), 2)
        torch.testing.assert_close(bends[valid], torch.tensor([90.0, 0.0]))

    @unittest.skipUnless(
        os.environ.get("MANO_FILE"), "set MANO_FILE to a trusted local model"
    )
    def test_kinematic_replay(self):
        from manoify.joint import fit_prior
        from manoify.kinematics import evaluate

        model = Mano(os.environ["MANO_FILE"])
        q = torch.zeros(1, 30)
        b = torch.zeros(1, 10)
        result = next(iter(evaluate(model, q, b)))
        full = Mano(os.environ["MANO_FILE"], pose_dim=45)
        training = torch.linspace(-0.15, 0.15, 450).reshape(10, 45)
        prior = fit_prior(full, training)
        residuals = prior(training[:2])
        self.assertEqual(residuals.shape, (2, 60))
        self.assertTrue(torch.isfinite(residuals).all())
        torch.testing.assert_close(residuals[:1], prior(training[:1]))
        replay = next(iter(evaluate(full, q @ model.layer.hand_components, b)))
        self.assertEqual(result, replay)
        self.assertEqual(len(result["angles_deg"]), 4)

    def test_calibration_preserves_frame_and_mask(self):
        rng = np.random.default_rng(1)
        v = rng.normal(size=(12, 778, 3)) * 0.05
        # Use paired adjacent points so the two correct neighbors are unambiguous.
        v[:, 21:42] = v[:, :21] + rng.normal(size=(12, 21, 3)) * 0.002
        xyz = v[:, :21] * 0.7 + v[:, 21:42] * 0.3
        x = np.concatenate((xyz, np.ones((12, 21, 1))), axis=2)
        x[0, 3] = [1e4, 2, 3, 0]
        x[1, 4, 3] = 0.5
        reg = calibrate_regressor(v, x, neighbors=2, ridge_mm=0.01)
        np.testing.assert_allclose(reg.sum(1), 1)
        np.testing.assert_allclose(reg @ v, xyz, atol=1e-6)
        offset = rng.normal(size=(12, 1, 3))
        x[:, :, :3] += offset
        moved = calibrate_regressor(v + offset, x, neighbors=2, ridge_mm=0.01)
        np.testing.assert_allclose(reg, moved, atol=1e-8)
        x[:, 5, 3] = 0
        with self.assertRaises(ValueError):
            calibrate_regressor(v, x)
        with self.assertRaises(ValueError):
            Mano("unused", joint_regressor=np.zeros((21, 778)))

    def test_prior_weight(self):
        data = json.loads(EXAMPLE.with_name("hand3d.json").read_text())
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                fit_3d(self.model, data["joints_3d"], prior_weight=bad)
        pts = torch.tensor(data["joints_3d"])
        for solver in ("lm", "adam"):
            r = fit_3d(self.model, pts, solver=solver, steps=4, prior_weight=10)
            s = ((r["joints_m"] - pts[:, :, :3]) * 1000).square().sum(-1)
            w = pts[:, :, 3]
            data_cost = (200 * (torch.sqrt(1 + s / 100) - 1) * w).sum(1) / w.sum(1)
            torch.testing.assert_close(
                r["objective"],
                data_cost + 0.2 * r["pose"].square().sum(1),
                atol=0.0001,
                rtol=1e-5,
            )

    def test_lm_batch_units_masks_and_warm_start(self):
        model = Skeleton("left")
        pose = torch.linspace(-0.1, 0.4, 40).reshape(2, 20)
        xyz = model(pose, torch.empty(2, 0)) + torch.tensor([0.05, -0.1, 0.4])
        obs = torch.cat((xyz, torch.ones(2, 21, 1)), dim=-1)
        obs[0, 4] = 0
        obs[1, 6, 3] = 0.4
        batch = fit_3d(model, obs, solver="lm")
        self.assertLess(batch["mean_error_mm"].max().item(), 0.1)
        self.assertEqual(batch["shape"].shape, (2, 0))
        for i in range(2):
            mm = obs[i : i + 1].clone()
            mm[..., :3] *= 1000
            mm[mm[..., 3] == 0] = torch.tensor([1e8, 1e8, 1e8, 0])
            single = fit_3d(model, mm, unit="mm", solver="lm", steps=15)
            torch.testing.assert_close(
                single["joints_m"][0], batch["joints_m"][i], atol=5e-5, rtol=0
            )
        warm = fit_3d(model, xyz, solver="lm", steps=1, initial_pose=pose)
        self.assertLess(warm["mean_error_mm"].max().item(), 0.1)
        with self.assertRaises(ValueError):
            fit_3d(model, xyz, solver="other")
        with self.assertRaises(ValueError):
            fit_3d(model, xyz, solver="lm", pca_init_steps=1)
        repeated = fit_3d(model, xyz[:1].expand(257, -1, -1), solver="lm", steps=3)
        torch.testing.assert_close(
            repeated["joints_m"][0], repeated["joints_m"][-1], atol=1e-5, rtol=0
        )

    @unittest.skipUnless(
        os.environ.get("MANO_FILE"), "set MANO_FILE to a trusted local model"
    )
    def test_lm_joint_path_and_replay(self):
        for convention, dim in (("mano", 15), ("freihand", 30), ("mano", 45)):
            model = Mano(
                os.environ["MANO_FILE"], joint_convention=convention, pose_dim=dim
            )
            pose = torch.linspace(-0.2, 0.3, dim * 2).reshape(2, dim)
            shape = torch.linspace(-1, 1, 20).reshape(2, 10)
            xyz, mesh = model.geometry(pose, shape)
            torch.testing.assert_close(
                model._joint_evaluator()(pose, shape), xyz, atol=3e-7, rtol=0
            )
            if convention == "freihand":
                custom = Mano(
                    os.environ["MANO_FILE"],
                    joint_regressor=model.regressor[model.order],
                )
                torch.testing.assert_close(custom.geometry(pose, shape), (xyz, mesh))
                torch.testing.assert_close(
                    custom._joint_evaluator()(pose, shape), xyz, atol=3e-7, rtol=0
                )
                torch.testing.assert_close(
                    mesh[:, [744, 320, 443, 555, 672]], xyz[:, 4::4]
                )
            out = fit_3d(model, xyz, solver="lm")
            local = model(out["pose"], out["shape"])
            torch.testing.assert_close(
                local @ out["rotation"].mT + out["translation_m"][:, None],
                out["joints_m"],
            )
            self.assertLess(out["mean_error_mm"].max().item(), 1.0)
            if dim == 45:
                staged = fit_3d(model, xyz, solver="lm", pca_init_steps=15)
                seed = fit_3d(Mano(os.environ["MANO_FILE"]), xyz, solver="lm")
                manual = fit_3d(
                    model,
                    xyz,
                    solver="lm",
                    initial_pose=seed["pose"] @ model.initial_basis,
                )
                torch.testing.assert_close(
                    staged["joints_m"], manual["joints_m"], atol=2e-5, rtol=0
                )
                with self.assertRaises(ValueError):
                    fit_3d(model, xyz, solver="lm", initial_pose=pose, pca_init_steps=1)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        example = json.loads(EXAMPLE.read_text())
        cls.xy = torch.tensor(example["points"])
        cls.camera = torch.tensor(example["camera"], dtype=torch.float32)
        cls.model = Skeleton()
        cls.one = fit(cls.model, cls.xy, cls.camera)

    def test_camera_and_geometry(self):
        r = self.one
        self.assertLess(r["mean_error_px"].item(), 4.0)
        self.assertGreater(r["joints_m"][..., 2].min().item(), 0)
        torch.testing.assert_close(
            project(r["joints_m"], self.camera), r["projected_px"]
        )
        torch.testing.assert_close(torch.linalg.det(r["rotation"]), torch.ones(1))
        replay = (
            self.model(r["pose"], r["shape"]) @ r["rotation"].mT
            + r["translation_m"][:, None]
        )
        torch.testing.assert_close(replay, r["joints_m"])

    def test_batch_independence_and_masking(self):
        batch = self.xy.repeat(3, 1, 1)
        batch[1, 15, :2] = torch.tensor([99999.0, -10000.0])
        batch[2, :, :2] += 45.0
        r = fit(self.model, batch, self.camera.expand(3, -1))
        torch.testing.assert_close(r["projected_px"][0], r["projected_px"][1])
        torch.testing.assert_close(
            r["projected_px"][:1], self.one["projected_px"], atol=0.05, rtol=0
        )

    def test_left_with_warm_start(self):
        model = Skeleton("left")
        pose = torch.linspace(-0.15, 0.45, 20).reshape(1, -1)
        xyz = model(pose, torch.empty(1, 0)) + torch.tensor([0.03, 0.04, 0.65])
        xy = project(xyz, self.camera)
        out = fit(model, xy, self.camera, initial_pose=pose)
        self.assertLess(out["mean_error_px"].item(), 2.0)

    def test_three_dimensional_guide(self):
        joints = self.one["joints_m"]
        guide = joints * 1000 + torch.tensor([4.0, -7.0, 8.0])
        a = fit(self.model, self.xy, self.camera, joints_3d=joints)
        b = fit(self.model, self.xy, self.camera, joints_3d=guide)
        self.assertLess(a["mean_error_px"].item(), 5.0)
        torch.testing.assert_close(a["joints_m"], b["joints_m"], atol=2e-4, rtol=0)
        torch.testing.assert_close(a["rotation"].det(), torch.ones(1))
        batch = fit(
            self.model,
            self.xy.expand(2, -1, -1),
            self.camera.expand(2, -1),
            joints_3d=joints.expand(2, -1, -1),
            guide_weight=0.0,
        )
        self.assertEqual(batch["objective"].shape, (2,))
        self.assertTrue(batch["objective"].isfinite().all())

    def test_metric_frame_units_and_missing_data(self):
        data = json.loads(EXAMPLE.with_name("hand3d.json").read_text())
        points = torch.tensor(data["joints_3d"])
        saved = points.clone()
        batch = points.repeat(2, 1, 1)
        batch[1, 15, :3] = torch.tensor([100000.0, -4000.0, 7000.0])
        out = fit_3d(self.model, batch, unit="mm")
        self.assertLess(out["mean_error_mm"].max().item(), 0.5)
        torch.testing.assert_close(out["joints_m"][0], out["joints_m"][1])
        points[..., :3] /= 1000
        single = fit_3d(self.model, points)
        torch.testing.assert_close(
            single["joints_m"], out["joints_m"][:1], atol=1e-5, rtol=0
        )
        err = (single["joints_m"] * 1000 - saved[:, :, :3]).norm(dim=-1)
        weight = saved[:, :, 3]
        torch.testing.assert_close(
            (err * weight).sum(1) / weight.sum(1),
            single["mean_error_mm"],
            atol=1e-4,
            rtol=0,
        )

    def test_metric_left_replay(self):
        model = Skeleton("left")
        pose = torch.linspace(-0.05, 0.35, 20)[None]
        r = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        obs = model(pose, torch.empty(1, 0)) @ r.T + torch.tensor([0.04, -0.03, -0.4])
        original = pose.clone()
        out = fit_3d(model, obs, initial_pose=pose)
        self.assertLess(out["mean_error_mm"].item(), 0.5)
        torch.testing.assert_close(out["rotation"].det(), torch.ones(1))
        replay = (
            model(out["pose"], out["shape"]) @ out["rotation"].mT
            + out["translation_m"][:, None]
        )
        torch.testing.assert_close(out["joints_m"], replay)
        torch.testing.assert_close(pose, original)

    def test_invalid_metric(self):
        for bad in [
            torch.zeros(1, 21, 3),
            torch.zeros(1, 20, 3),
            torch.zeros(1, 21, 4),
            torch.full((1, 21, 3), float("nan")),
            torch.full((1, 21, 4), 1.5),
        ]:
            with self.assertRaises(ValueError):
                fit_3d(self.model, bad)
        for kw in [{"steps": 0}, {"unit": "cm"}, {"initial_pose": [[1.0]]}]:
            with self.assertRaises(ValueError):
                fit_3d(self.model, self.one["joints_m"], **kw)

    def test_metric_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "manoify",
                    str(EXAMPLE.with_name("hand3d.json")),
                    "--out",
                    tmp,
                    "--preview",
                ],
                check=True,
            )
            row = json.loads((Path(tmp) / "hand-0000.json").read_text())
            self.assertNotIn("camera", row)
            self.assertNotIn("projected_px", row)
            self.assertLess(row["mean_error_mm"], 0.5)
            with Image.open(Path(tmp) / "hand-0000.png") as img:
                img.verify()

    def test_invalid_guide(self):
        for xyz in [
            torch.zeros(1, 21, 3),
            torch.ones(1, 20, 3),
            torch.full((1, 21, 3), float("nan")),
        ]:
            with self.assertRaises(ValueError):
                fit(self.model, self.xy, self.camera, joints_3d=xyz)
        with self.assertRaises(ValueError):
            fit(
                self.model,
                self.xy,
                self.camera,
                joints_3d=self.one["joints_m"],
                guide_weight=-1.0,
            )

    def test_invalid_inputs(self):
        for invalid in (self.xy[:, :20], self.xy * torch.nan, self.xy * 0):
            with self.assertRaises(ValueError):
                fit(self.model, invalid, self.camera)
        with self.assertRaises(ValueError):
            fit(self.model, self.xy, -self.camera)
        with self.assertRaises(ValueError):
            fit(self.model, self.xy, self.camera, initial_pose=[[0.0] * 30])
        with self.assertRaises(ValueError):
            fit(self.model, torch.zeros(1, 21, 2), self.camera)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "manoify",
                    str(EXAMPLE),
                    "--out",
                    tmp,
                    "--preview",
                ],
                check=True,
            )
            r = json.loads((Path(tmp) / "hand-0000.json").read_text())
            self.assertEqual(len(r["joints_m"]), 21)
            self.assertEqual(r["model"], "skeleton")
            with Image.open(Path(tmp) / "hand-0000.png") as img:
                img.verify()

    @unittest.skipUnless(
        os.environ.get("MANO_FILE"), "set MANO_FILE to a trusted local model"
    )
    def test_external_model(self):
        model = Mano(os.environ["MANO_FILE"])
        pose = torch.zeros(1, 30)
        joints, vertices = model.geometry(pose, torch.zeros(1, 10))
        self.assertEqual(vertices.shape, (1, 778, 3))
        xyz = joints + torch.tensor([0.03, 0.02, 0.6])
        r = fit(model, project(xyz, self.camera), self.camera)
        self.assertLess(r["mean_error_px"].item(), 3.0)
        torch.testing.assert_close(r["joints_m"][:, 0], r["translation_m"])
        metric = fit_3d(model, xyz)
        self.assertLess(metric["mean_error_mm"].item(), 0.2)
        torch.testing.assert_close(metric["joints_m"][:, 0], metric["translation_m"])
