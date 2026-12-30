import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from manoify.__main__ import _output_ids
from manoify.evaluate import _load, evaluate, save_predictions


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(22).normal(size=(3, 21, 3)) * 0.04
        self.ref = {"ids": ["a", "b", "c"], "joints_m": self.x}

    @unittest.skipUnless(os.environ.get("MANO_FILE"), "requires trusted MANO")
    def test_npz_replay(self):
        src = Path(__file__).resolve().parents[1] / "examples" / "hand3d.json"
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            cmd = [
                sys.executable,
                "-m",
                "manoify",
                "--auto",
                "--mano",
                os.environ["MANO_FILE"],
                "--save-npz",
            ]
            subprocess.run(
                [
                    *cmd,
                    str(src),
                    "--out",
                    str(d),
                    "--steps",
                    "3",
                    "--pose-dim",
                    "30",
                    "--export-mano45",
                ],
                check=True,
            )
            subprocess.run(
                [*cmd, str(d / "mano45.json"), "--out", str(d / "replay")], check=True
            )
            pred = _load(d / "predictions.npz")
            replay = _load(d / "replay" / "predictions.npz")
            self.assertEqual(pred["ids"].tolist(), ["synthetic-3d-001"])
            np.testing.assert_array_equal(pred["ids"], replay["ids"])
            self.assertEqual(pred["vertices_m"].shape, (1, 778, 3))
            for key in ("joints_m", "vertices_m"):
                np.testing.assert_allclose(pred[key], replay[key], atol=1e-6)

    def test_paired_only(self):
        raw = self.x.copy()
        raw[:, :, 0] += np.array([0.003, 0.009, 0.015])[:, None]
        fit = self.x[[2, 0]].copy()
        fit[0] += 0.001
        fit[1] = np.nan
        res = evaluate(
            self.ref,
            {
                "raw": dict(self.ref, joints_m=raw),
                "fit": {"ids": ["c", "a"], "joints_m": fit},
            },
            alignment="none",
        )
        row = res["methods"]["fit"]
        self.assertEqual(row["missing_ids"], ["b"])
        m = row["metrics"]["mpjpe"]
        self.assertEqual(m["invalid_ids"], ["a"])
        self.assertEqual(m["paired"]["n"], 1)
        self.assertEqual(m["paired"]["wins"], 1)
        self.assertAlmostEqual(m["paired"]["delta_mm"], np.sqrt(3) - 15)
        self.assertAlmostEqual(m["paired"]["distance_to_baseline_mm"], np.sqrt(198))

    def test_alignment(self):
        pred = {
            "shift": dict(self.ref, joints_m=self.x + 1),
            "scale": dict(self.ref, joints_m=self.x * 3),
            "mirror": dict(self.ref, joints_m=self.x * [-1, 1, 1]),
            "flat": dict(self.ref, joints_m=self.x * 0),
            "none": {"ids": [], "joints_m": self.x[:0]},
        }
        result = evaluate(self.ref, pred, alignment="wrist")
        metrics = {
            name: row["metrics"]["mpjpe"] for name, row in result["methods"].items()
        }
        self.assertAlmostEqual(metrics["shift"]["mean_mm"], 0)
        self.assertGreater(metrics["scale"]["mean_mm"], 1)
        self.assertAlmostEqual(metrics["scale"]["pa"]["mean_mm"], 0)
        self.assertGreater(metrics["mirror"]["pa"]["mean_mm"], 1)
        self.assertEqual(metrics["flat"]["pa"]["n"], 0)
        self.assertEqual(metrics["none"]["paired"], {"n": 0})

    def test_mesh(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pred.npz"
            v = np.random.default_rng(3).normal(size=(3, 778, 3)) * 0.05
            save_predictions(path, self.ref["ids"], vertices_m=v, wrist_m=v[:, 0])
            a = _load(path)
            b = dict(a, vertices_m=v + 1, wrist_m=v[:, 0] + 1)
            r = evaluate(a, {"mesh": b}, alignment="wrist")
            self.assertAlmostEqual(
                r["methods"]["mesh"]["metrics"]["mpvpe"]["mean_mm"], 0
            )
            del a["wrist_m"]
            with self.assertRaises(ValueError):
                evaluate(a, {"mesh": b}, alignment="wrist")

    def test_invalid(self):
        for patch in [
            {"ids": ["a", "b", "z"]},
            {"ids": ["a", "a", "b"]},
            {"ids": [1, 2, 3]},
            {"joints_m": self.x[:, :20]},
            {"vertices_m": self.x},
        ]:
            with self.assertRaises(ValueError):
                evaluate(self.ref, {"bad": dict(self.ref, **patch)}, alignment="none")
        raw = {"sample_ids": ["a", "b", "a", "c"], "views": {"sync_id": [0, 1, 0, 2]}}
        route = {"input_rows": [[0, 2], [3]]}
        self.assertEqual(_output_ids(raw, route, 2), ["a", "c"])
        with self.assertRaises(ValueError):
            _output_ids(raw, {"input_rows": [[0, 1], [3]]}, 2)
        with self.assertRaises(ValueError):
            _output_ids(raw, None, 4)
