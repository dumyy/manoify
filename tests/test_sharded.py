import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import sharded
from benchmarks.mesh_metrics import similarity


class ShardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "manifest.json"
        self.plan = {
            "dataset": "demo",
            "protocol": "noisy joints",
            "unit": "image",
            "split": "synthetic",
            "expected": 4,
            "alignment": "none",
            "ids": list("abcd"),
            "methods": ["raw", "fit"],
            "parts": [],
        }
        self.x = np.random.default_rng(17).normal(size=(4, 21, 3))
        for i, keys in enumerate((list("a"), list("bcd"))):
            archives = {}
            for tag in ("reference", "raw", "fit"):
                ids = keys[:]
                data = self.x[i : i + len(keys)].copy()
                if tag == "raw":
                    data[:, :, 0] += (
                        np.array([1, 2, 3, 40])[i : i + len(keys), None] / 1000
                    )
                if tag == "fit":
                    if i == 0:
                        ids, data = [], data[:0]
                    else:
                        ids, data = ids[::-1], data[::-1]
                        data[0] = np.nan
                        data[1] = 0
                p = self.root / f"{i}-{tag}.npz"
                np.savez(p, ids=np.asarray(ids, dtype=str), joints_m=data)
                archives[tag] = {"path": p.name, "sha256": sharded.digest(p)}
            self.plan["parts"].append({"ids": keys, "archives": archives})

    def score(self):
        sharded.write(self.manifest, self.plan)
        path, hits = sharded.run(self.manifest, self.root / "scores")
        return json.loads(path.read_bytes())["methods"], hits

    def test_global_metrics_and_cache(self):
        rows, hits = self.score()
        self.assertEqual(hits, 0)
        raw = rows["raw"]["metrics"]["mpjpe"]
        self.assertAlmostEqual(raw["p90_mm"], 28.9)
        self.assertEqual(rows["fit"]["missing"], 1)
        fit = rows["fit"]["metrics"]["mpjpe"]
        self.assertEqual(
            (fit["invalid"], fit["n"], fit["pa"]["n"], fit["paired"]["n"]), (1, 2, 1, 2)
        )
        self.assertAlmostEqual(fit["paired"]["baseline_mm"], 2.5)
        self.assertEqual(self.score(), (rows, 2))
        self.plan["protocol"] = "altered"
        self.assertEqual(self.score()[1], 0)
        (self.root / "1-raw.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed archive"):
            self.score()

    def test_population(self):
        self.plan["parts"].pop()
        with self.assertRaisesRegex(ValueError, "Shard IDs"):
            self.score()
        self.plan["ids"][1] = "a"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.score()

    def test_track_separation(self):
        context = {"track": "zero-shot", "calibration": None, "additional_frames": 0}
        self.plan["fit_context"] = context
        self.score()
        context["calibration"] = "source-A-v1"
        with self.assertRaisesRegex(ValueError, "dataset-calibrated"):
            self.score()
        context["track"] = "dataset-calibrated"
        self.assertEqual(self.score()[1], 0)
        context["additional_frames"] = 12
        with self.assertRaisesRegex(ValueError, "subject-adapted"):
            self.score()
        context["track"] = "subject-adapted"
        self.assertEqual(self.score()[1], 0)

    def test_reflection(self):
        x = self.x[0]
        y = x * [-1, 1, 1] + 2
        aligned, flip = similarity(x, y)
        self.assertTrue(flip)
        np.testing.assert_allclose(aligned, y, atol=1e-7)
        with self.assertRaises(ValueError):
            similarity(x, np.zeros_like(x))
