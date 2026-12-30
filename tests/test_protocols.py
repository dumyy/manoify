import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.population import CAMERAS, inventory
from benchmarks.protocols import pck_auc, write_dex_csv, write_hand_json


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "pred.json"
        self.j = np.arange(126).reshape(2, 21, 3) / 1000 + 0.1
        self.v = np.ones((2, 778, 3)) * 0.2

    def test_camera_formats(self):
        write_hand_json(self.path, "ho3d-v3", [8, 3], [3, 8], self.j, self.v)
        j, v = map(np.array, json.loads(self.path.read_bytes()))
        np.testing.assert_allclose(
            j[0, [0, 13, 1, 17]], self.j[1, [0, 1, 5, 8]] * [1, -1, -1]
        )
        np.testing.assert_allclose(v[1], self.v[0] * [1, -1, -1])
        write_hand_json(self.path, "freihand-v2", [8, 3], [3, 8], self.j, self.v)
        np.testing.assert_allclose(json.loads(self.path.read_bytes())[0], self.j[::-1])
        write_dex_csv(self.path, [10, 22], [22, 10], self.j)
        rows = np.loadtxt(self.path, delimiter=",")
        np.testing.assert_array_equal(rows[:, 0], [10, 22])
        np.testing.assert_allclose(rows[:, 1:], 1000 * self.j[::-1].reshape(2, -1))

    def test_invalid(self):
        for ids in ([7], [7, 7], [7, 9]):
            with self.assertRaises(ValueError):
                write_hand_json(self.path, "ho3d-v3", [7, 8], ids, self.j, self.v)
        with self.assertRaises(ValueError):
            write_hand_json(self.path, "ho3d-v3", [7, 8], [7, 8], self.j, -self.v)
        self.j[0, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            write_dex_csv(self.path, [3, 5], [3, 5], self.j)
        self.assertFalse(self.path.exists())

    def test_population_from_source(self):
        root = self.path.parent
        index = root / "train.txt"
        index.write_text("AB_1/0002\nAB_1/0001\n")
        for key in ["0001", "0002"]:
            for folder, suffix in [("rgb", "jpg"), ("meta", "pkl")]:
                path = root / "train" / "AB_1" / folder / f"{key}.{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
        self.assertEqual(
            inventory(root, "ho3d-v3", "train")["ids"], ["AB_1/0002", "AB_1/0001"]
        )
        index.write_text("AB_1/0001\nAB_1/0001\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            inventory(root, "ho3d-v3", "train")
        index.write_text("../0001\n")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            inventory(root, "ho3d-v3", "train")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            inventory(root, "freihand-v2", "evaluation")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            inventory(root, "freihand-v2", "eval")

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "DexYCB uses PyYAML")
    def test_dex_gaps(self):
        root = self.path.parent
        folder = root / "demo-subject-07"
        folder.mkdir()
        with self.assertRaisesRegex(ValueError, "Incomplete sequence"):
            inventory(root, "dexycb-s1", "val")
        for i in reversed(range(100)):
            seq = folder / f"{i:03}"
            seq.mkdir()
            (seq / "meta.yml").write_text(
                json.dumps(
                    {"num_frames": 1, "mano_sides": ["left"], "serials": CAMERAS}
                )
            )
            for cam in CAMERAS:
                (seq / cam).mkdir()
                (seq / cam / "color_000000.jpg").write_bytes(b"fixture")
                xyz = np.full((21, 3), -1 if cam == CAMERAS[0] else 1)
                np.savez(seq / cam / "labels_000000.npz", joint_3d=xyz)
        result = inventory(root, "dexycb-s1", "val")
        self.assertEqual((result["total"], result["expected"]), (800, 700))
        self.assertEqual(result["ids"][:8], [1, 2, 3, 4, 5, 6, 7, 9])

    def test_auc(self):
        self.assertAlmostEqual(pck_auc([0.0, 100.0]), 0.5)
        self.assertAlmostEqual(pck_auc([50.0]), 1 / 198)
        with self.assertRaises(ValueError):
            pck_auc([])
