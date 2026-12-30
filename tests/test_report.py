import unittest

import numpy as np

from benchmarks.measure import ids_for
from benchmarks.report import report


class ReportTests(unittest.TestCase):
    def test_alignment_and_units(self):
        r = report()
        self.assertAlmostEqual(r["paired"]["mesh"]["after"], 5.972347, places=6)
        self.assertEqual(r["paired"]["mesh"]["worse_gt_1"], 0)
        self.assertEqual(r["alignment"]["mesh_reflections_allowed"]["worse_gt_1"], 1)
        self.assertEqual(r["paired"]["wilor_2d"]["worse_gt_1"], 23)
        self.assertEqual(r["alignment"]["joint_wins_pa"], 1567)
        self.assertAlmostEqual(r["dexycb"]["smooth"]["j"], 6.711937, places=6)
        self.assertAlmostEqual(r["dexycb"]["smooth"]["v"], 6.520631, places=6)
        self.assertEqual(r["dexycb"]["fallback"], 289)

    def test_pairing(self):
        with self.assertRaises(ValueError):
            ids_for({"ids": np.array(["a", "a"])})
        with self.assertRaises(ValueError):
            ids_for({"ids": np.array(["b", "a"])}, np.array(["a", "b"]))
