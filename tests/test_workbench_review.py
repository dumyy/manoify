"""Review sampling and rotation tests without licensed MANO assets."""

import unittest
from importlib.util import find_spec

import numpy as np

try:
    from scipy.spatial.transform import Rotation

    if find_spec("manoify.workbench"):
        from manoify.workbench.review import (
            compose,
            interpolate_mano,
            source_parameters,
            timeline_plan,
        )
    else:
        from workbench.review import compose, interpolate_mano, source_parameters, timeline_plan
except ModuleNotFoundError as exc:
    if exc.name not in {"scipy", "cv2"}:
        raise
    Rotation = None


@unittest.skipIf(Rotation is None, "requires the local video workbench")
class ReviewTests(unittest.TestCase):
    def test_english_missing_frame(self):
        from unittest.mock import patch
        from PIL import ImageDraw

        with patch.object(ImageDraw.ImageDraw, "text") as draw:
            compose(np.zeros((10, 10, 3), np.uint8), [], [], False,
                    {"states": ["miss"], "seconds": [0]}, 0, None, None, lang="en")
        labels = " ".join(call.args[1] for call in draw.call_args_list)
        self.assertIn("No mesh for this frame", labels)
        self.assertIn("Source frame", labels)
        self.assertNotRegex(labels, "[一-鿿]")

    def test_timeline(self):
        time = {
            "states": ["miss", "fit", "skip", "fit", "miss", "invalid", "fit", "skip"],
            "seconds": [0, 0.1, 0.11, 0.14, 0.18, 0.21, 0.27, 0.31],
        }
        plan = timeline_plan(time, 1, True)
        self.assertAlmostEqual(plan[2][2], 0.25)
        self.assertEqual(plan[1], (0, 0, 0))
        self.assertEqual(plan[6], (2, 2, 0))
        self.assertIsNone(plan[0])
        self.assertEqual(plan[4:6], [(1, 1, 0)] * 2)
        self.assertEqual(plan[7], (2, 2, 0))
        held = timeline_plan(time, 1, False)
        self.assertEqual(
            held, [None] + [(0, 0, 0)] * 2 + [(1, 1, 0)] * 3 + [(2, 2, 0)] * 2
        )
        self.assertEqual(
            timeline_plan({"states": ["miss"], "seconds": [0]}, 1, False), [None]
        )
        sparse = {
            "states": ["fit", "skip", "miss", "skip", "fit"],
            "seconds": list(range(5)),
        }
        self.assertEqual(timeline_plan(sparse, 2, True)[2], (0, 1, 0.5))

    def test_hold_from_zero_and_tail_never_use_a_future_pose(self):
        timeline = {
            "states": ["fit", "skip", "invalid", "skip", "fit", "miss"],
            "seconds": [0, 0.04, 0.08, 0.12, 0.16, 0.20],
        }
        held = timeline_plan(timeline, 2, False)
        self.assertEqual(held, [(0, 0, 0)] * 4 + [(1, 1, 0)] * 2)
        smooth = timeline_plan(timeline, 2, True)
        self.assertEqual(smooth[2], (0, 1, 0.5))
        self.assertEqual(smooth[-1], held[-1])
        self.assertEqual(timeline["states"][2], "invalid")

    def test_shortest_arc_with_nonzero_mano_mean(self):
        mean = np.zeros(45)
        mean[2] = 0.2
        q = np.zeros((2, 45))
        q[:, 2] = np.deg2rad([179, -179]) - mean[2]
        r = Rotation.from_euler("x", [[179], [-179]], degrees=True).as_matrix()
        t = np.array([[0.0, 0.0, 0.3], [1.0, 0.5, 0.7]])
        b = np.ones((2, 10))
        pose, shape, rot, trans = interpolate_mano(
            (q, b, r, t), [(0, 0, 0), (0, 1, 0.5), (1, 1, 0)], mean
        )
        np.testing.assert_array_equal(pose[[0, 2]], q)
        np.testing.assert_array_equal(rot[[0, 2]], r)
        np.testing.assert_allclose(trans[1], t.mean(0))
        np.testing.assert_array_equal(shape, np.ones((3, 10)))
        np.testing.assert_allclose(rot[1], np.diag([1, -1, -1]), atol=1e-10)
        self.assertAlmostEqual(abs(pose[1, 2] + mean[2]), np.pi)

    def test_source_camera(self):
        frame = {
            "camera": [500, 510, 120, 70],
            "mapping": {
                "source_to_crop": [[0.5, 0, -40], [0, 0.5, -50]],
                "crop_pixels": 160,
            },
        }
        k, box = source_parameters(frame)
        np.testing.assert_allclose(k, [1000, 1020, 320, 240])
        np.testing.assert_allclose(box, [240, 260, 160])
