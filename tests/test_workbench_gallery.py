"""The optional local examples should never be required for ordinary fitting."""

import tempfile
import unittest
import numpy as np
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if not find_spec("cv2"):
    raise unittest.SkipTest("Install the workbench extra for gallery tests")

if find_spec("manoify.workbench"):
    from manoify.workbench import server
else:
    from workbench import server


class GalleryTests(unittest.TestCase):
    def test_legacy_photo_intrinsics_follow_resize(self):
        if find_spec("manoify.workbench"):
            from manoify.workbench import engine
        else:
            from workbench import engine
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "000768.npz"
            K = np.array([[420, 0, 112], [0, 420, 112], [0, 0, 1]])
            np.savez(path, K=K[None], ids=["00000768"], sample=np.zeros((256, 256, 3)))
            with patch.object(engine, "FREIHAND", None), patch.object(
                engine, "sample_path", return_value=path
            ):
                _, camera, key = engine.sample(1)
                self.assertEqual(key, "00000768")
                np.testing.assert_allclose(camera, [480, 480, 128, 128])
        with self.assertRaises(ValueError):
            engine.sample(-1)

    def test_discover_only_complete_known_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "grasps"
            with patch.object(server, "GRASPS", root):
                self.assertEqual(server.grasp_gallery(), [])
                root.mkdir()
                for name in ("tuna.npz", "other.npz", "other.jpg", "drill.jpg"):
                    (root / name).touch()
                self.assertEqual(server.grasp_gallery(), [])
                (root / "tuna.jpg").write_bytes(b"example")
                self.assertEqual(server.grasp_gallery(), [])
                np.savez(root / "tuna.npz", side="right")
                np.savez(root / "drill.npz", side="left")
                self.assertEqual(
                    [(x["key"], x["side"]) for x in server.grasp_gallery()],
                    [("drill", "left"), ("tuna", "right")],
                )

    def test_sample_key_is_not_a_path(self):
        for key in ("../drill", "other", "drill.npz"):
            with self.assertRaises(ValueError):
                server.replay_grasp(key)
            with self.assertRaises(ValueError):
                server.grasp_inputs(key)

    def test_refit_requires_matching_video_and_object(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (
                patch.object(server, "GRASPS", root),
                patch.object(server, "VIDEO_SAMPLE", root / "missing.mp4"),
            ):
                (root / "clamp.mp4").write_bytes(b"left")
                self.assertFalse(server.match_grasp(b"left"))
                (root / "clamp.object.npz").touch()
                self.assertEqual(server.match_grasp(b"left"), "clamp")
                self.assertFalse(server.match_grasp(b"xxxx"))
