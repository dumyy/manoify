"""Portable annotation fields and the lifetime of uploaded video files."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

if find_spec("manoify.workbench"):
    from manoify.workbench import annotations
else:
    from workbench import annotations


class AnnotationTests(unittest.TestCase):
    def test_sparse_video_roundtrip(self):
        frame = {
            "points": [[1, 2, 0.5]] * 21,
            "camera": [400, 400, 112, 112],
            "mapping": {
                "source_wh": [640, 480],
                "source_to_crop": [[1, 0, 0], [0, 1, 0]],
            },
            "pose": [0] * 45,
            "rotation": np.eye(3).tolist(),
            "shape": [0] * 10,
            "translation_m": [0, 0, 1],
            "j": [[0, 0, 1]] * 21,
            "v": [[0, 0, 1]] * 778,
            "mean": 0,
            "crossing": 0,
        }
        data = {
            "kind": "2d",
            "name": "clip.mp4",
            "side": "left",
            "fps": 30,
            "calibrated": True,
            "frames": [dict(frame, index=i) for i in (0, 4)],
            "faces": [[0, 1, 2]],
            "sequence": {"mode": "temporal", "stride": 2},
            "devices": {"MANO": "cuda"},
        }
        for ext in ("json", "npz"):
            with self.subTest(ext=ext):
                raw = annotations.export(data, ext, 0)
                saved = annotations.read_data(raw, "." + ext)
                self.assertEqual(saved["frame_ids"], [0, 4])
                self.assertEqual(saved["video_stride"], 2)
                self.assertEqual(saved["coordinate_frame"], "camera")
                self.assertNotIn("devices", saved)
                side, kind, x, camera = annotations.observations(
                    saved, {"side": "right"}
                )
                self.assertEqual((side, kind), ("left", "2d"))
                np.testing.assert_array_equal(x[1], frame["points"])
                np.testing.assert_array_equal(camera[1], frame["camera"])
        mesh = annotations.export(data, "obj", 1)
        self.assertTrue(mesh.endswith(b"f 1 2 3\n"))
        self.assertEqual(len(annotations.read_data(mesh, ".obj")["mano_vertices"]), 778)

    @unittest.skipUnless(find_spec("cv2"), "OpenCV required")
    def test_video_cleanup_on_open_and_consumer_errors(self):
        if find_spec("manoify.workbench"):
            from manoify.workbench import media
        else:
            from workbench import media

        for opened in (True, False):
            cap = Mock()
            cap.isOpened.return_value = opened
            with patch.object(media.cv2, "VideoCapture", return_value=cap) as reader:
                with (
                    self.assertRaises(ValueError),
                    media.open_video(b"clip", "hand.mp4"),
                ):
                    self.assertTrue(opened)
                    self.assertEqual(
                        Path(reader.call_args.args[0]).read_bytes(), b"clip"
                    )
                    raise ValueError("interrupted")
                cap.release.assert_called_once_with()
                self.assertFalse(Path(reader.call_args.args[0]).exists())
