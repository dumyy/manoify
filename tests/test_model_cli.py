"""Path registration and integrity checks require no network or licensed assets."""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from manoify import model_cli as cli
from manoify import resources
from manoify.predictors import model_path


class ModelSetup(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, {"MANOIFY_HOME": str(self.root)}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_use_and_forget_never_copy_or_delete_weights(self):
        model = self.root / "some folder" / "MANO_RIGHT.pkl"
        model.parent.mkdir()
        model.touch()
        cli.main(["use", "mano", str(model.parent)])
        self.assertEqual(resources.locate("mano"), model.parent.resolve())
        with self.assertRaisesRegex(ValueError, "LEFT"):
            cli.validate("mano", model.parent, side="left")
        cli.main(["forget", "mano"])
        self.assertIsNone(resources.locate("mano"))
        self.assertTrue(model.exists())

    def test_explicit_environment_overrides_saved_path(self):
        path = self.root / "hamer.torchscript"
        path.touch()
        cli.main(["use", "hamer", str(path)])
        self.assertEqual(model_path("hamer"), path.resolve())
        os.environ["MANOIFY_HAMER"] = str(self.root / "elsewhere")
        self.assertEqual(model_path("hamer"), (self.root / "elsewhere").resolve())
        with self.assertRaisesRegex(ValueError, "torchscript"):
            cli.validate("hamer", self.root / "paths.json")

    def test_invalid_config_and_empty_check(self):
        with self.assertRaises(SystemExit) as e:
            cli.main(["check"])
        self.assertEqual(e.exception.code, 1)
        (self.root / "paths.json").write_text('{"mano": "relative"}')
        with self.assertRaisesRegex(ValueError, "absolute"):
            resources.locate("mano")

    def test_install_is_pinned_and_reused(self):
        data = b"first"
        url = "https://example.org/model.task"
        spec = (url, hashlib.sha256(data).hexdigest(), len(data))
        with patch.dict(cli.DOWNLOADS, {"mediapipe": spec}), patch.object(cli, "urlopen") as get:
            for bad in (b"tiny", b"wrong", b"too long"):
                stream = io.BytesIO(bad)
                stream.geturl = lambda: url
                get.return_value = stream
                with self.assertRaises(ValueError):
                    cli.install("mediapipe")
                self.assertFalse((self.root / "downloads/model.task").exists())
            stream = io.BytesIO(data)
            stream.geturl = lambda: url
            get.return_value = stream
            cli.main(["install", "mediapipe"])
            path = cli.install("mediapipe")
            self.assertEqual(path, resources.locate("mediapipe"))
            self.assertEqual(get.call_count, 4)
            path.write_bytes(b"local file")
            with self.assertRaisesRegex(ValueError, "Move it aside"):
                cli.install("mediapipe")
            self.assertEqual(path.read_bytes(), b"local file")

    def test_invalid_onnx_archive(self):
        file = self.root / "model.zip"
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("dummy", b"bad")
        with self.assertRaisesRegex(ValueError, "end2end"):
            cli.validate("rtmpose", file)

    def test_official_members_and_matching_camera(self):
        file = self.root / "data.zip"
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("evaluation_K.json", json.dumps(list(range(3000))))
            for n in resources.PHOTOS:
                z.writestr(f"evaluation/rgb/{n:08d}.jpg", str(n))
        cli.main(["use", "freihand", str(file)])
        self.assertEqual(resources.photo_record(file, 768), (b"768", 768))
        with self.assertRaises(ValueError):
            resources.photo_record(file, 5)
