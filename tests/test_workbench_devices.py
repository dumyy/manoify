"""Device selection and fallback without a CUDA runtime or model weights."""

import os
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import numpy as np
import torch

if not find_spec("cv2"):
    raise unittest.SkipTest("Install the workbench extra for device tests")

if find_spec("manoify.workbench"):
    from manoify.workbench import devices, engine, interaction
else:
    from workbench import devices, engine, interaction


class TestDevices(unittest.TestCase):
    def test_global_cpu_and_stage_policy(self):
        with patch.dict(
            os.environ, {"MANOIFY_DEVICE": "cpu", "MANOIFY_VIDEO_DEVICE": "cuda"}
        ):
            self.assertEqual(devices.policy("VIDEO"), "cpu")
            os.environ["MANOIFY_DEVICE"] = "auto"
            self.assertEqual(devices.policy("VIDEO"), "cuda")
            os.environ["MANOIFY_VIDEO_DEVICE"] = "bad"
            with self.assertRaisesRegex(ValueError, "MANOIFY_VIDEO_DEVICE"):
                devices.policy("VIDEO")

    def test_unavailable_cuda(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(devices.resolve("auto"), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                devices.resolve("cuda")

    @patch.object(devices, "resolve", return_value="cuda")
    def test_only_auto_and_only_allocation_failures(self, _):
        for error in (
            torch.cuda.OutOfMemoryError(),
            RuntimeError("CUDA out of memory."),
        ):
            forward = Mock(side_effect=[error, 42])
            with patch.object(torch.cuda, "empty_cache"):
                self.assertEqual(devices.infer("auto", forward), (42, "cpu"))
            self.assertEqual(
                [c.args[0] for c in forward.call_args_list], ["cuda", "cpu"]
            )
        for mode, error in (
            ("auto", "wrong input shape"),
            ("cuda", "CUDA out of memory"),
        ):
            forward = Mock(side_effect=RuntimeError(error))
            with self.assertRaisesRegex(RuntimeError, error):
                devices.infer(mode, forward)
            forward.assert_called_once_with("cuda")

    def test_cpu_onnx_provider_is_reported_even_on_gpu_host(self):
        net = Mock()
        net.get_providers.return_value = ["CPUExecutionProvider"]
        worker = engine.Engine()
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        with (
            patch.object(devices, "resolve", return_value="cuda"),
            patch.object(devices, "policy", return_value="auto") as policy,
            patch.object(engine, "_rtm_session", return_value=net),
            patch.object(engine, "simcc", return_value=np.zeros((1, 21, 3))),
        ):
            worker.detect(image, "right")
            self.assertEqual(worker.rtm_device, "cpu")
            policy.return_value = "cuda"
            with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider"):
                worker.detect(image, "right")

    def test_contact_retries_oom_once_and_reads_worker_device(self):
        attempts = []

        def child(cmd, **kwargs):
            attempts.append(cmd[cmd.index("--device") + 1])
            if len(attempts) == 1:
                return Mock(returncode=1, stderr=b"CUDA out of memory")
            out = cmd[-1]
            np.savez(
                out,
                source_frame_indices=[0],
                contact_prob=[1],
                hand_visibility_prob_10hz=[1],
            )
            out.with_suffix(".json").write_text('{"device":"cpu"}')
            return Mock(returncode=0)

        with (
            patch.object(devices, "policy", return_value="auto"),
            patch.object(interaction, "installation", return_value=["x"] * 4),
            patch.object(interaction.subprocess, "run", side_effect=child),
        ):
            self.assertEqual(interaction.predict(b"sample", ".mp4")["device"], "cpu")
        self.assertEqual(attempts, ["auto", "cpu"])
