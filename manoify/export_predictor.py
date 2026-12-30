"""One-time export in the upstream environment. Only export trusted, licensed models."""

from pathlib import Path

import torch

from .predictors import NATIVE, SHAPES, _move_device_literals


class _Inference(torch.nn.Module):
    def __init__(self, name, network, template, sampler, wrist_regressor):
        super().__init__()
        self.name = name
        if name == "hamer":
            self.body = network.backbone
            self.head = network.mano_head
        elif name == "wilor":
            self.body = network.backbone
            self.hand = network.mano
            self.refine = network.refine_net
            self.focal = float(network.cfg.EXTRA.FOCAL_LENGTH)
        else:
            self.network = network
            if name == "graphormer":
                self.template = template
                self.sampler = sampler
                if template is None or sampler is None or wrist_regressor is None:
                    raise ValueError(
                        "Provide the hand template, sampler and wrist regressor"
                    )
                self.register_buffer(
                    "wrist",
                    torch.as_tensor(wrist_regressor, dtype=torch.float32).reshape(
                        1, 778
                    ),
                )

    def forward(self, image):
        if self.name == "a2j":
            # The HO3D test forward requires placeholders even in inference mode.
            valid = image.new_zeros(1, 42)
            valid[:, :21] = 1
            out = self.network(
                {"img": image, "mask": image.new_zeros(1, 1, 256, 256).bool()},
                {"joint_coord": image.new_zeros(1, 42, 3)},
                {"joint_valid": valid},
                mode="test",
            )
            return out["joint_coord"][:, :21]
        if self.name == "mobrecon":
            return self.network(image)["mesh_pred"] * 0.2
        if self.name == "graphormer":
            vertices = self.network(image, self.template, self.sampler)[3]
            return vertices - self.wrist @ vertices
        n = image.shape[0]
        if self.name == "hamer":
            params = self.head(self.body(image))[0]
        else:
            seed, cam, features, grid = self.body(image)
            coarse = self.hand(
                hand_pose=seed["hand_pose"].reshape(n, 15, 3, 3),
                global_orient=seed["global_orient"].reshape(n, 1, 3, 3),
                betas=seed["betas"].reshape(n, 10),
                pose2rot=False,
            ).vertices
            params, _ = self.refine(
                grid, coarse, cam, features, image.new_full((n, 2), self.focal)
            )
        return (
            params["hand_pose"].reshape(n, 15, 3, 3),
            params["global_orient"].reshape(n, 3, 3),
            params["betas"].reshape(n, 10),
        )


@torch.no_grad()
def export_predictor(
    name, network, output, *, template=None, sampler=None, wrist_regressor=None
):
    """Trace the inference subset of a loaded upstream model. Use a disposable eval copy.

    Produce a batch-one CPU file and check it on a second input before saving.
    Custom operators in upstream networks must be replaced by traceable PyTorch
    equivalents in the loader. Exported graphs can embed licensed model data.
    """
    if name not in SHAPES:
        raise ValueError(f"Expected one of {tuple(SHAPES)}")
    path = Path(output)
    if path.suffix != ".torchscript" or path.exists():
        raise ValueError("Choose a new .torchscript output file")
    block = _Inference(name, network, template, sampler, wrist_regressor).eval()
    if name == "a2j":
        # Match CPU deployment for tracing and the second-input numerical check.
        block.cpu()
    device = next(block.parameters(), torch.empty(0)).device
    block.to(device)
    shape = (1, 3, *SHAPES[name])
    x = torch.linspace(-2, 2, steps=3 * shape[2] * shape[3], device=device).reshape(
        shape
    )
    traced = torch.jit.trace(block, x, check_trace=False)
    probe = x.flip(-2)
    expected = block(probe)
    # Legacy graph networks sometimes construct CUDA tensors in forward().
    # map_location moves storage only. Retarget explicit device literals as well.
    if device.type != "cpu":
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_file = Path(tmp) / "trace.pt"
            torch.jit.save(traced, str(tmp_file))
            traced = torch.jit.load(str(tmp_file), map_location="cpu")
        _move_device_literals(traced, "cuda", "cpu")
    actual = traced(probe.cpu())
    if name in NATIVE:
        if [tuple(t.shape) for t in actual] != [(1, 15, 3, 3), (1, 3, 3), (1, 10)]:
            raise ValueError("Unexpected native parameter shapes")
        expected = tuple(t.cpu() for t in expected)
    else:
        n = 21 if name == "a2j" else 778
        if actual.shape != (1, n, 3) or not actual.isfinite().all():
            raise ValueError(f"Expected finite [1,{n},3] coordinates")
        expected = expected.cpu()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(path), _extra_files={"predictor.txt": name})
    return path
