"""Single-hand RGB inference. No model downloads or upstream training imports."""

import os
import zipfile
from pathlib import Path

import numpy as np
import torch

from .models import Mano

SHAPES = {
    "hamer": (256, 192),
    "wilor": (256, 192),
    "mobrecon": (128, 128),
    "graphormer": (224, 224),
    "a2j": (256, 256),
}
NATIVE = ("hamer", "wilor")
NAMES = ("rtmpose", *SHAPES)


def _numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _rotations(x, shape):
    x = _numpy(x).astype(np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite rotation matrices {shape}")
    if (np.linalg.det(x) <= 0).any() or not np.allclose(
        x @ x.swapaxes(-1, -2), np.eye(3), atol=1e-4, rtol=0
    ):
        raise ValueError("Expected proper rotation matrices")
    return x


def native_mano45(params, *, model, wrist_m=None):
    """Import absolute local rotations in the model's own handedness.

    Accept HaMeR/WiLoR pred_mano_params, already unmirrored. The default
    reference frame is wrist-relative. wrist_m specifies the target wrist,
    never a weak-perspective camera vector or a crop camera translation.
    """
    from scipy.spatial.transform import Rotation

    if (
        not isinstance(model, Mano)
        or model.pose_dim != 45
        or model.joint_convention != "mano"
    ):
        raise ValueError("Native conversion needs a native 45D Mano model")
    beta = _numpy(params["betas"])
    if (
        beta.ndim != 2
        or not len(beta)
        or beta.shape[1] != 10
        or not np.isfinite(beta).all()
    ):
        raise ValueError("Expected finite betas [B,10]")
    n = len(beta)
    local = _rotations(params["hand_pose"], (n, 15, 3, 3))
    global_r = _numpy(params["global_orient"])
    if global_r.shape == (n, 1, 3, 3):
        global_r = global_r[:, 0]
    global_r = _rotations(global_r, (n, 3, 3))
    wrist = np.zeros((n, 3)) if wrist_m is None else _numpy(wrist_m)
    if wrist.shape != (n, 3) or not np.isfinite(wrist).all():
        raise ValueError("Expected finite wrist_m [B,3]")
    rotvec = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(n, 45)
    offsets = rotvec - _numpy(model.layer.hand_mean).reshape(1, 45)
    return {
        "format": "manoify.mano45.v1",
        "side": model.side,
        "pose": offsets.tolist(),
        "shape": beta.tolist(),
        "rotation": global_r.tolist(),
        "translation_m": wrist.tolist(),
    }


def _crop(rgb, box, *, dtype=np.float32):
    im = np.asarray(rgb)
    if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 or not min(im.shape):
        raise ValueError("Expected a nonempty RGB uint8 [H,W,3] image")
    h, w = im.shape[:2]
    b = np.asarray([0, 0, w, h] if box is None else box, dtype=dtype)
    if b.shape != (4,) or not np.isfinite(b).all() or (b[2:] <= b[:2]).any():
        raise ValueError("Expected a finite xyxy box with positive area")
    if (b[:2] >= [w, h]).any() or (b[2:] <= 0).any():
        raise ValueError("Hand box outside image")
    return im, b


def _a2j_transform(box):
    # HO3D uses an expanded square. Keep float pixels through interpolation.
    import cv2

    center = (box[:2] + box[2:]) / 2
    axes = np.array([[0, 0], [0, 1], [1, 0]], dtype=np.float32)
    half = float(max(box[2:] - box[:2])) * 0.625
    src = center.astype("f") + axes * half
    dst = (axes + 1) * 128
    return cv2.getAffineTransform(src, dst), cv2.getAffineTransform(dst, src)


def _a2j_points(raw, inverse, camera, palm):
    """HO3D right hand, fingertips first per finger, wrist last. Output metres."""
    if not torch.is_tensor(raw) or raw.shape != (1, 21, 3) or not raw.isfinite().all():
        raise ValueError("Expected finite A2J+ coordinates [1,21,3]")
    order = [20, *np.arange(20).reshape(5, 4)[:, ::-1].ravel()]
    uvd = _numpy(raw)[0, order].astype(float)
    uv = uvd[:, :2] @ inverse[:, :2].T + inverse[:, 2]
    relative_z = (uvd[:, 2] - uvd[0, 2]) * (0.4 / 256)
    rays = np.column_stack(((uv - camera[2:]) / camera[:2], np.ones(21)))
    # Search for the wrist depth matching five neutral palm distances.
    a, b = [0, 0, 0, 0, 5], [5, 9, 13, 17, 17]
    lengths = np.linalg.norm(palm[a] - palm[b], axis=1)
    depths = np.linspace(0.1, 2.0, 1901)[:, None, None]
    offsets = rays * relative_z[:, None]
    bones = (rays[a] - rays[b]) * depths + (offsets[a] - offsets[b])
    costs = ((np.linalg.norm(bones, axis=2) - lengths) ** 2).sum(1)
    xyz = rays * depths[costs.argmin()] + offsets
    if not np.isfinite(xyz).all() or (xyz[:, 2] <= 0).any():
        raise ValueError("A2J+ estimated invalid joint depths")
    return xyz[None].astype("f")


def _square(im, b, size, width):
    import cv2

    center = (b[:2] + b[2:]) / 2
    axes = np.array([[0, 0], [0, 1], [1, 0]], np.float32)
    mat = cv2.getAffineTransform(
        (center + axes * (width / 2)).astype("f"), (1 + axes) * (size / 2)
    )
    return cv2.warpAffine(im, mat, (size, size))


def prepare_rgb(name, rgb, *, box=None, side="right"):
    """Network input as a float32 CHW array. box is in source pixels, xyxy."""
    import cv2

    im, b = _crop(rgb, box, dtype=float if name == "a2j" else np.float32)
    if side not in ("left", "right"):
        raise ValueError("Specify left or right")
    wh = b[2:] - b[:2]
    width = float(max(wh))
    if name == "a2j":
        if side != "right":
            raise ValueError("The HO3D A2J+ predictor requires a right hand")
        transform, _ = _a2j_transform(b)
        patch = cv2.warpAffine(im.astype("f"), transform, (256, 256))
        return np.ascontiguousarray(patch.transpose(2, 0, 1) / 255)
    if name in NATIVE:
        width = max(float(wh[0]) * 4 / 3, float(wh[1]))
        if width / 512 > 1.1:
            from scipy.ndimage import gaussian_filter

            sigma = (width / 512 - 1) / 2
            im = gaussian_filter(im.astype(float), (sigma, sigma, 0), mode="nearest")
        pixels = _square(im, b, 256, width)[:, 32:224]
    elif name == "mobrecon":
        # FreiHAND's central 130 px span maps to 0..127, inclusive.
        a = 127 / (width * 130 / 224)
        tx, ty = 63.5 - (b[:2] + b[2:]).astype(float) * a / 2
        pixels = cv2.warpAffine(im, np.array([[a, 0, tx], [0, a, ty]]), (128, 128))
    elif name == "graphormer":
        # Single pass. No dataset-specific JPEG round-trip or test augmentation.
        x, y = (b[:2] + b[2:]) / 2
        radius = width * 90 / 224
        x0, y0, x1, y1 = map(int, (x - radius, y - radius, x + radius, y + radius))
        h, w = im.shape[:2]
        if (
            x1 <= x0
            or y1 <= y0
            or x1 - x0 > 2 * w + 2 * h
            or min(x1, w) <= max(0, x0)
            or min(y1, h) <= max(0, y0)
        ):
            raise ValueError("Invalid graph crop")
        patch = im[max(0, y0) : min(y1, h), max(0, x0) : min(x1, w)].astype(float)
        patch = cv2.copyMakeBorder(
            patch,
            max(0, -y0),
            max(0, y1 - h),
            max(0, -x0),
            max(0, x1 - w),
            cv2.BORDER_CONSTANT,
        )
        pixels = cv2.resize(patch, (224, 224))
    elif name == "rtmpose":
        pixels = _square(im, b, 256, width)
    else:
        raise ValueError(f"Unknown predictor {name!r}")
    if side == "left":
        pixels = pixels[:, ::-1]
    if name == "mobrecon":
        x = pixels.astype("f") / 255 * 2 - 1
    elif name == "graphormer":
        x = (
            pixels.astype("f") / 255 - np.array([0.485, 0.456, 0.406], "f")
        ) / np.array([0.229, 0.224, 0.225], "f")
    else:
        x = (pixels.astype("f").astype(float) - [123.675, 116.28, 103.53]) / [
            58.395,
            57.12,
            57.375,
        ]
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def model_path(name):
    if name not in NAMES:
        raise ValueError(f"Unknown predictor {name!r}. Choose from {NAMES}")
    value = os.getenv("RTM_HAND" if name == "rtmpose" else "MANOIFY_" + name.upper())
    return Path(value) if value else None


def _rtm_session(path, *, cuda=False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            (entry,) = [k for k in z.namelist() if Path(k).name == "end2end.onnx"]
            source = z.read(entry)
    else:
        source = str(path)
    providers = ["CPUExecutionProvider"]
    if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(source, opts, providers=providers)


def simcc(session, x):
    u, v = session.run(None, {session.get_inputs()[0].name: x})
    if any(
        t.ndim != 3 or t.shape[:2] != (len(x), 21) or not np.isfinite(t).all()
        for t in (u, v)
    ):
        raise ValueError("Expected two finite SimCC outputs [B,21,N]")
    return np.stack(
        (
            u.argmax(-1) / u.shape[2],
            v.argmax(-1) / v.shape[2],
            np.minimum(u.max(-1), v.max(-1)).clip(0, 1),
        ),
        -1,
    ).astype("f")


class Predictor:
    """A loaded, offline predictor. Input is one RGB image with an optional ROI."""

    def __init__(self, name, net, device, model):
        self.name, self.net, self.device, self.model = name, net, device, model
        if name == "a2j":
            ref = model.layer.v_template
            with torch.no_grad():
                self.palm = _numpy(
                    model(
                        ref.new_zeros(1, model.pose_dim),
                        ref.new_zeros(1, model.shape_dim),
                    )
                )[0]

    @torch.no_grad()
    def __call__(self, rgb, *, box=None, side=None, camera=None, profile=None):
        name = self.name
        side = side or (self.model.side if self.model is not None else "right")
        if self.model is not None and side != self.model.side:
            raise ValueError("Predictor and MANO hand side disagree")
        im, b = _crop(rgb, box, dtype=float if name == "a2j" else np.float32)
        if profile is not None:
            if (
                name != "graphormer"
                or side != "right"
                or box is not None
                or profile not in ("freihand", "freihand-tta")
            ):
                raise ValueError(
                    "FreiHAND profiles require a pre-cropped right-hand Graphormer image"
                )
            from .graphormer import freihand_views, fuse_views

            use_tta = profile == "freihand-tta"
            views = freihand_views(im, augmented=use_tta)
            v = torch.cat(
                [
                    self.net(torch.from_numpy(a[None]).to(self.device)).cpu()
                    for a in views
                ]
            )
            if not v.isfinite().all() or v.shape != (95 if use_tta else 1, 778, 3):
                raise ValueError("Invalid Graphormer prediction")
            mesh = torch.from_numpy(fuse_views(v.numpy())) if use_tta else v
            return {"mano_vertices": mesh, "unit": "m", "side": side}
        if name in NATIVE and side != "right":
            raise ValueError(
                "Native predictors require a right hand. Use RTMPose for left hands."
            )
        x = prepare_rgb(name, im, box=b, side=side)[None]
        if name in ("rtmpose", "a2j"):
            k = np.asarray(camera, dtype=float if name == "a2j" else "f")
            if k.shape != (4,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
                raise ValueError("Provide [fx,fy,cx,cy] in source pixels")
        if name == "rtmpose":
            pts = simcc(self.net, x)
            if side == "left":
                pts[..., 0] = 255 / 256 - pts[..., 0]
            pts[..., :2] = (pts[..., :2] - 0.5) * max(b[2:] - b[:2]) + (
                b[:2] + b[2:]
            ) / 2
            return {"points": pts, "side": side, "camera": k[None]}
        raw = self.net(torch.from_numpy(x).to(self.device))
        if name == "a2j":
            _, inverse = _a2j_transform(b)
            joints = _a2j_points(raw, inverse, k, self.palm)
            return {"joints_3d": joints, "unit": "m", "side": side}
        if name in NATIVE:
            hand, root, betas = raw
            return native_mano45(
                {"hand_pose": hand, "global_orient": root, "betas": betas},
                model=self.model,
            )
        if (
            not torch.is_tensor(raw)
            or raw.shape != (1, 778, 3)
            or not raw.isfinite().all()
        ):
            raise ValueError("Expected finite registered vertices [1,778,3] in metres")
        if side == "left":
            raw = raw * raw.new_tensor([-1, 1, 1])
        return {"mano_vertices": raw.detach(), "unit": "m", "side": side}


def _move_device_literals(net, source, target):
    # map_location moves tensor storage but not traced torch.zeros(..., device=...).
    for sub in net.modules():
        # A reused module (e.g. A2J pyramid encoding) also has forward1, forward2, ...
        for method in sub._c._method_names():
            for node in sub._c._get_method(method).graph.nodes():
                if (
                    node.kind() == "prim::Constant"
                    and str(node.output().type()) == "Device"
                    and str(node.output().toIValue()).split(":")[0] == source
                ):
                    node.s_("value", str(target))


def load_predictor(name, *, weights=None, model=None, device="cpu"):
    """Load a trusted local inference export, or the RTMPose Hand5 ONNX model."""
    path = model_path(name) if weights is None else Path(weights)
    if name not in NAMES:
        raise ValueError(f"Unknown predictor {name!r}")
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Provide local {name} weights")
    if name == "a2j" and (
        not isinstance(model, Mano)
        or model.side != "right"
        or model.joint_convention != "mano"
    ):
        raise ValueError("A2J+ depth estimation needs a native right-hand Mano model")
    if name in NATIVE and (
        not isinstance(model, Mano)
        or model.side != "right"
        or model.pose_dim != 45
        or model.joint_convention != "mano"
    ):
        raise ValueError("Pass a native right-hand 45D Mano model")
    if name == "rtmpose":
        if torch.device(device).type != "cpu":
            raise ValueError("RTMPose uses the CPU ONNX provider")
        net = _rtm_session(path)
    else:
        net = _load_inference_module(name, path, device)
    return Predictor(name, net, device, model)


def _load_inference_module(name, path, device):
    """Load the same trusted, tagged graph for single images and video batches."""
    if path.suffix.lower() in (".pt", ".pth", ".ckpt", ".bin"):
        raise ValueError("Export a trusted .torchscript inference module first")
    metadata = {"predictor.txt": ""}
    net = torch.jit.load(str(path), map_location=device, _extra_files=metadata).eval()
    if metadata["predictor.txt"] and metadata["predictor.txt"] != name.encode():
        raise ValueError("The inference export belongs to a different predictor")
    if torch.device(device).type == "cuda":
        _move_device_literals(net, "cpu", device)
    return net
