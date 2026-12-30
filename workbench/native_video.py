"""Native MANO video. Only wrist-relative geometry is observable on this route."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from manoify.predictors import _load_inference_module, native_mano45, prepare_rgb
from manoify.solver import _frame

from . import devices, objects
from .grasp import intervals, separation_planes

NAMES = {
    "hamer": "HaMeR",
    "anyhand_hamer": "HaMeR · AnyHand",
    "wilor": "WiLoR",
    "anyhand_wilor": "WiLoR · AnyHand",
}
MODES = {
    "direct": "原生输出",
    "smooth": "三维时序",
    "temporal": "三维时序 + 共享手型",
    "physical": "三维时序 + 共享手型 + 防自穿插",
}


def configured():
    paths = {}
    for name in NAMES:
        value = os.getenv("MANOIFY_" + name.upper())
        if value and Path(value).is_file():
            paths[name] = Path(value)
    return paths


def prepare(name, bgr, box):
    # Use the original image directly. Handedness is decided over the whole track.
    return prepare_rgb(name.split("_")[-1], bgr[:, :, ::-1].copy(), box=box)


def decode_prediction(model, hand, root, beta):
    if model.side == "left":
        flip = np.diag([-1.0, 1.0, 1.0])
        hand, root = flip @ hand @ flip, flip @ root @ flip
    z = native_mano45(
        {"hand_pose": hand, "global_orient": root, "betas": beta}, model=model
    )
    return tuple(
        torch.as_tensor(z[k], device=model.layer.hand_mean.device, dtype=torch.float32)
        for k in ("pose", "shape", "rotation")
    )


class VideoPredictor:
    """Retain only the last track's rotations and shape for mode changes."""

    def __init__(self):
        self.key = None
        self.output = None
        self.device = None
        self.cache_hit = False

    @torch.no_grad()
    def predict(self, name, inputs, model, update):
        path = configured()[name]
        batch = np.stack(inputs)
        if model.side == "left":
            batch = batch[:, :, :, ::-1].copy()
        stat = path.stat()
        mode = devices.policy("VIDEO")
        key = (
            mode,
            name,
            path,
            stat.st_mtime_ns,
            stat.st_size,
            hashlib.sha256(batch).digest(),
        )
        self.cache_hit = key == self.key
        if not self.cache_hit:

            def forward(target):
                if target == "cpu":
                    torch.set_num_threads(min(os.cpu_count() or 2, 6))
                label = NAMES[name] + " · " + target.upper()
                update(25, "载入 " + label)
                net = _load_inference_module(name.split("_")[-1], path, target)
                outputs = []
                for i in range(0, len(batch), 4):
                    update(
                        26 + int(39 * i / len(batch)), f"{label} · {i + 1}/{len(batch)}"
                    )
                    out = net(torch.from_numpy(batch[i : i + 4]).to(target))
                    outputs.append(tuple(v.cpu().numpy() for v in out))
                return tuple(np.concatenate(v) for v in zip(*outputs, strict=True))

            threads = torch.get_num_threads()
            try:
                result, device = devices.infer(mode, forward)
            finally:
                torch.set_num_threads(threads)
            if len(result) != 3 or any(len(v) != len(batch) for v in result):
                raise ValueError("视频模型应逐帧输出手指旋转、全局旋转和手型")
            self.key, self.output, self.device = key, result, device
        else:
            update(65, "复用同一批原生预测")
        return decode_prediction(model, *self.output)


def anchors(model, b, v0, ids, stride, owner, prob, vis, implicit=False):
    # Pin distances only within contiguous stretches supported by multiple observations.
    j, v = model.geometry(b.new_zeros(1, 45), b[:1])
    pool = (
        (v[0, :, None] - j[0, None, 4::4])
        .norm(dim=-1)
        .topk(32, dim=0, largest=False)
        .indices.T.cpu()
        .numpy()
    )
    spans, hit = intervals(prob, vis, pool, owner, np.diff(ids) == stride)
    pins = np.full((len(ids), 5), -1, dtype=np.int64)
    locks = []
    for start, end in spans:
        p = prob[owner[start] : owner[end - 1] + 1, pool].mean(0)
        valid = p >= 0.5
        use = valid.any(1) & (hit[start:end].mean(0) >= 0.5)
        chosen = pool[np.arange(5), np.where(valid, p, -1).argmax(1)][use]
        if len(chosen) < 3:
            continue
        window = slice(start, end)
        path = v0[window][:, chosen]
        ref = (
            objects.reference(path)
            if implicit
            else torch.cdist(path, path).median(0).values
        )
        if ref is not None:
            pins[start:end, use] = chosen
            locks.append((window, chosen, ref))
    return pins, locks


def geometry(model, q, b, r):
    j, v = model.geometry(q, b)
    return (j @ r.mT) * 1000, (v @ r.mT) * 1000


def acceleration(j, links):
    valid = links[:-1] & links[1:]
    return j.diff(n=2, dim=0)[valid]


def solve(
    model, cross, seed, mode, ids, stride, update, contact=None, *, implicit=False
):
    """Optimize full 45D local pose and rotation. Lengths in this loss are mm."""
    if mode not in MODES:
        raise ValueError("无效的原生视频模式")
    q0, b0, r0 = seed
    if mode == "direct":
        return seed, None
    b = b0 if mode == "smooth" else b0.median(0, keepdim=True).values.expand_as(b0)
    j0, v0 = geometry(model, *seed)
    pins, locks = None, []
    if contact is not None:
        pins, locks = anchors(model, b, v0, ids, stride, *contact, implicit=implicit)
        if not locks:
            return seed, pins
    links = torch.as_tensor(np.diff(ids) == stride, device=q0.device)
    q = q0.clone().requires_grad_()
    axes = r0[:, :2].contiguous().clone().requires_grad_()
    opt = torch.optim.Adam([q, axes], lr=0.008)

    def robust(e, scale):
        return ((1 + (e / scale).square().sum(-1)).sqrt() - 1).mean(1).sum()

    for i in range(80):
        if i % 10 == 0:
            start = 46 if contact is not None else 66
            update(
                start + int((92 - start) * i / 80),
                f"{'抓握稳定' if locks else MODES[mode]} · {i}/80",
            )
        opt.param_groups[0]["lr"] = 0.008 * (1 - 0.97 * i / 80)
        opt.zero_grad(set_to_none=True)
        j, v = geometry(model, q, b, _frame(axes))
        loss = 100 * robust(j - j0, 10) + 60 * robust(acceleration(j, links), 6)
        loss += 20 * (q - q0).square().sum()
        if mode == "physical":
            if i % 10 == 0 or i == 75:
                planes = separation_planes(cross, v)
            if planes:
                rows, left, right, axis = planes
                dep = ((v[rows, left] - v[rows, right]) * axis).sum(1)
                loss += 0.7 * torch.relu(dep + 0.25).square().sum()
        for sl, chosen, ref in locks:
            path = v[sl][:, chosen]
            if implicit:
                loss += 0.6 * len(path) * objects.rigid_loss(path, ref)
                continue
            delta = torch.cdist(path, path) - ref
            loss += 2 * len(q) * ((delta.square() + 4).sqrt() - 2).mean()
        loss.backward()
        opt.step()
    return (q.detach(), b, _frame(axes.detach())), pins
