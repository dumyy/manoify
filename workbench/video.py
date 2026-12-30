"""Single-hand association and offline joint fitting for RGB video."""

import numpy as np
import torch

from manoify.solver import PALM, _frame, project


class HandTrack:
    """Match to the predicted center and scale. Missing observations stay missing."""

    def __init__(self, side="auto", roi=None):
        if side not in ("auto", "left", "right"):
            raise ValueError("未知手别")
        self.side = side
        self.seed = roi
        self.last = None
        self.velocity = np.zeros(2)
        self.missed = 0
        self.votes = {"left": 0.0, "right": 0.0}

    @staticmethod
    def geometry(roi, wh):
        x, y, w, h = np.array(roi) * [*wh, *wh]
        return np.array([x + w / 2, y + h / 2]), max(w, h, 1)

    def match(self, boxes, wh):
        choices = []
        for item in boxes:
            center, length = self.geometry(item["roi"], wh)
            score = item["score"]
            if self.side != "auto" and item["side"] != self.side:
                continue
            if self.last is None and self.seed is None:
                # Detector order already expresses its preferred first candidate.
                cost = len(choices)
            else:
                pos, size = (
                    self.last if self.last is not None else self.geometry(self.seed, wh)
                )
                predicted = pos + self.velocity * min(3, 1 + self.missed)
                dist = np.linalg.norm(center - predicted) / max(length, size)
                change = abs(np.log(length / size))
                if dist > min(1.45, 0.82 + 0.14 * self.missed) or change > 1.05:
                    continue
                mismatch = (
                    self.side == "auto"
                    and self.last is not None
                    and item["side"] != self.inferred
                )
                cost = dist + 0.3 * change + 0.35 * mismatch - 0.12 * score
                if mismatch and dist > 0.38:
                    continue
            choices.append((cost, item, center, length))
        if not choices:
            self.missed += 1
            return None
        _, item, center, length = min(choices, key=lambda x: x[0])
        if self.last is not None:
            self.velocity = 0.5 * self.velocity + 0.5 * (center - self.last[0]) / (
                1 + self.missed
            )
        self.last = (center, length)
        self.votes[item["side"]] += item["score"]
        self.missed = 0
        return item["roi"]

    @property
    def inferred(self):
        return self.side if self.side != "auto" else max(self.votes, key=self.votes.get)


def usable(points):
    palm = points[PALM]
    valid = palm[:, 2] > 0
    return (
        np.isfinite(points).all()
        and valid[0]
        and valid.sum() >= 4
        and np.ptp(palm[valid, :2], axis=0).max() > 2
    )


@torch.no_grad()
def continuous_seed(model, candidates, gaps, *, return_indices=False):
    """Choose between the two palm seeds jointly instead of switching at each tie."""
    cost, q, b, r, t = candidates
    n = len(gaps) + 1
    local = model(q, b) @ r.mT
    xyz = local + t[:, None]
    unary = (
        cost.masked_fill((xyz[..., 2] <= 0).any(1) | ~cost.isfinite(), torch.inf)
        .reshape(-1, n)
        .T.cpu()
        .numpy()
    )
    wrist = xyz[:, 0].reshape(-1, n, 3).transpose(0, 1)
    rel = (local - local[:, :1]).reshape(-1, n, 21, 3).transpose(0, 1)
    motion = (rel[:-1, :, None] - rel[1:, None, :]).norm(dim=-1).mean(-1)
    motion += 0.15 * (wrist[:-1, :, None] - wrist[1:, None, :]).norm(dim=-1)
    edge = (0.32 * motion).nan_to_num(1.0).cpu().numpy()
    best = unary[0]
    prev = []
    for i, gap in enumerate(gaps):
        link = best[:, None] + (edge[i] / gap if gap <= 2 else np.zeros_like(edge[i]))
        prev.append(link.argmin(0))
        best = link.min(0) + unary[i + 1]
    path = [best.argmin()]
    for link in reversed(prev):
        path.append(link[path[-1]])
    ix = torch.as_tensor(np.arange(n) + n * np.array(path[::-1]), device=q.device)
    seed = q[ix], b[ix], r[ix], t[ix]
    return (seed, ix) if return_indices else seed


def refine_sequence(
    model, points, camera, seed, indices, stride, temporal, update, steps=80
):
    """One optimizable beta vector per clip. Translation stays in the original camera."""
    gaps = np.diff(indices) / stride
    if (gaps <= 0).any():
        raise ValueError("视频帧号必须递增")
    q, b, r, t = seed
    n = len(q)
    K = torch.as_tensor(camera, dtype=q.dtype, device=q.device)
    xyw = torch.as_tensor(points, dtype=q.dtype, device=q.device)
    xy, w = xyw[:, :, :2], xyw[:, :, 2]
    radius = (
        ((xy[:, PALM] - xy[:, :1]).norm(dim=-1) * (w[:, PALM] > 0)).amax(1).clamp_min(2)
    )
    pose = q.detach().clone().requires_grad_()
    beta = b.detach().median(0).values[None].requires_grad_()
    axes = r.detach()[:, :2].clone().requires_grad_()
    ray = t[:, :2] / t[:, 2:]
    offset = torch.zeros_like(ray, requires_grad=True)
    depth = t[:, 2:].log().detach().requires_grad_()
    dt = torch.as_tensor(gaps, dtype=q.dtype, device=q.device)
    # No acceleration terms across a long detection outage.
    connected = (dt[1:] <= 2) & (dt[:-1] <= 2)
    opt = torch.optim.Adam([pose, beta, axes, offset, depth], lr=0.012)

    def forward():
        rot = _frame(axes)
        direction = ray + offset * radius[:, None] / K[:, :2]
        shift = torch.cat((direction, torch.ones_like(depth)), 1) * depth.exp()
        shape = beta.expand(n, -1)
        joints = model(pose, shape) @ rot.mT + shift[:, None]
        return rot, shift, shape, joints

    def smooth(path, scale):
        v = path.diff(dim=0) / dt[:, None, None]
        a = v.diff(dim=0) / scale
        return (((1 + a.square().sum(-1)).sqrt() - 1).mean(1) * connected).sum()

    for i in range(steps):
        if i % 20 == 0:
            update(
                69 + int(23 * i / steps),
                "共享手型"
                + (" · 时序联合优化" if temporal else "")
                + f" · {i}/{steps}",
            )
        opt.param_groups[0]["lr"] = 0.012 * (1 - 0.97 * i / steps)
        opt.zero_grad(set_to_none=True)
        _, _, shape, joints = forward()
        e = ((project(joints, K) - xy) / radius[:, None, None]).square().sum(-1)
        robust = 0.16 * ((e + 0.08**2).sqrt() - 0.08)
        loss = (
            ((robust * w).sum(1) / w.sum(1)).sum()
            + 0.00012 * pose.square().sum()
            + 0.0003 * shape.square().sum()
        )
        if temporal and n >= 3:
            loss = (
                loss
                + 0.006 * smooth(joints - joints[:, :1], 0.006)
                + 0.003 * smooth(joints[:, :1], 0.025)
            )
        loss.backward()
        opt.step()
        with torch.no_grad():
            depth.clamp_(min=-1.6)
    with torch.no_grad():
        rot, trans, shape, joints = forward()
        if not joints.isfinite().all() or (joints[..., 2] <= 0).any():
            raise ValueError("时序拟合失败，请检查手框或改用逐帧模式")
        return {
            "pose": pose.detach(),
            "shape": shape,
            "rotation": rot,
            "translation_m": trans,
        }
