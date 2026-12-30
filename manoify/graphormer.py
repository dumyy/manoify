"""Explicit FreiHAND evaluation preprocessing for Mesh Graphormer only."""

import numpy as np

# Frozen half-open xyxy crops from inverse-transform truncation in the
# reference evaluation environment. Matrix inversion near an integer varies
# across platforms. Preserve the measured sampling grids for 224 px crops.
_CROPS = {
    1.0: (22, 22, 201, 202),
    0.7: (49, 49, 175, 175),
    0.8: (39, 39, 184, 184),
    0.9: (31, 30, 193, 193),
    1.1: (12, 12, 211, 211),
}


def normalize(pixels):
    x = (
        pixels.astype(np.float32) / 255 - np.array([0.485, 0.456, 0.406], "f")
    ) / np.array([0.229, 0.224, 0.225], "f")
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def freihand_views(rgb, *, augmented):
    import cv2

    if rgb.dtype != np.uint8 or rgb.shape != (224, 224, 3):
        raise ValueError("Graphormer FreiHAND evaluation expects one 224x224 RGB crop")
    ok, jpg = cv2.imencode(".jpg", rgb[:, :, ::-1])
    if not ok:
        raise ValueError("JPEG encoding failed")
    im = cv2.imdecode(jpg, cv2.IMREAD_COLOR)[:, :, ::-1].astype(float)
    for x, y, u, v in _CROPS.values():
        w, h = u - x, v - y
        yield normalize(cv2.resize(im[y:v, x:u], (224, 224)))
        if not augmented:
            return
        pad = int((np.hypot(w, h) - h) / 2)
        padded = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        patch = padded[y : v + 2 * pad, x : u + 2 * pad]
        center = ((w - 1) / 2 + pad, (h - 1) / 2 + pad)
        for deg in range(10, 100, 10):
            for angle in (deg, -deg):
                rot = cv2.getRotationMatrix2D(center, angle, 1.0)
                view = cv2.warpAffine(patch, rot, (w + 2 * pad, h + 2 * pad))
                yield normalize(
                    cv2.resize(view[pad : pad + h, pad : pad + w], (224, 224))
                )


def fuse_views(vertices):
    """Align 95 views to the first prediction. The default contributes twice."""
    x = np.asarray(vertices, dtype=float)
    if x.shape != (95, 778, 3) or not np.isfinite(x).all():
        raise ValueError("Expected 95 finite hand meshes")
    a = x - x.mean(1, keepdims=True)
    ss = (a * a).sum((1, 2))
    if (ss < 1.0e-16).any():
        raise ValueError("Collapsed mesh during augmentation")
    u, s, v = np.linalg.svd(a.transpose(0, 2, 1) @ a[0])
    sign = np.sign(np.linalg.det(u @ v))
    u[:, :, 2] *= sign[:, None]
    s[:, 2] *= sign
    aligned = (a @ (u @ v)) * (s.sum(1) / ss)[:, None, None] + x[0].mean(0)
    return ((aligned.sum(0) + x[0]) / 96).astype("f")[None]
