"""Image-only hand proposals. Boxes and sides are in the original, unmirrored image."""

import atexit
from importlib.util import find_spec

import cv2
import numpy as np
import torch

from . import devices
from .paths import MP, YOLO


def proposal(box, shape, side, score, margin):
    h, w = shape[:2]
    lo, hi = np.reshape(box, (2, 2))
    pad = (hi - lo) * ((margin - 1) / 2)
    a = np.clip((lo - pad) / [w, h], 0, 1)
    b = np.clip((hi + pad) / [w, h], 0, 1)
    if not np.all((b - a) > 0.001):
        return None
    return {
        "roi": [*a.tolist(), *(b - a).tolist()],
        "side": side,
        "score": float(score),
    }


class HandDetector:
    def __init__(self):
        self.mp_model = None
        self.yolo = None
        self.yolo_device = None
        self.device = None

    @staticmethod
    def available():
        return [
            key
            for key, p in (("mediapipe", MP), ("wilor", YOLO))
            if p.is_file()
            and (key != "mediapipe" or find_spec("mediapipe") is not None)
        ]

    def landmarks(self, im):
        if self.mp_model is None:
            import mediapipe as mp

            v = mp.tasks.vision
            self.mp_model = v.HandLandmarker.create_from_options(
                v.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(MP)),
                    num_hands=4,
                )
            )
            atexit.register(self.mp_model.close)
            self.mp = mp
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        r = self.mp_model.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        )
        for landmarks, categories in zip(r.hand_landmarks, r.handedness, strict=True):
            points = np.array([[p.x, p.y] for p in landmarks]) * [
                im.shape[1],
                im.shape[0],
            ]
            side = categories[0].category_name.lower()
            box = proposal(
                [points.min(0), points.max(0)], im.shape, side, categories[0].score, 1.5
            )
            if box:
                yield box, points

    @torch.inference_mode()
    def wilor(self, im):
        h, w = im.shape[:2]
        scale = 640 / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[y : y + nh, x : x + nw] = cv2.resize(im, (nw, nh))[:, :, ::-1]
        src = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float() / 255

        def forward(target):
            if self.yolo is None or self.yolo_device != target:
                self.yolo = None
                self.yolo = torch.jit.load(str(YOLO), map_location=target).eval()
                self.yolo_device = target
            return self.yolo(src.to(target))[0].T.cpu().numpy()

        raw, self.device = devices.infer(devices.policy("DETECT"), forward)
        rows = raw[raw[:, 4:].max(1) > 0.2]
        if not len(rows):
            return []
        xywh = rows[:, :4].copy()
        xywh[:, :2] -= xywh[:, 2:] / 2
        scores = rows[:, 4:].max(1)
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.2, 0.55)
        boxes = []
        for i in keep:
            a = (xywh[i, :2] - [x, y]) / scale
            b = a + xywh[i, 2:] / scale
            side = ("left", "right")[int(rows[i, 4:].argmax())]
            box = proposal([a, b], im.shape, side, scores[i], 1.25)
            if box:
                boxes.append(box)
        return boxes

    def detect(self, im, method):
        if method not in self.available():
            raise ValueError("未配置检测模型")
        if method == "wilor":
            return self.wilor(im)
        # MediaPipe reports handedness certainty, not detection confidence.
        self.device = "cpu"
        return sorted(
            (b for b, _ in self.landmarks(im)),
            key=lambda b: b["roi"][2] * b["roi"][3],
            reverse=True,
        )
