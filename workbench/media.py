"""Decode local uploads. Every video consumer owns one capture for one scope."""

import base64
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np


def jpeg(im):
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError("无法生成预览")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


@contextmanager
def open_video(raw, name):
    suffix = Path(name).suffix.lower()
    if suffix not in (".mov", ".webm", ".mp4"):
        raise ValueError("支持 MP4、WebM 和 MOV 视频")
    with tempfile.TemporaryDirectory(prefix="manoify-") as folder:
        path = Path(folder) / ("input" + suffix)
        path.write_bytes(raw)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("无法解码视频，请检查视频编码")
            yield cap
        finally:
            cap.release()


def video_preview(raw, name):
    with open_video(raw, name) as cap:
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, im = cap.read()
        if not ok:
            raise ValueError("无法读取首帧")
        if max(im.shape[:2]) > 960:
            scale = 960 / max(im.shape[:2])
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return {
            "image": jpeg(im),
            "count": int(count) if np.isfinite(count) and count > 0 else 0,
        }
