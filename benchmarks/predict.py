"""Run two RGB predictors on a fixed subset. No reference labels are loaded."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort


def rtm_model(path):
    with ZipFile(path) as z:
        binary = z.read(next(n for n in z.namelist() if n.endswith("end2end.onnx")))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        binary, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    assert session.get_inputs()[0].shape[1:] == [3, 256, 256]
    return session


def rtm(session, rgb):
    # FreiHAND supplies square, hand-centred crops. No detection box from labels.
    x = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    x = (x.astype(np.float32) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    px, py = session.run(None, {"input": x.transpose(2, 0, 1)[None].astype(np.float32)})
    xy = np.stack([px[0].argmax(-1), py[0].argmax(-1)], axis=1) * 224 / 512
    score = np.minimum(px[0].max(-1), py[0].max(-1))
    return xy.tolist(), score.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "task", "rtm", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--split", choices=["pilot", "test"], required=True)
    a = p.parse_args()
    ids = (
        list(range(32))
        if a.split == "pilot"
        else np.linspace(32, 3959, 256, dtype=int).tolist()
    )
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(a.task.resolve())),
        num_hands=1,
    )
    net = rtm_model(a.rtm)
    rows = []
    with (
        ZipFile(a.archive) as z,
        vision.HandLandmarker.create_from_options(options) as model,
    ):
        intrinsics = json.loads(z.read("evaluation_K.json"))
        for i in ids:
            raw = z.read(f"evaluation/rgb/{i:08d}.jpg")
            rgb = cv2.cvtColor(
                cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            assert rgb.shape == (224, 224, 3)
            sample = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t = time.perf_counter()
            pred = model.detect(sample)
            u = time.perf_counter()
            xy, score = rtm(net, rgb)
            v = time.perf_counter()
            k = intrinsics[i]
            row = {
                "id": i,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "camera": [k[0][0], k[1][1], k[0][2], k[1][2]],
                "rtm": xy,
                "score": score,
                "ms": [(u - t) * 1000, (v - u) * 1000],
            }
            if pred.hand_landmarks:
                row["mp"] = [[j.x * 224, j.y * 224] for j in pred.hand_landmarks[0]]
                row["xyz"] = [[j.x, j.y, j.z] for j in pred.hand_world_landmarks[0]]
                row["handedness"] = pred.handedness[0][0].category_name
            rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    print(
        a.split,
        len(rows),
        "detected",
        sum("xyz" in r for r in rows),
        "mean ms",
        np.mean([r["ms"] for r in rows], axis=0),
    )
    print(
        "RTM confidence",
        np.percentile([r["score"] for r in rows], [0, 10, 50, 90, 100]),
    )


if __name__ == "__main__":
    main()
