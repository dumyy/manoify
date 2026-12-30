"""Run with python workbench/server.py. The service listens on loopback only."""

import argparse
import base64
import gzip
import json
import mimetypes
import secrets
import threading
import time
import traceback
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "workbench"

import cv2
import numpy as np
import torch

from . import devices, interaction, native_video
from .annotations import dump, export, hands, observations, read_data
from .detection import HandDetector
from .engine import (
    DEVICE,
    Engine,
    photo_models,
    sample,
    sample_path,
)
from .media import video_preview
from .paths import CLIP, HERE, LOCAL, MODELS, ROOT, RTM, SAMPLES, TRAIN

detector = HandDetector()
engine = Engine(detector)
VIDEO_SAMPLE = LOCAL / "workbench/grasp.mp4"
GESTURE_SAMPLE = VIDEO_SAMPLE.parent / "gesture/dance/dance.mp4"
GRASPS = VIDEO_SAMPLE.parent / "grasps"
GRASP_LABELS = {
    "drill": "电钻",
    "tuna": "金枪鱼罐头",
    "pudding": "布丁盒",
    "clamp": "大号夹具",
}
jobs = {}
gate = threading.Lock()


def grasp_inputs(key):
    if key not in GRASP_LABELS:
        raise ValueError("未知抓握示例")
    if key == "drill":
        video, packet = VIDEO_SAMPLE, interaction.sample_path()
    else:
        video = GRASPS / f"{key}.mp4"
        packet = GRASPS / f"{key}.object.npz"
    if video.is_file() and packet and packet.is_file():
        return video, packet
    return None


def match_grasp(raw):
    for key in GRASP_LABELS:
        pair = grasp_inputs(key)
        if pair and pair[0].stat().st_size == len(raw) and pair[0].read_bytes() == raw:
            return key
    return False


def replay_side(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            side = str(data["side"].item())
            return side if side in ("left", "right") else None
    except (KeyError, OSError, ValueError, EOFError, zipfile.BadZipFile):
        return None


def grasp_gallery():
    return [
        {
            "key": key,
            "label": label,
            "side": side,
            "refit": bool(grasp_inputs(key)),
            "cover": "data:image/jpeg;base64,"
            + base64.b64encode((GRASPS / f"{key}.jpg").read_bytes()).decode(),
        }
        for key, label in GRASP_LABELS.items()
        if (GRASPS / f"{key}.jpg").is_file() and (side := replay_side(GRASPS / f"{key}.npz"))
    ]


def replay_grasp(key):
    if key not in GRASP_LABELS:
        raise ValueError("未知抓握示例")
    tic = time.perf_counter()
    saved = read_data((GRASPS / f"{key}.npz").read_bytes(), ".npz")
    opts = {"name": saved["source"], "side": saved["side"]}
    side, kind, x, K = observations(saved, opts)
    data = engine.restore(saved, side, kind, x, K, opts, tic)
    for frame, detail, full in zip(
        data["frames"], saved["sample_detail"], saved["sample_full"], strict=True
    ):
        frame["image"] = detail
        frame["mapping"]["preview"] = full
    data["graspReplay"] = key
    data["devices"] = {"回放解码": DEVICE}
    return data


def save_result(job, data):
    if "_initial" in data:
        job["initial"] = data.pop("_initial")
    job.update(data=data, original=data["frames"].copy(), status={"done": True})


def render_movie(job, movie, compare, interpolate, lang):
    def update(label, i, total):
        if job.get("movie") is not movie:
            raise InterruptedError
        movie["status"] = {"message": label, "current": i, "total": total}

    try:
        from .review import render_review

        with gate:
            update("准备原片", 0, 1)
            data = dict(job["data"], _initial=job["initial"])
            buf, summary = render_review(
                engine, data, job["source"], compare, interpolate, update, lang=lang
            )
            movie.update(buf=buf, status={"done": True, **summary})
    except InterruptedError:
        return
    except Exception as exc:  # noqa: BLE001 - expose render failures to the local progress UI
        traceback.print_exc()
        movie["status"] = {"error": str(exc)[:350] or "导出失败"}


def launch(token, raw, opts, previous=None, contact=False):
    job = jobs[token]

    def update(progress, message, base=None, first=None, preview=None):
        job["status"] = {
            "progress": progress,
            "message": message,
            "base": base,
            "first": first,
            "preview": preview,
        }

    with gate:
        try:
            if not previous and "graspReplay" in opts:
                update(25, "载入已拟合的手物序列")
                save_result(job, replay_grasp(opts["graspReplay"]))
                return
            if contact:
                sample_key = previous["data"].get("sampleObject")
                if sample_key and not raw and opts["mode"] in ("geometry", "object"):
                    pair = grasp_inputs(sample_key)
                    if not pair:
                        raise ValueError("缺少该视频的标定物体数据")
                    raw = pair[1].read_bytes()
                save_result(
                    job,
                    interaction.analyze(engine, previous, raw, opts["mode"], update),
                )
                if "prediction" in previous:
                    job["prediction"] = previous["prediction"]
                return
            again = previous["data"] if previous else None
            if again:
                if again["kind"] != "2d":
                    raise ValueError("只有二维观测支持关键点重拟合")
                now = time.perf_counter()
                frames = again["frames"]
                pts = hands(opts["points"], 21, (3,))
                if len(pts) != 1:
                    raise ValueError("仅可重拟合当前帧")
                i = opts["index"]
                old = frames[i]
                if again.get("sequence"):
                    # Refit the track together, preserving all corrected 2D observations.
                    observed = np.array(
                        [frame["points"] for frame in frames], dtype="f"
                    )
                    observed[i] = pts[0]
                    settings = {
                        k: again[k]
                        for k in ("name", "steps", "calibrated", "fps", "sequence")
                    }
                    settings.update(
                        indices=[f["index"] for f in frames],
                        transforms=[f["mapping"] for f in frames],
                        timeline=again.get("timeline"),
                    )
                    data = engine.solve(
                        again["side"],
                        "2d",
                        observed,
                        np.array([f["camera"] for f in frames]),
                        [f["image"] for f in frames],
                        settings,
                        update,
                        now,
                    )
                    data["sampleObject"] = again.get("sampleObject", False)
                    data["devices"] = {"MANO": DEVICE}
                    save_result(job, data)
                    return
                a = engine.solve(
                    again["side"],
                    "2d",
                    pts,
                    np.array([old["camera"]]),
                    [old["image"]],
                    {
                        "name": again["name"],
                        "steps": again["steps"],
                        "calibrated": again["calibrated"],
                    },
                    update,
                    now,
                )
                new = dict(a["frames"][0], index=old["index"], mapping=old["mapping"])
                data = dict(
                    again,
                    frames=frames.copy(),
                    trace=a["trace"] if not i else again["trace"],
                )
                data["frames"][i] = new
                data.update(seconds=a["seconds"], algorithm="Adam")
                data["devices"] = {"MANO": DEVICE}
            else:
                data = engine.predict(raw, opts, update)
                if data.get("timeline"):
                    job["source"] = raw
                    data["sampleObject"] = match_grasp(raw)
            save_result(job, data)
        except Exception as exc:  # noqa: BLE001 - report worker failures to the polling client
            traceback.print_exc()
            job["status"] = {"error": str(exc)[:350] or "计算失败"}


class App(BaseHTTPRequestHandler):
    def send(self, value, ctype="application/json", code=200, attachment=None):
        buf = value if isinstance(value, bytes) else dump(value)
        compress = (
            len(buf) > 4096
            and "gzip" in self.headers.get("Accept-Encoding", "")
            and not attachment
        )
        if compress:
            buf = gzip.compress(buf, compresslevel=2)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; media-src blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        if compress:
            self.send_header("Content-Encoding", "gzip")
        if attachment:
            self.send_header(
                "Content-Disposition",
                'attachment; filename="manoify.' + attachment + '"',
            )
        self.send_header("Content-Length", str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    def handle_app(self, post):
        host = self.headers.get("Host", "")
        if host not in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        ) or (self.headers.get("Origin") not in (None, "http://" + host)):
            return self.send({}, code=403)
        u = urlsplit(self.path)
        path = u.path
        args = {k: v[0] for k, v in parse_qs(u.query).items()}
        if not post:
            if path == "/":
                path = "/index.html"
            if path == "/format":
                return self.send(
                    (ROOT / "examples/hand.json").read_bytes(), attachment="json"
                )
            if path in (
                "/index.html",
                "/app.js",
                "/language.js",
                "/view.js",
                "/review.js",
                "/style.css",
                "/icon.svg",
            ):
                p = HERE / path[1:]
                return self.send(
                    p.read_bytes(), mimetypes.guess_type(p.name)[0] + "; charset=utf-8"
                )
            if path == "/info":
                return self.send(
                    {
                        "devicePolicy": devices.policy(),
                        "device": torch.cuda.get_device_name()
                        if DEVICE == "cuda"
                        else "CPU",
                        "samples": [
                            i for i in range(len(SAMPLES)) if sample_path(i).is_file()
                        ],
                        "clip": all(
                            (CLIP / name).is_file()
                            for name in ("hamer.npz", "rows.json", "input.npy")
                        ),
                        "hands": [
                            side
                            for side in ("left", "right")
                            if (MODELS / f"MANO_{side.upper()}.pkl").is_file()
                        ],
                        "refine": TRAIN.is_file(),
                        "rgb": RTM.is_file(),
                        "predictors": photo_models(),
                        "videoPredictors": {
                            key: native_video.NAMES[key]
                            for key in native_video.configured()
                        },
                        "detectors": detector.available(),
                        "videoTracking": True,
                        "tactohand": bool(interaction.installation()),
                        "videoSample": VIDEO_SAMPLE.is_file(),
                        "graspGallery": grasp_gallery(),
                        "objectSample": bool(
                            interaction.sample_path() and VIDEO_SAMPLE.is_file()
                        ),
                        "gestureSample": GESTURE_SAMPLE.is_file(),
                    }
                )
            if path == "/video-sample" and "grasp" in args:
                pair = grasp_inputs(args["grasp"])
                if not pair:
                    raise ValueError("缺少抓握原片或标定数据")
                return self.send(pair[0].read_bytes(), "video/mp4")
            if path == "/video-sample" and VIDEO_SAMPLE.is_file():
                return self.send(VIDEO_SAMPLE.read_bytes(), "video/mp4")
            if path == "/gesture-sample" and GESTURE_SAMPLE.is_file():
                return self.send(GESTURE_SAMPLE.read_bytes(), "video/mp4")
            if path == "/sample":
                return self.send(
                    cv2.imencode(".jpg", sample(int(args["id"]))[0])[1].tobytes(),
                    "image/jpeg",
                )
            if path not in (
                "/status",
                "/result",
                "/review-status",
                "/review.mp4",
                "/export",
            ):
                return self.send({}, code=404)
            job = jobs[args["id"]]
            if path == "/status":
                return self.send(job["status"])
            if path == "/result":
                return self.send(job["data"])
            if path in ("/review-status", "/review.mp4"):
                movie = job.get("movie")
                if not movie or args["version"] != movie["version"]:
                    raise ValueError("对照已更新，请重新生成")
                if path == "/review-status":
                    return self.send(movie["status"])
                return self.send(movie["buf"], "video/mp4")
            if path == "/export":
                ext = args["ext"]
                return self.send(
                    export(job["data"], ext, int(args["frame"])),
                    "application/octet-stream",
                    attachment=ext,
                )
        else:
            length = int(self.headers.get("Content-Length", 0))
            if length > 128 * 1024**2:
                return self.send({"error": "文件需小于 128 MB"}, code=413)
            if self.headers.get("X-Manoify") != "1":
                return self.send({}, code=403)
            raw = self.rfile.read(length)
            if path == "/review":
                job = jobs[args["id"]]
                if "source" not in job:
                    raise ValueError("请先载入原视频并完成拟合")
                lang = args.get("lang", "zh")
                if lang not in ("en", "zh"):
                    raise ValueError("Unsupported review language")
                mode = (args["layout"] == "stages", args["fill"] == "1", lang)
                movie = job.get("movie")
                if not movie or movie["mode"] != mode or "error" in movie["status"]:
                    movie = {
                        "mode": mode,
                        "version": secrets.token_hex(8),
                        "status": {"message": "准备原片"},
                    }
                    job["movie"] = movie
                    threading.Thread(
                        target=render_movie, args=(job, movie, *mode), daemon=True
                    ).start()
                return self.send({"version": movie["version"]})
            if path == "/review-cancel":
                job = jobs[args["id"]]
                if job.get("movie", {}).get("version") == args["version"]:
                    job.pop("movie", None)
                return self.send({})
            if path == "/video-preview":
                return self.send(video_preview(raw, args["name"]))
            if path == "/detect":
                im = (
                    cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if raw
                    else None
                )
                if im is None:
                    raise ValueError("图片解码失败")
                with gate:
                    boxes = detector.detect(im, args.get("method", "mediapipe"))
                return self.send({"size": list(im.shape[1::-1]), "boxes": boxes})
            if path in ("/fit", "/refit", "/interaction"):
                opts = (
                    json.loads(raw) if path == "/refit" else json.loads(args["options"])
                )
                previous = jobs[opts["id"]] if path != "/fit" else None
                again = previous["data"] if previous else None
                if (
                    sum(
                        "data" not in j and not j["status"].get("error")
                        for j in jobs.values()
                    )
                    >= 2
                ):
                    return self.send({"error": "队列繁忙，请稍后再试"}, code=429)
                key = secrets.token_hex(16)
                if len(jobs) >= 5:
                    old = next(
                        k
                        for k, j in jobs.items()
                        if j is not previous
                        and ("data" in j or j["status"].get("error"))
                    )
                    jobs.pop(old, None)
                jobs[key] = {"status": {"progress": 1, "message": "等待计算"}}
                if again and again.get("timeline"):
                    jobs[key]["source"] = previous["source"]
                    if path != "/interaction" and "prediction" in previous:
                        jobs[key]["prediction"] = previous["prediction"]
                threading.Thread(
                    target=launch,
                    args=(key, raw, opts, previous, path == "/interaction"),
                    daemon=True,
                ).start()
                return self.send({"id": key})
            if path == "/edit":
                changes = json.loads(raw)
                job = jobs[changes["id"]]
                i = int(changes["index"])
                with gate:
                    f = (
                        job["original"][i]
                        if changes.get("reset")
                        else engine.edit(job["data"], i, changes)
                    )
                    job["data"]["frames"][i] = f
                    job.pop("movie", None)
                    if "grip" in job["data"]:
                        from .objects import grip_track

                        data = job["data"]
                        data["grip"] = grip_track(
                            data["frames"],
                            np.asarray(data["interaction"]["anchors"]),
                            data["sequence"]["stride"],
                        )
                        return self.send(dict(f, updated_grip=data["grip"]))
                return self.send(f)
        self.send({}, code=404)

    def handle_request(self, post=False):
        try:
            self.handle_app(post)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001 - keep individual request failures local
            traceback.print_exc()
            self.send({"error": str(e)[:320]}, code=400)

    def do_GET(self):
        self.handle_request()

    def do_POST(self):
        self.handle_request(True)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8813)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--lang", choices=("en", "zh"), default="zh", help="Browser language")
    args = parser.parse_args()
    if not any((MODELS / f"MANO_{s}.pkl").is_file() for s in ("LEFT", "RIGHT")):
        print(f"No MANO files in {MODELS}. Run: manoify models use mano /path/to/models")
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), App)
    url = f"http://127.0.0.1:{httpd.server_port}/"
    if args.lang == "en":
        url += "?lang=en"
    print("Manoify", url, flush=True)
    if args.open:
        webbrowser.open(url)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
