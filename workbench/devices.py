"""Workbench device policy. Library callers keep their own device defaults."""

import gc
import os

import torch


def policy(stage=None):
    def read(key, default):
        value = os.getenv(key, default).strip().lower()
        if value not in ("auto", "cpu", "cuda"):
            raise ValueError(f"{key} 请选择 auto、cpu 或 cuda")
        return value

    default = read("MANOIFY_DEVICE", "auto")
    if not stage or default == "cpu":
        return default
    return read(f"MANOIFY_{stage}_DEVICE", default)


def resolve(mode):
    if mode == "cpu":
        return "cpu"
    if torch.cuda.is_available() and torch.cuda.device_count():
        return "cuda"
    if mode == "cuda":
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无可用 GPU")
    return "cpu"


def cuda_oom(error):
    # TorchScript, ONNX Runtime and subprocesses can wrap the original OOM.
    message = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(
        marker in message
        for marker in (
            "cuda out of memory",
            "cuda error: out of memory",
            "cuda failure 2: out of memory",
            "cudaerrormemoryallocation",
        )
    )


def infer(mode, forward):
    target = resolve(mode)
    try:
        return forward(target), target
    except Exception as exc:
        if mode != "auto" or target != "cuda" or not cuda_oom(exc):
            raise
    # Let the failed call and traceback release their GPU tensors before retry.
    gc.collect()
    torch.cuda.empty_cache()
    return forward("cpu"), "cpu"
