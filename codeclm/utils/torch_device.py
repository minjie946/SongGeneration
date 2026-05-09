"""Inference device helpers: CUDA, Apple MPS, or CPU."""
from __future__ import annotations

import contextlib
import typing as tp

import torch


def get_preferred_inference_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def as_torch_device(d: tp.Union[str, torch.device]) -> torch.device:
    return d if isinstance(d, torch.device) else torch.device(d)


def cuda_device_index(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    return 0 if device.index is None else int(device.index)


@contextlib.contextmanager
def autocast_sound2code(device: torch.device) -> tp.Iterator[None]:
    if device.type == "cpu":
        yield
        return
    if device.type == "mps":
        with torch.autocast(device_type="mps", dtype=torch.float16):
            yield
        return
    with torch.autocast(device_type="cuda", dtype=torch.float32):
        yield


@contextlib.contextmanager
def autocast_diffusion_fp16(device: torch.device) -> tp.Iterator[None]:
    if device.type == "cpu":
        yield
        return
    with torch.autocast(device_type=device.type, dtype=torch.float16):
        yield


@contextlib.contextmanager
def autocast_lm_fp16(device: torch.device) -> tp.Iterator[None]:
    if device.type == "cpu":
        yield
        return
    with torch.autocast(device_type=device.type, dtype=torch.float16):
        yield


def empty_cached_mem(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def cuda_free_memory_gb() -> tp.Optional[float]:
    if not torch.cuda.is_available():
        return None
    idx = cuda_device_index(torch.device("cuda:0"))
    reserved = torch.cuda.memory_reserved(idx)
    total = torch.cuda.get_device_properties(idx).total_memory
    return (total - reserved) / (1024**3)
