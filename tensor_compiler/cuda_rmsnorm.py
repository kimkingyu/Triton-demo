"""Optional handwritten RMSNorm dispatch; unsupported inputs retain the configured DSL."""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import struct

import torch

from .contract import CompileError

_SOURCE_FILES = tuple(Path(__file__).with_name(name) for name in (
    "cuda_rmsnorm_binding.cpp", "cuda_rmsnorm_kernel.cu"))


def native_identity():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in _SOURCE_FILES}


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    try:
        return load(name="tcg_handwritten_rmsnorm", sources=[str(p) for p in _SOURCE_FILES],
                    extra_cflags=["-O2"], extra_cuda_cflags=["-O2"], with_cuda=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise CompileError("Could not build CUDA RMSNorm. Check nvcc, CUDA_HOME and Ninja.") from exc


def unsupported_reason(arguments, outputs, eps):
    x, w = arguments
    out, = outputs
    if x.dtype not in (torch.float32, torch.float16) or x.dtype != w.dtype or x.dtype != out.dtype:
        return "dtype"
    if not all(t.is_contiguous() for t in (x, w, out)):
        return "noncontiguous"
    if not x.is_cuda or x.device != w.device or x.device != out.device:
        return "device"
    if (not x.ndim or not x.numel() or w.shape != (x.shape[-1],) or out.shape != x.shape
            or x.shape[-1] > 65536 or x.numel() // x.shape[-1] > 2**31 - 1):
        return "shape"
    try:
        eps32, = struct.unpack("f", struct.pack("f", eps))
    except (OverflowError, struct.error):
        return "epsilon"
    if not math.isfinite(eps32) or eps32 <= 0:
        return "epsilon"
    return None


def launch(arguments, outputs, eps):
    x, w = arguments
    out, = outputs
    _load_extension().rmsnorm_out(x, w, out, eps)
    return [x.numel() // x.shape[-1]]


def export(directory):
    from .execution import save_artifact

    module = _load_extension()
    files = {"source": save_artifact(directory, _SOURCE_FILES[1].name, _SOURCE_FILES[1].read_bytes()),
             "binding": save_artifact(directory, _SOURCE_FILES[0].name, _SOURCE_FILES[0].read_bytes())}
    binary = Path(module.__file__)
    files["extension_binary"] = save_artifact(directory, binary.name, binary.read_bytes())
    return {"files": files, "resources": {"threads_per_block": 256},
            "resource_scope": "static native kernel launch configuration"}
