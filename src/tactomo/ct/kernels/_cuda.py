"""Launch native CT kernels against PyTorch-owned tensors."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import shlex
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import torch


_SOURCE_DIR = Path(__file__).resolve().parent

# Every kernel takes input, output, cosine and sine pointers first. The
# signatures below specify the remaining scalars in native declaration order.
_PROJECTION_ARGS = (np.int32,) * 7 + (np.float32,) * 9
_FDK_ARGS = (np.int32,) * 7 + (np.float32,) * 12
_PLANAR_DIMS = (np.int64,) + (np.int32,) * 4
_SCALAR_ABI = {
    "cone.cu": {
        "cone_project": _PROJECTION_ARGS,
        "cone_project_transpose": _PROJECTION_ARGS,
        "cone_fdk": _FDK_ARGS,
        "cone_fdk_transpose": _FDK_ARGS,
        "cone_fdk_slab": _FDK_ARGS + (np.int32,) * 3,
        "cone_fdk_slab_transpose": _FDK_ARGS + (np.int32,) * 2,
    },
    "planar.cu": {
        "planar_rays": _PLANAR_DIMS + (np.float32,) * 6 + (np.int32,),
        "planar_pixels": _PLANAR_DIMS + (np.float32,) * 8 + (np.int32, np.float32, np.int32),
    },
}
_INT_LIMIT = {np.int32: 1 << 31, np.int64: 1 << 63}
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_CTYPES = {np.int32: ctypes.c_int32, np.int64: ctypes.c_int64, np.float32: ctypes.c_float}
_LOAD_LOCKS = {}
_CPU_KERNELS = {}
_CUDA_KERNELS = {}

if hasattr(os, "register_at_fork"):
    # A CPU child may fork while another thread is compiling, and that
    # parent's loader lock would never be released in the child.
    os.register_at_fork(after_in_child=_LOAD_LOCKS.clear)


@lru_cache(maxsize=None)
def _source(filename: str) -> str:
    # Include the header contents in the source used as the JIT cache key.
    source = (_SOURCE_DIR / filename).read_text(encoding="utf-8")
    header = (_SOURCE_DIR / "_portability.h").read_text(encoding="utf-8")
    return source.replace('#include "_portability.h"', header.removeprefix("#pragma once\n"))


@lru_cache(maxsize=1)
def _cupy():
    try:
        import cupy
    except ImportError as exc:
        major = (torch.version.cuda or "12").split(".")[0]
        raise RuntimeError(
            f"CUDA operators require CuPy. Install tactomo[cuda{major}] for CUDA {major}."
        ) from exc
    return cupy


def _cuda_functions(filename: str, device_id: int):
    key = (filename, device_id)
    functions = _CUDA_KERNELS.get(key)
    if functions is None:
        with _LOAD_LOCKS.setdefault(("cuda", *key), Lock()):
            functions = _CUDA_KERNELS.get(key)
            if functions is None:
                module = _cupy().RawModule(code=_source(filename), options=("--std=c++17",))
                functions = {name: module.get_function(name) for name in _SCALAR_ABI[filename]}
                _CUDA_KERNELS[key] = functions
    return functions


class _StreamRef:
    def __init__(self, pointer: int):
        self.pointer = pointer

    def __cuda_stream__(self):
        return 0, self.pointer


def _launch_cuda(filename, name, count, tensors, scalars, block_size, device):
    cp = _cupy()
    stream = torch.cuda.current_stream(device)
    device_id = stream.device_index
    with cp.cuda.Device(device_id):
        kernel = _cuda_functions(filename, device_id)[name]
        # Keep geometry buffers live if their owner releases them before the stream finishes.
        tensors[2].record_stream(stream)
        tensors[3].record_stream(stream)
        # RawModule packs scalar bytes into CUDA's kernel argument array. A
        # device pointer is 64 bits, so the tensor needs no CuPy ndarray wrapper.
        packed = tuple(np.uint64(arg.data_ptr()) for arg in tensors) + scalars
        blocks = min((count + block_size - 1) // block_size, 65535)
        if stream.cuda_stream == 0:
            launch_stream = cp.cuda.Stream.null
        elif hasattr(cp.cuda.Stream, "from_external"):
            launch_stream = cp.cuda.Stream.from_external(_StreamRef(stream.cuda_stream))
        else:
            launch_stream = cp.cuda.ExternalStream(stream.cuda_stream, device_id)
        kernel((blocks,), (block_size,), packed, stream=launch_stream)


def _cpu_library(filename: str):
    if os.name == "nt":
        raise RuntimeError("Native CPU operators currently require Linux or macOS.")
    compiler = tuple(shlex.split(os.environ.get("CXX", "c++")))
    if not compiler:
        raise RuntimeError("CXX must name a C++17 compiler.")
    source = _source(filename)
    flags = ("-std=c++17", "-O3", "-shared", "-fPIC", "-x", "c++")
    key = hashlib.sha256(repr((platform.machine(), compiler, flags, source)).encode()).hexdigest()
    default_cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tactomo"
    cache_dir = Path(os.environ.get("TACTOMO_CACHE_DIR") or default_cache) / "cpu"
    cache_dir.mkdir(parents=True, exist_ok=True)
    library = cache_dir / f"{Path(filename).stem}-{key}.so"
    if not library.is_file():
        # A process may race another first-time caller. Publish only a complete library.
        with tempfile.TemporaryDirectory(dir=cache_dir) as build_dir:
            output = Path(build_dir) / library.name
            try:
                subprocess.run(
                    [*compiler, *flags, "-o", str(output), "-"],
                    input=source,
                    text=True,
                    capture_output=True,
                    check=True,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("Install a C++17 compiler or set CXX to use the CPU backend.") from exc
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"Failed to compile {filename} for CPU:\n{exc.stderr}") from exc
            output.replace(library)
    return ctypes.CDLL(str(library))


def _cpu_functions(filename: str):
    functions = _CPU_KERNELS.get(filename)
    if functions is None:
        with _LOAD_LOCKS.setdefault(("cpu", filename), Lock()):
            functions = _CPU_KERNELS.get(filename)
            if functions is None:
                library = _cpu_library(filename)
                functions = {}
                for name, abi in _SCALAR_ABI[filename].items():
                    kernel = library[name]
                    kernel.argtypes = (ctypes.c_void_p,) * 4 + tuple(_CTYPES[dtype] for dtype in abi)
                    kernel.restype = None
                    functions[name] = kernel
                _CPU_KERNELS[filename] = functions
    return functions


def _pack_scalars(name, values, abi):
    packed = []
    for index, (value, dtype) in enumerate(zip(values, abi), start=4):
        value_type = type(value)
        if dtype is np.float32:
            if value_type is not float and value_type is not np.float32:
                raise TypeError(f"{name} expects a float32 scalar at argument {index}.")
            if not math.isfinite(value) or (value_type is float and abs(value) > _FLOAT32_MAX):
                raise ValueError(f"{name} argument {index} is outside the finite float32 range.")
        else:
            if value_type is not int and value_type is not dtype:
                raise TypeError(f"{name} expects an {dtype.__name__} scalar at argument {index}.")
            if value_type is int:
                limit = _INT_LIMIT[dtype]
                if not -limit <= value < limit:
                    raise ValueError(f"{name} argument {index} is outside the {dtype.__name__} range.")
        packed.append(value if value_type is dtype else dtype(value))
    return tuple(packed)


def launch(
    filename: str, name: str, count: int, args: tuple[Any, ...], *, block_size: int = 128
) -> None:
    """Validate and launch one kernel with tensors owned by PyTorch."""
    try:
        abi = _SCALAR_ABI[filename][name]
    except KeyError:
        raise ValueError(f"Unknown native kernel {filename}/{name}.") from None
    if len(args) != 4 + len(abi):
        raise TypeError(f"{name} expects {4 + len(abi)} arguments, got {len(args)}.")
    if type(count) is not int or count < 0:
        raise ValueError("Kernel thread count must be a nonnegative integer.")
    if type(block_size) is not int or not 1 <= block_size <= 1024:
        raise ValueError("Kernel block size must be an integer from 1 to 1024.")

    tensors = args[:4]
    for tensor in tensors:
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.float32
            or tensor.layout != torch.strided
            or tensor.is_nested
            or not tensor.is_contiguous()
        ):
            raise TypeError(f"{name} requires contiguous, dense float32 tensors.")
        if tensor.is_neg() or tensor.is_conj():
            raise TypeError(f"{name} requires resolved negative and conjugate tensor views.")
    device = tensors[0].device
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"CT kernels support CPU and CUDA devices, got {device}.")
    if any(tensor.device != device for tensor in tensors[1:]):
        raise ValueError("Kernel tensors must be on the same device.")
    scalars = _pack_scalars(name, args[4:], abi)
    if count == 0:
        return
    if device.type == "cuda":
        _launch_cuda(filename, name, count, tensors, scalars, block_size, device)
    else:
        pointers = tuple(tensor.data_ptr() for tensor in tensors)
        _cpu_functions(filename)[name](*pointers, *(scalar.item() for scalar in scalars))
