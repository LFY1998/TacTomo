"""Launch native CT kernels against PyTorch-owned tensors."""

from __future__ import annotations

import ctypes
import math
import os
from functools import lru_cache
from threading import Lock
from typing import Any

import numpy as np
import torch

from ...core._cuda_launch import optional_kernels
from ...core._cuda_sources import source_bytes


# Every kernel takes input, output, and two geometry pointers first. Planar
# ray kernels take a fifth, nullable pointer to a transposed image or packed ray buffer.
_IMAGE_WORKSPACE = frozenset(("planar_rays", "planar_focal_rays", "planar_calibrated_rays"))
_PROJECTION_ARGS = (np.int32,) * 7 + (np.float32,) * 9
_FDK_ARGS = (np.int32,) * 7 + (np.float32,) * 12
_PLANAR_DIMS = (np.int64,) + (np.int32,) * 4
_SCALAR_ABI = {
    "cone.cu": {
        "cone_project": _PROJECTION_ARGS,
        "cone_project_transpose": _PROJECTION_ARGS,
        "cone_focal_rays": _PROJECTION_ARGS + (np.float32,) * 3 + (np.int32,),
        "cone_calibrated_rays": (np.int32,) * 7 + (np.float32,) * 3 + (np.int32,),
        "cone_fdk": _FDK_ARGS,
        "cone_fdk_transpose": _FDK_ARGS,
        "cone_fdk_slab": _FDK_ARGS + (np.int32,) * 3,
        "cone_fdk_slab_transpose": _FDK_ARGS + (np.int32,) * 2,
        "cone_fdk_cropped_slab": _FDK_ARGS + (np.int32,) * 5,
    },
    "planar.cu": {
        "planar_rays": _PLANAR_DIMS + (np.float32,) * 6 + (np.int32,),
        "planar_calibrated_rays": _PLANAR_DIMS + (np.float32, np.int32, np.int32),
        "planar_focal_rays": _PLANAR_DIMS + (np.float32,) * 8 + (np.int32,),
        "planar_pixels": _PLANAR_DIMS + (np.float32,) * 8 + (np.int32, np.float32, np.int32),
    },
}
# The strip kernels are CUDA-only. Keep the CPU shared library ABI separate.
_TILED_ABI = {
    name.removesuffix("_rays") + "_tiled_adjoint": _SCALAR_ABI["planar.cu"][name] + (np.int32,)
    for name in _IMAGE_WORKSPACE
}
_TILED_ABI.update({
    name.removesuffix("_rays") + "_packed_adjoint": _PLANAR_DIMS + (np.int32, np.int32)
    for name in _IMAGE_WORKSPACE
})
# Symbol names are unique across CT sources. Only the requested CUDA
# family is loaded, while the C++ CPU ABI continues to cover the whole file.
_CUDA_MODULES = {
    **{name: "ct/cone" for name in _SCALAR_ABI["cone.cu"]},
    "planar_pixels": "ct/fbp",
    **{
        f"{prefix}_{op}": module
        for prefix, module in (
            ("planar", "ct/planar_regular"), ("planar_focal", "ct/planar_focal"),
            ("planar_calibrated", "ct/planar_calibrated"),
        )
        for op in ("rays", "tiled_adjoint", "packed_adjoint")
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
    return source_bytes("ct/" + filename.removesuffix(".cu")).decode()


def _cuda_functions(module: str, device_id: int):
    key = (module, device_id)
    functions = _CUDA_KERNELS.get(key)
    if functions is None:
        with _LOAD_LOCKS.setdefault(("cuda", *key), Lock()):
            functions = _CUDA_KERNELS.get(key)
            if functions is None:
                names = {
                    name: "planar_packed_adjoint" if name.endswith("_packed_adjoint") else name
                    for name, family in _CUDA_MODULES.items() if family == module
                }
                functions = optional_kernels(module, device_id, names, required=True)
                _CUDA_KERNELS[key] = functions
    return functions


def _launch_cuda(name, count, tensors, scalars, block_size, device):
    stream = torch.cuda.current_stream(device)
    kernel = _cuda_functions(_CUDA_MODULES[name], stream.device_index)[name]
    blocks = min((count + block_size - 1) // block_size, 65535)
    kernel.launch(stream, (blocks,), (block_size,), tensors, scalars)


def _cpu_library(filename: str):
    from ._cpu_backend import library

    return library(filename, _source(filename))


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
                    pointers = 5 if name in _IMAGE_WORKSPACE else 4
                    kernel.argtypes = (ctypes.c_void_p,) * pointers + tuple(_CTYPES[dtype] for dtype in abi) + (ctypes.c_int,)
                    kernel.restype = None
                    functions[name] = kernel
                _CPU_KERNELS[filename] = functions
    return functions


def _pack_scalars(name, values, abi):
    # The eager CT dispatcher normally passes only Python numbers. Cache
    # those by value and type, never tensors or objects with user-defined
    # equality. Preserve the bit pattern of -0.0 despite its equality to 0.0.
    if type(name) is str and all(
        type(v) is int or (type(v) is float and (v != 0.0 or math.copysign(1.0, v) > 0.0))
        for v in values
    ):
        return _cached_scalars(name, abi, *values)
    return _validate_scalars(name, values, abi)


@lru_cache(maxsize=128, typed=True)
def _cached_scalars(name, abi, *values):
    # typed=True distinguishes equal-valued int and float arguments only
    # when each is a separate argument, not when nested in a tuple.
    return _validate_scalars(name, values, abi)


def _validate_scalars(name, values, abi):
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
    filename: str, name: str, count: int, args: tuple[Any, ...], *, block_size: int = 128,
    workspace: torch.Tensor | None = None,
) -> None:
    """Validate and launch one kernel with tensors owned by PyTorch."""
    try:
        tiled = filename == "planar.cu" and name in _TILED_ABI
        abi = _TILED_ABI[name] if tiled else _SCALAR_ABI[filename][name]
    except KeyError:
        raise ValueError(f"Unknown native kernel {filename}/{name}.") from None
    if len(args) != 4 + len(abi):
        raise TypeError(f"{name} expects {4 + len(abi)} arguments, got {len(args)}.")
    if type(count) is not int or count < 0:
        raise ValueError("Kernel thread count must be a nonnegative integer.")
    if type(block_size) is not int or not 1 <= block_size <= 1024:
        raise ValueError("Kernel block size must be an integer from 1 to 1024.")

    tensors = args[:4]
    if workspace is not None:
        if name not in _IMAGE_WORKSPACE:
            raise ValueError(f"{name} does not accept a transposed image workspace.")
        tensors = (*tensors, workspace)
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
    preparing = name in _IMAGE_WORKSPACE and scalars[-1] == 2
    if preparing or name.endswith("_packed_adjoint"):
        batches, height, width, views, detectors = map(int, scalars[:5])
        count_rays = batches * views * detectors
        records = workspace if preparing else tensors[0]
        if (device.type != "cuda" or records is None or records.shape != (count_rays, 4)
                or count_rays >= 2**30 or records.data_ptr() % 16 or height + width > 3072):
            raise ValueError("Invalid packed CUDA adjoint workspace.")
    elif workspace is not None:
        batches, height, width = scalars[:3]
        if workspace.shape != (batches, width, height):
            raise ValueError("Expected transposed image workspace of shape (batches, width, height).")
    if tiled:
        batches, height, width, views, detectors = map(int, scalars[:5])
        rows, group = map(int, scalars[-2:])
        if (device.type != "cuda" or min(batches, height, width, detectors, rows, group) < 1
                or group > views or max(views, detectors) >= 2**30 or rows * (height + width) > 6144):
            raise ValueError("Invalid CUDA adjoint strip dimensions.")
    if count == 0:
        return
    if device.type == "cuda":
        if name in _IMAGE_WORKSPACE and workspace is None:
            scalars = (np.uint64(0), *scalars)
        _launch_cuda(name, count, tensors, scalars, block_size, device)
    else:
        from ._cpu_backend import thread_budget

        pointers = tuple(tensor.data_ptr() for tensor in tensors)
        if name in _IMAGE_WORKSPACE and workspace is None:
            pointers = (*pointers, None)
        _cpu_functions(filename)[name](*pointers, *(scalar.item() for scalar in scalars), thread_budget())
