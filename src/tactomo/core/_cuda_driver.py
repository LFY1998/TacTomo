"""Lazy CUDA Driver API launch on PyTorch streams, without a host extension."""

from __future__ import annotations

import ctypes as ct
import os
import struct
from functools import lru_cache
from threading import Lock

import numpy as np
import torch

from ._cuda_cache import jit_image, offline_image, target_for
from ._cuda_sources import source_module


class _Driver:
    def __init__(self):
        lib = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        self.load = lib.cuModuleLoadData
        self.load.argtypes = (ct.POINTER(ct.c_void_p), ct.c_char_p)
        self.function = lib.cuModuleGetFunction
        self.function.argtypes = (ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p)
        self.launch = lib.cuLaunchKernel
        self.launch.argtypes = (ct.c_void_p,) + (ct.c_uint,) * 7 + (ct.c_void_p,) * 3
        self.error_name = lib.cuGetErrorName
        self.error_name.argtypes = (ct.c_int, ct.POINTER(ct.c_char_p))

    def check(self, status, operation):
        if status:
            name = ct.c_char_p()
            self.error_name(status, ct.byref(name))
            message = name.value.decode() if name.value else str(status)
            raise RuntimeError(f"{operation} failed: {message}")


class _LaunchConfig(ct.Structure):
    # cuLaunchKernel's extra array consists of key/value pointer pairs.
    _fields_ = [
        ("buffer_key", ct.c_void_p), ("data", ct.c_char_p),
        ("size_key", ct.c_void_p), ("size", ct.POINTER(ct.c_size_t)),
        ("end", ct.c_void_p),
    ]


_FORMATS = {np.uint64: "Q", np.int64: "q", np.int32: "i", np.float32: "f", np.float64: "d"}


@lru_cache(maxsize=64)
def _layout(pointers, scalar_types):
    # Native alignment on supported 64-bit platforms matches the CUDA
    # parameter ABI for these pointer and scalar types, including padding.
    fmt = "Q" * pointers + "".join(_FORMATS[dtype] for dtype in scalar_types)
    layout = struct.Struct("@" + fmt)
    return layout.pack, ct.pointer(ct.c_size_t(layout.size))


class _Kernel:
    def __init__(self, driver, function, name, device):
        self.driver, self.function = driver, function
        self.name, self.device = name, device

    def launch(self, stream, grid, block, tensors, scalars):
        if stream.device_index != self.device:
            raise ValueError("CUDA kernel and stream must belong to the same device")
        for tensor in tensors:
            tensor.record_stream(stream)
        pack, size = _layout(len(tensors), tuple(map(type, scalars)))
        data = pack(*(tensor.data_ptr() for tensor in tensors), *scalars)
        extra = _LaunchConfig(1, data, 2, size, None)
        gx, gy, gz = (grid + (1, 1))[:3]
        bx, by, bz = (block + (1, 1))[:3]
        with torch.cuda.device(self.device):
            # A fresh thread can have the right device index but no CUDA
            # context, even after entering the device guard.
            torch.cuda.set_device(self.device)
            status = self.driver.launch(
                self.function, gx, gy, gz, bx, by, bz, 0, stream.cuda_stream, None, ct.byref(extra)
            )
        if status:
            self.driver.check(status, self.name)


@lru_cache(maxsize=1)
def _compiler():
    from ._nvrtc import NVRTC

    return NVRTC()


@lru_cache(maxsize=1)
def _driver():
    return _Driver()


def _unavailable(mode, reason):
    if mode == "driver":
        raise RuntimeError(f"TacTomo CUDA driver backend unavailable: {reason}")
    return None, {}, reason


@lru_cache(maxsize=None)
def _load(module, device):
    mode = os.environ.get("TACTOMO_CUDA_BACKEND", "auto")
    if mode not in ("auto", "driver", "cupy"):
        raise ValueError("TACTOMO_CUDA_BACKEND must be auto, driver or cupy")
    if mode == "cupy":
        return None, {}, "CuPy requested"
    if torch.version.cuda is None or ct.sizeof(ct.c_void_p) != 8:
        return _unavailable(mode, "requires 64-bit CUDA PyTorch")
    major, minor = torch.cuda.get_device_capability(device)
    sm = major * 10 + minor
    offline = os.environ.get("TACTOMO_CUDA_IMAGE_DIR")
    try:
        driver = _driver()
        compiler = None if offline else _compiler()
    except (OSError, AttributeError, RuntimeError) as exc:
        return _unavailable(mode, str(exc))
    if offline:
        data, symbols, target = offline_image(offline, module, sm)
        origin = "offline"
    else:
        target = target_for(sm, compiler.supported)
        if target is None:
            return _unavailable(mode, f"NVRTC {compiler.version} cannot target sm_{sm}")
        from ._nvrtc import MissingBuiltins

        try:
            data, symbols, origin = jit_image(module, target, compiler)
        except MissingBuiltins as exc:
            return _unavailable(mode, str(exc))
    handle = ct.c_void_p()
    with torch.cuda.device(device):
        torch.cuda.set_device(device)
        driver.check(driver.load(ct.byref(handle), data), f"Load {module} ({target})")
    # Hold modules for the lifetime of PyTorch's primary context. Unloading a
    # function while another thread or a captured graph uses it is unsafe.
    return handle, symbols, f"{origin} {target}"


_LOCKS = {}
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_LOCKS.clear)


def load_module(module, device):
    if os.environ.get("TACTOMO_CUDA_IMAGE_DIR"):
        module = source_module(module)
    with _LOCKS.setdefault((module, device), Lock()):
        return _load(module, device)


@lru_cache(maxsize=None)
def get_kernel(module, name, device_index):
    handle, symbols, _ = load_module(module, device_index)
    if handle is None:
        return None
    driver = _driver()
    function = ct.c_void_p()
    symbol = symbols.get(name, name).encode()
    with torch.cuda.device(device_index):
        torch.cuda.set_device(device_index)
        driver.check(driver.function(ct.byref(function), handle, symbol), f"Resolve {module}/{name}")
    return _Kernel(driver, function, name, device_index)
