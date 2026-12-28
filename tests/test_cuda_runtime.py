"""JIT, deployment and driver-boundary checks independent of CuPy."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from tactomo.core import _cuda_cache as cache, _cuda_driver as driver, _nvrtc


class Compiler:
    version = "12.8"
    supported = {75, 80, 89}
    calls = 0

    def compile(self, module, source, target):
        self.calls += 1
        return b"binary\x00" + target.encode(), {}


def test_cache_tracks_source_target_options_and_compiler(monkeypatch, tmp_path):
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path))
    compiler = Compiler()

    def get(target="sm_89"):
        return cache.jit_image("ct/planar", target, compiler)

    first = get()
    assert first[-1] == "jit"
    assert get() == (first[0], {}, "cache")
    entry, = (tmp_path / "cuda").iterdir()
    entry.write_bytes(b"corrupt")
    assert get() == first
    assert get("sm_80")[-1] == "jit"
    compiler.version = "13.0"
    assert get()[-1] == "jit"
    monkeypatch.setattr(cache, "OPTIONS", ("--std=c++20",))
    assert get()[-1] == "jit"
    monkeypatch.setattr(cache, "source_bytes", lambda _: b"new header")
    assert get()[-1] == "jit"
    assert compiler.calls == 6
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(entry))
    assert get()[-1] == "memory"


def test_concurrent_disk_writes_are_atomic(monkeypatch, tmp_path):
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path))
    compiler = Compiler()

    def compile_one(_):
        return cache.jit_image("ct/planar", "sm_80", compiler)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for image, symbols, _ in pool.map(compile_one, range(18)):
            assert image == b"binary\x00sm_80" and symbols == {}
    assert compile_one(0)[2] == "cache"
    assert len(list((tmp_path / "cuda").iterdir())) == 1


def test_architecture_selection():
    assert cache.target_for(89, Compiler.supported) == "sm_89"
    assert cache.target_for(120, Compiler.supported) == "compute_89"
    assert cache.target_for(70, Compiler.supported) is None


def test_parameter_packing_matches_native_mixed_alignment():
    class Parameters(ct.Structure):
        _fields_ = [
            ("ptr", ct.c_void_p), ("n", ct.c_int32), ("stride", ct.c_int64), ("value", ct.c_double),
        ]

    pack, size = driver._layout(1, (np.int32, np.int64, np.float64))
    assert pack(2**34, -7, 2**40, 0.25) == bytes(Parameters(2**34, -7, 2**40, 0.25))
    assert size.contents.value == ct.sizeof(Parameters)


def test_backend_policy_only_falls_back_for_unavailable_runtime(monkeypatch):
    def fail(*args):
        raise OSError("NVRTC missing")

    monkeypatch.delenv("TACTOMO_CUDA_IMAGE_DIR", raising=False)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setattr(driver, "_driver", lambda: object())
    monkeypatch.setattr(driver, "_compiler", fail)

    def load(mode):
        monkeypatch.setenv("TACTOMO_CUDA_BACKEND", mode)
        return driver._load.__wrapped__("ct/planar", 0)

    assert load("auto")[0] is None and "missing" in load("auto")[2]
    assert load("cupy")[0] is None
    with pytest.raises(RuntimeError, match="NVRTC missing"):
        load("driver")
    with pytest.raises(ValueError, match="TACTOMO_CUDA_BACKEND"):
        load("bad")
    monkeypatch.setattr(driver, "_compiler", Compiler)
    monkeypatch.setattr(driver, "jit_image", lambda *args: pytest.fail("unexpected compilation"))
    assert load("cupy")[0] is None

    def invalid(*args):
        raise RuntimeError("invalid source")

    monkeypatch.setattr(driver, "jit_image", invalid)
    with pytest.raises(RuntimeError, match="invalid source"):
        load("auto")

    def missing(*args):
        raise _nvrtc.MissingBuiltins("missing builtins")

    monkeypatch.setattr(driver, "jit_image", missing)
    assert load("auto")[0] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_driver_cold_warmup_then_fresh_process_without_compilation(tmp_path):
    # Start with no CUDA tensor/context and explicitly forbid the CuPy path.
    env = dict(os.environ, TACTOMO_CACHE_DIR=str(tmp_path), TACTOMO_CUDA_BACKEND="driver")
    env.pop("TACTOMO_CUDA_IMAGE_DIR", None)
    if os.getenv("TACTOMO_CUDA_BACKEND") == "cupy" or os.getenv("TACTOMO_CUDA_IMAGE_DIR"):
        pytest.skip("deployment explicitly bypasses JIT")
    args = [sys.executable, "-m", "tactomo.acceleration", "--warmup", "ct/planar"]
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0 and " jit " in result.stdout, result.stdout + result.stderr
    code = """
import sys
sys.modules['cupy'] = None
from tactomo.core import _nvrtc
def fail(*args):
    raise AssertionError('Unexpected recompile')
_nvrtc.NVRTC.compile = fail
from tactomo.core._cuda_driver import load_module
for unit in ('ct/planar_regular', 'ct/planar_calibrated', 'ct/planar_focal', 'ct/fbp'):
    assert load_module(unit, 0)[2].startswith('cache ')
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=90)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cross_thread_launch_on_independent_streams():
    from tactomo import ExecutionConfig
    from tactomo.ct import CTSimulator, ParallelBeamGeometry

    model = CTSimulator(ParallelBeamGeometry(32, 23, 44), layout="HW",
                        execution=ExecutionConfig(device="cuda", differentiable=True))
    image = torch.randn((32, 32), device="cuda")
    reference = model(image)
    torch.cuda.synchronize()

    def run(i):
        with torch.cuda.stream(torch.cuda.Stream()):
            x = (image * i).requires_grad_()
            measured = model(x)
            gradient, = torch.autograd.grad(measured.sum(), x)
            return measured.detach().cpu(), gradient.cpu()

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, (1, 2, 3)))
    for scale, (measured, gradient) in enumerate(results, start=1):
        torch.testing.assert_close(measured, reference.cpu() * scale, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(gradient, results[0][1], atol=2e-5, rtol=1e-5)


def test_jit_groups_cover_all_entry_points_and_share_offline_sources(monkeypatch):
    from tactomo.acceleration.__main__ import _units
    from tactomo.core._cuda_sources import FDK_LENGTHS, JIT_GROUPS, SOURCES, source_bytes
    from tactomo.ct.kernels import _cuda, _fdk_fft

    assert set(_cuda._CUDA_MODULES) == set(_cuda._TILED_ABI).union(*_cuda._SCALAR_ABI.values())
    assert set(_cuda._CUDA_MODULES.values()) == {"ct/cone", *JIT_GROUPS["ct/planar"]}
    requested = ("ct/fbp", "ct/planar", "ct/fbp", "ct/fdk_filter_512", "ct/fdk_filter")
    assert _units(requested, True) == ("ct/planar", "ct/fdk_filter")
    units = _units(requested, False)
    assert len(units) == len(set(units)) == 8
    assert len(set(map(source_bytes, units))) == len(units)
    assert set(_units([], True)) == SOURCES.keys()
    assert set(_units([], False)) == set(units).union(SOURCES.keys() - JIT_GROUPS.keys())

    # Even if different lengths are requested, each offline module is loaded once.
    monkeypatch.setenv("TACTOMO_CUDA_IMAGE_DIR", "/offline")
    monkeypatch.setattr(driver, "_load", lambda module, device: module)
    for group, variants in JIT_GROUPS.items():
        for unit, define in variants.items():
            assert source_bytes(unit) == f"#define {define}\n".encode() + source_bytes(group)
            assert driver.load_module(unit, 0) == group

    monkeypatch.setattr(_fdk_fft, "optional_kernels", lambda unit, device, names: (unit, names))
    for length in FDK_LENGTHS:
        unit, names = _fdk_fft._kernels.__wrapped__(0, length)
        assert unit == f"ct/fdk_filter_{length}" and names == {length: f"fdk_filter_{length}"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_real_ct_calls_compile_only_requested_specializations(tmp_path):
    if os.getenv("TACTOMO_CUDA_BACKEND") == "cupy" or os.getenv("TACTOMO_CUDA_IMAGE_DIR"):
        pytest.skip("deployment explicitly bypasses JIT")
    code = """
import torch
from tactomo import ExecutionConfig
from tactomo.core import _nvrtc
from tactomo.ct import CTSimulator, FanBeamGeometry, ConeBeamGeometry
from tactomo.ct.components.filters import FDKFilter

compiled = []
original = _nvrtc.NVRTC.compile
def observe(self, module, *args):
    compiled.append(module)
    return original(self, module, *args)
_nvrtc.NVRTC.compile = observe
model = CTSimulator(FanBeamGeometry(128, 180, 256, 300, 200), layout="HW",
                    execution=ExecutionConfig(device="cuda", differentiable=True))
x = torch.randn(128, 128, device="cuda", requires_grad=True)
y = model(x)
y.sum().backward()
assert compiled == ["ct/planar_regular"], compiled
assert torch.isfinite(x.grad).all()
geometry = ConeBeamGeometry((8, 8, 4), 12, (321, 5), (0.8, 0.8), 180, 80)
filtering = FDKFilter()
data = torch.randn(1, 1, 12, 321, 5, device="cuda")
assert torch.isfinite(filtering(data, geometry)).all()
assert compiled == ["ct/planar_regular", "ct/fdk_filter_512"], compiled
"""
    env = dict(os.environ, TACTOMO_CACHE_DIR=str(tmp_path), TACTOMO_CUDA_BACKEND="driver")
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=90)
