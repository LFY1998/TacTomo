"""Check optional CUDA dispatch and NUFFT template selection across backends."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest
import torch

from tactomo.core import _cuda_driver, _cuda_launch, _cuda_sources
from tactomo.ct.reconstruction import _sart_masks
from tactomo.mri import _nufft, _nufft_cuda
from tactomo.oct import _fft_cuda
from tactomo.ultrasound import _plane_wave_cuda


@pytest.mark.parametrize(
    "dispatch,module,count",
    [
        (_sart_masks, "ct/sart_masks", 2),
        (_nufft_cuda, "mri/nufft", 14),
        (_fft_cuda, "oct/fft_regridding", 4),
        (_plane_wave_cuda, "ultrasound/plane_wave", 4),
    ],
)
def test_driver_kernels_work_without_cupy(monkeypatch, dispatch, module, count):
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))

    def resolve(key, name, index):
        assert (key, index) == (module, 3)
        return name

    monkeypatch.setattr(_cuda_driver, "get_kernel", resolve)
    # Bypass the per-device cache to keep mock symbols out of real GPU tests.
    kernels = dispatch._kernels.__wrapped__(3)
    assert len(set(kernels.values())) == count
    if module == "mri/nufft":
        # NVRTC only instantiates templates explicitly requested at compile time.
        assert set(kernels.values()) == set(_cuda_sources.NUFFT)

    monkeypatch.setattr(_cuda_driver, "get_kernel", lambda *args: None)
    assert dispatch._kernels.__wrapped__(3) is None


def test_optional_cuda_failures_only_fall_back_before_launch(monkeypatch):
    def failed(*args):
        raise RuntimeError("driver failure")

    monkeypatch.setattr(_cuda_driver, "get_kernel", failed)
    with pytest.raises(RuntimeError, match="driver failure"):
        _sart_masks._kernels.__wrapped__(1)

    monkeypatch.setattr(_cuda_driver, "get_kernel", lambda *args: None)
    cupy = SimpleNamespace(cuda=SimpleNamespace(Device=nullcontext))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    cupy.RawModule = lambda **kwargs: SimpleNamespace(get_function=failed)
    assert _sart_masks._kernels.__wrapped__(1) is None

    cupy.RawModule = lambda **kwargs: SimpleNamespace(get_function=lambda name: name)
    kernels = _sart_masks._kernels.__wrapped__(1)
    monkeypatch.setattr(_cuda_launch, "launch_raw", failed)
    with pytest.raises(RuntimeError, match="driver failure"):
        kernels["pack"].launch(SimpleNamespace(device_index=1), (1,), (256,), (), ())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_nufft_template_dispatch_on_non_default_stream(monkeypatch, dtype):
    with torch.cuda.stream(torch.cuda.Stream()):
        rng = torch.Generator(device="cuda").manual_seed(591)
        # Non-unit stride selects the templated gather even for complex64.
        grid = torch.randn(3, 12 * 16 * 2, dtype=dtype, device="cuda", generator=rng)[:, ::2]
        if not _nufft_cuda.available(grid, spread=True):
            pytest.skip("Native CUDA resampling unavailable")
        points = torch.rand(59, 2, dtype=grid.real.dtype, device="cuda", generator=rng)
        indices, weights, _ = _nufft._interpolation_stencils((6, 8), points)

        def resample(data, transpose):
            return _nufft._resample(data, indices, weights, (12, 16), 1 << 20, transpose)

        samples = resample(grid, False)
        adjoint = resample(samples, True)
        monkeypatch.setattr(_nufft_cuda, "_kernels", lambda device: None)
        torch.testing.assert_close(samples, resample(grid, False))
        torch.testing.assert_close(adjoint, resample(samples, True))
