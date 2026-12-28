"""FFT regridding launch selection for private, fully overwritten buffers."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.acceleration import autotune
from tactomo.oct import OCTCalibration, OCTFFTReconstructor, _fft_cuda


def test_small_regridding_chunk_skips_tuning(monkeypatch):
    stream = SimpleNamespace(device_index=0)
    calls = []
    kernel = SimpleNamespace(launch=lambda *args: calls.append(args))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(_fft_cuda, "_kernels", lambda index: {("f32", "prepare"): kernel})
    monkeypatch.setattr(_fft_cuda, "select", lambda *args: pytest.fail("unexpected tuning for small chunk"))
    weight = torch.empty(1023)
    _fft_cuda.CUDARegridding._launch(torch.empty(256, 1023), (), None, weight, False)
    assert len(calls) == 1 and calls[0][:3] == (stream, (1023,), (256,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype,dispersion", [(torch.float32, False), (torch.float64, True)])
def test_regridding_tuning_preserves_nonuniform_fft_and_gradient(tmp_path, monkeypatch, dtype, dispersion):
    if not _fft_cuda.available("cuda"):
        pytest.skip("Native CUDA regridding unavailable")
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path))
    # One tunable chunk with a partial thread block, then a small untuned tail.
    samples, chunk, fft_size = 1025, 257, 1536
    sensor = np.linspace(-1, 1, samples)
    calibration = OCTCalibration(
        7400 + 110 * (sensor + 0.18 * sensor**2),
        background=0.3, dispersion_phase_rad=2 * sensor**2 if dispersion else None,
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        model = OCTFFTReconstructor(
            calibration, fft_size=fft_size, line_chunk_size=chunk,
            execution=ExecutionConfig(device="cuda", differentiable=True),
        )
        raw = torch.randn(chunk + 3, samples, device="cuda", dtype=dtype, requires_grad=True)
        saved = raw.detach().clone()
        baseline = model(raw)
        probe = torch.randn_like(baseline)
        reference, = torch.autograd.grad(baseline, raw, probe)
        with autotune(refresh=True) as decisions:
            output = model(raw)
            gradient, = torch.autograd.grad(output, raw, probe)
        assert torch.equal(output, baseline) and torch.equal(gradient, reference)
        assert torch.equal(raw, saved)
    precision = "f64" if dtype == torch.float64 else "f32"
    assert [choice.kernel for choice in decisions] == [f"oct_prepare_{precision}", f"oct_transpose_{precision}"]
    for choice, fft in zip(decisions, (0, fft_size)):
        assert choice.shape == (chunk, samples, fft, int(dispersion))
        assert choice.configuration["threads"] in (256, 128, 512)
        assert len(choice.timings_ms) == 3
