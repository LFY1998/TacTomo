"""CUDA FDK row-FFT accuracy, transpose, dispatch and memory checks."""

import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig, FilterType
from tactomo.ct.components.filters import FDKFilter
from tactomo.ct.kernels import _fdk_fft


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _geometry(nu, short=False):
    return ConeBeamGeometry(
        (15, 17, 9), 11, (nu, 13), (0.75, 0.81), 2000, 1200,
        detector_offset=(0.41, -0.19), angle_endpoint=True,
        angle_range=(0.25, 0.25 - (4.2 if short else math.tau)),
    )


@pytest.mark.parametrize("nu", [129, 256, 257, 511, 513, 1024, 1025, 2048])
def test_fdk_fused_real_fft_keeps_rows_independent(nu):
    geom = _geometry(nu)
    filt = FDKFilter()
    g = torch.Generator(device="cuda").manual_seed(132)
    x = torch.randn(1, 1, 11, nu, 13, device="cuda", generator=g)
    x[..., 0] = 0
    x[..., 1] = 1e5
    x[..., 2] = 1e-5
    x[..., 3] = 0
    x[..., 4] = -1e6 + 1e5 * x[..., 4]
    original = x.clone()
    result = filt(x, geom)
    reference = filt(x.double(), geom)
    # Measure each V row separately so bright rows cannot hide crosstalk.
    err = (result - reference).flatten(0, 3).norm(dim=0)
    assert (err <= 2e-5 * reference.flatten(0, 3).norm(dim=0)).all()
    assert torch.equal(original, x)


@pytest.mark.parametrize("kind", list(FilterType))
@pytest.mark.parametrize("short", [False, True])
def test_fdk_fused_filter_and_transpose_match_cufft(monkeypatch, kind, short):
    geom = _geometry(321, short)
    calls = []
    fused = _fdk_fft.try_filter

    def observe(*args):
        used = fused(*args)
        calls.append(used)
        return used

    monkeypatch.setattr(_fdk_fft, "try_filter", observe)
    with torch.cuda.stream(torch.cuda.Stream()):
        g = torch.Generator(device="cuda").manual_seed(31)
        data = torch.randn(2, 3, 11, 321, 13, device="cuda", generator=g, requires_grad=True)
        probe = torch.randn(data.shape, device="cuda", generator=g)
        expected = FDKFilter(kind, workspace_bytes=1)(data, geom)
        reference, = torch.autograd.grad(expected, data, probe)
        actual = FDKFilter(kind)(data, geom)
        gradient, = torch.autograd.grad(actual, data, probe)
        assert calls == [False, False, True, True]
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(gradient, reference, rtol=2e-5, atol=2e-6)
        lhs = (actual.double() * probe).sum()
        rhs = (gradient.double() * data).sum()
        assert (lhs - rhs).abs() <= actual.double().norm() * probe.double().norm() * 2e-7


def test_fdk_fused_filter_falls_back_for_strided_inputs_and_missing_module(monkeypatch):
    geom = _geometry(256)
    data = torch.randn((2, 1, 11, 13, 256), device="cuda").transpose(-2, -1)
    reference = FDKFilter()(data, geom)
    monkeypatch.setattr(_fdk_fft, "_kernels", lambda device, n: None)
    torch.testing.assert_close(FDKFilter()(data.contiguous(), geom), reference)


def test_fdk_full_fused_matches_streamed_reconstruction_and_gradient():
    geom = _geometry(213, short=True)
    options = dict(layout="XYZ", execution=ExecutionConfig(device="cuda", differentiable=True))
    full = CTSimulator(geom, reconstruction=FDKConfig(memory_mode="full"), **options)
    stream = CTSimulator(
        geom, reconstruction=FDKConfig(memory_mode="stream", workspace_bytes=256 * 1024), **options,
    )
    g = torch.Generator(device="cuda").manual_seed(71)
    x = torch.randn(11, 213, 13, device="cuda", generator=g, requires_grad=True)
    probe = torch.randn(geom.volume_size, device="cuda", generator=g)
    actual, reference = full.reconstruct(x), stream.reconstruct(x)
    torch.testing.assert_close(actual, reference, rtol=3e-5, atol=4e-6)
    gradient, = torch.autograd.grad(actual, x, probe)
    expected, = torch.autograd.grad(reference, x, probe)
    torch.testing.assert_close(gradient, expected, rtol=4e-5, atol=6e-6)


def test_fdk_tuned_gather_and_graph_replay_leave_inputs_untouched():
    from tactomo.core._tuning import autotune

    geom = _geometry(189)
    model = CTSimulator(
        geom, layout="XYZ", execution=ExecutionConfig(device="cuda"),
        reconstruction=FDKConfig(memory_mode="full"),
    )
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        data = torch.randn(11, 189, 13, device="cuda")
        original = data.clone()
        reference = model.reconstruct(data)
        with autotune(refresh=True) as records:
            tuned = model.reconstruct(data)
        assert any(r.kernel == "cone_fdk" and len(r.timings_ms) == 4 for r in records)
        assert torch.equal(tuned, reference)
        assert torch.equal(data, original)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = model.reconstruct(data)
        data.neg_()
        graph.replay()
        torch.testing.assert_close(captured, -reference, rtol=1e-5, atol=1e-6)
