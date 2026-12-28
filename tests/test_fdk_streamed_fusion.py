"""Check fused row filtering inside the bounded-memory FDK schedules."""

from dataclasses import replace

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig
from tactomo.ct.components.filters import _filter_fdk_block
from tactomo.ct.kernels import _fdk_fft
from tactomo.ct.reconstruction import _fdk_streaming as streaming


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_streamed_schedule_checks_kernel_availability_per_device(monkeypatch):
    monkeypatch.setattr(_fdk_fft, "_kernels", lambda index, n: {} if (index, n) == (1, 512) else None)
    supported = streaming._preferred_columns(321, torch.device("cuda:1"))
    fallback = streaming._preferred_columns(321, torch.device("cuda:0"))
    assert supported < fallback == streaming._preferred_columns(321, torch.device("cpu"))
    assert fallback == streaming._preferred_columns(128, torch.device("cuda:1"))
    for preferred in (supported, fallback):
        views, columns = streaming._detector_tiles(321, 317, 1024, 16 << 20, 73, preferred)
        per_view = 8 * 321 * 317 + 16 * 321 + columns * 1024 * streaming._FFT_BYTES_PER_SAMPLE
        assert views * per_view <= 16 << 20


@cuda
@pytest.mark.parametrize("offload", [False, True])
def test_streamed_fdk_fuses_cropped_windows_and_transpose(monkeypatch, offload):
    geometry = ConeBeamGeometry(
        (21, 19, 17), 11, (257, 59), (0.81, 0.75), 540, 320,
        angle_range=(0.4, -4.1), angle_endpoint=True, detector_offset=(-0.68, 2.13),
    )
    options = dict(layout="BCXYZ", execution=ExecutionConfig(device="cuda", differentiable=True))
    config = FDKConfig("hann", memory_mode="stream", workspace_bytes=1 << 20, offload_output=offload)
    model = CTSimulator(geometry, reconstruction=config, **options)
    full = CTSimulator(geometry, reconstruction=FDKConfig("hann", memory_mode="full"), **options)
    rng = torch.Generator().manual_seed(613)
    device = "cpu" if offload else "cuda"
    x = torch.randn(1, 2, 11, 59, 257, generator=rng).to(device).transpose(-1, -2).requires_grad_()
    original = x.detach().clone()
    probe = torch.randn(1, 2, 21, 19, 17, generator=rng).to(device)
    # Independent cuFFT reference with neither detector cropping nor view tiling.
    with monkeypatch.context() as patch:
        patch.setattr(_fdk_fft, "_kernels", lambda *args: None)
        reference = full.reconstruct(x)
        expected, = torch.autograd.grad(reference, x, probe)

    tile_shape, try_filter = streaming._tile_shape, _fdk_fft.try_filter
    calls = []

    def observe(projections, output, cosine, redundancy, ramp, transpose, workspace, table):
        used = try_filter(projections, output, cosine, redundancy, ramp, transpose, workspace, table)
        calls.append((transpose, projections.shape[-1], used))
        return used

    # Leave an angular tail and make the fallback use several column groups.
    monkeypatch.setattr(streaming, "_detector_tiles", lambda *args: (3, 2))
    monkeypatch.setattr(streaming, "_slab_major_worthwhile", lambda *args: True)
    monkeypatch.setattr(
        streaming, "_tile_shape",
        lambda *args, **kwargs: replace(tile_shape(*args, **kwargs), depth=2),
    )
    monkeypatch.setattr(_fdk_fft, "try_filter", observe)
    result = model.reconstruct(x)
    gradient, = torch.autograd.grad(result, x, probe)
    assert all(used for _, _, used in calls)
    assert {transpose for transpose, _, _ in calls} == {False, True}
    assert any(width < 59 for _, width, _ in calls) == offload
    assert torch.equal(x, original)
    torch.testing.assert_close(result, reference, atol=4e-6, rtol=3e-5)
    torch.testing.assert_close(gradient, expected, atol=6e-6, rtol=4e-5)


@cuda
@pytest.mark.parametrize("transpose", [False, True])
def test_one_fft_row_budget_does_not_allocate_twiddles(monkeypatch, transpose):
    x = torch.randn(1, 1, 1, 179, 5, device="cuda")
    cosine = torch.rand(5, 179, device="cuda")
    weight = torch.tensor(0.5, device="cuda")
    ramp = torch.rand(257, device="cuda")
    monkeypatch.setattr(_fdk_fft, "twiddles", lambda *args: pytest.fail("exceeded row budget"))
    actual = streaming._filter_views(x, cosine, weight, ramp, 1, transpose)
    reference = _filter_fdk_block(x, cosine, weight, ramp, transpose)
    torch.testing.assert_close(actual, reference)


@cuda
def test_fused_window_uses_at_most_the_planned_column_workspace():
    x = torch.randn(1, 1, 4, 513, 141, device="cuda")
    cosine = torch.rand(141, 513, device="cuda")
    weight = torch.tensor(0.5, device="cuda")
    ramp = torch.rand(1025, device="cuda")
    columns = 1
    workspace = x.shape[2] * columns * 2048 * streaming._FFT_BYTES_PER_SAMPLE
    streaming._filter_views(x, cosine, weight, ramp, columns, False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = streaming._filter_views(x, cosine, weight, ramp, columns, False)
    torch.cuda.synchronize()
    growth = torch.cuda.max_memory_allocated() - before
    assert growth <= result.numel() * result.element_size() + workspace
