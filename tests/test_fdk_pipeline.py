"""Asynchronous input staging, ordered CPU delivery and cancellation."""

import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.core import BlockSource
from tactomo.ct import CTSimulator, ConeBeamGeometry, iter_fdk
from tactomo.ct.reconstruction import _slab_pipeline, _slabs


def _scanner(differentiable=False):
    geometry = ConeBeamGeometry(
        (21, 24, 23), 19, (135, 52), (0.64, 1.1), 380, 250,
        detector_offset=(-0.8, 1.4), angle_endpoint=True, angle_range=(0.7, 0.7 - 1.3 * math.pi),
    )
    return CTSimulator(geometry, layout="BCXYZ",
                       execution=ExecutionConfig(device="cpu", differentiable=differentiable))


def _data():
    gen = torch.Generator().manual_seed(104)
    return torch.randn((1, 2, 19, 52, 135), generator=gen, dtype=torch.float64).transpose(-2, -1)


def test_schedule_is_host_only_and_requires_fixed_data():
    user, gpu = torch.device("cpu"), torch.device("cuda:0")
    data = _data()
    options = (user, (gpu,), 32 << 20)
    assert _slab_pipeline.use_pipeline(data, *options)
    assert _slab_pipeline.use_pipeline(BlockSource.from_array(data), *options)
    assert not _slab_pipeline.use_pipeline(data, user, (user,), 32 << 20)
    assert not _slab_pipeline.use_pipeline(data, gpu, (gpu,), 32 << 20)
    assert not _slab_pipeline.use_pipeline(data, user, (gpu,), 1)
    assert not _slab_pipeline.use_pipeline(data.requires_grad_(), *options)


@pytest.fixture(params=[1, 2])
def devices(request, monkeypatch):
    if torch.cuda.device_count() < request.param:
        pytest.skip("requires one or two GPUs")
    monkeypatch.setattr(_slab_pipeline, "_MIN_PIPELINE_BYTES", 1)
    return [f"cuda:{i}" for i in reversed(range(request.param))]


@pytest.mark.parametrize("mode", ["pinned", "pageable", "tiny"])
def test_streamed_views_and_ordered_delivery(devices, mode, monkeypatch):
    scanner, data = _scanner(), _data()
    if mode == "pageable":
        monkeypatch.setattr(_slab_pipeline, "_try_pinned_buffers", lambda *args: (None,))
    elif mode == "tiny":
        # One complete detector window cannot be staged.
        monkeypatch.setattr(_slab_pipeline, "_MAX_PINNED_UPLOAD_BYTES", 64)
    else:
        # Most view groups require multiple host refills.
        monkeypatch.setattr(_slab_pipeline, "_MAX_PINNED_UPLOAD_BYTES", 135 * 52 * 4)
    observed = []

    def read(key):
        observed.append(key)
        return data[key]

    source = BlockSource(data.shape, read, dtype=data.dtype)
    options = dict(devices=devices, slab_depth=5, workspace_bytes=512 << 10)
    with torch.cuda.stream(torch.cuda.Stream(device=devices[0])):
        current = torch.cuda.current_stream(devices[0])
        results = list(iter_fdk(scanner, source, **options))
        assert current == torch.cuda.current_stream(devices[0])
    assert [z for z, _ in results] == [slice(i, min(23, i + 5)) for i in range(0, 23, 5)]
    assert any(key[-1].stop - key[-1].start < 52 for key in observed)
    assert all(x.device.type == "cpu" for _, x in results)
    assert len({x.data_ptr() for _, x in results}) == len(results)
    actual = torch.cat([value for _, value in results], -1)
    torch.testing.assert_close(actual, scanner.reconstruct(data), atol=1e-5, rtol=1e-4)


def test_cancel_reader_error_and_reuse(devices):
    data, scanner = _data(), _scanner()
    options = dict(devices=devices, slab_depth=3, workspace_bytes=256 << 10)
    sequence = iter_fdk(scanner, data, **options)
    _, first = next(sequence)
    saved = first.clone()
    sequence.close()

    calls = 0

    def fail(key):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic read failure")
        return data[key]

    with pytest.raises(OSError, match="synthetic read"):
        list(iter_fdk(scanner, BlockSource(data.shape, fail), **options))
    for part, result in iter_fdk(scanner, data, **options):
        if part.start == 0:
            torch.testing.assert_close(result, saved)
    torch.testing.assert_close(first, saved)


def test_training_keeps_matching_transpose(devices, monkeypatch):
    def fail(*args):
        raise AssertionError("gradients must use the slab transpose")

    monkeypatch.setattr(_slabs, "pipeline", fail)
    data, scanner = _data().requires_grad_(), _scanner(True)
    parts = iter_fdk(scanner, data, devices=devices, slab_depth=5, workspace_bytes=256 << 10)
    estimate = torch.cat([v for _, v in parts], dim=-1)
    ref = scanner.reconstruct(data)
    grad, = torch.autograd.grad(estimate.square().sum(), data)
    expected, = torch.autograd.grad(ref.square().sum(), data)
    torch.testing.assert_close(grad, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reuse_only_after_close_and_nested_iterators(monkeypatch):
    monkeypatch.setattr(_slab_pipeline, "_MIN_PIPELINE_BYTES", 1)
    scanner, data = _scanner(), _data()
    options = dict(devices="cuda", slab_depth=4, workspace_bytes=256 << 10)
    leases = []
    take = _slab_pipeline._streams

    def acquire(device):
        pair = take(device)
        leases.append(pair)
        return pair

    monkeypatch.setattr(_slab_pipeline, "_streams", acquire)
    outer = iter_fdk(scanner, data, **options)
    _, result = next(outer)
    inner = iter_fdk(scanner, -data, **options)
    _, reverse = next(inner)
    inner.close()
    torch.testing.assert_close(result, -reverse)
    assert leases[0] != leases[1]
    outer.close()
    for _ in range(3):
        other = iter_fdk(scanner, data, **options)
        _, actual = next(other)
        other.close()
        torch.testing.assert_close(actual, result)
        assert leases[-1] == leases[1]
