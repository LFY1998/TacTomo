import importlib.util
from dataclasses import replace

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ConeBeamGeometry, CTSimulator, FDKConfig
from tactomo.ct.components.filters import FDKFilter
from tactomo.ct.reconstruction import _fdk_streaming


CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("cupy") is None,
    reason="CUDA and CuPy are required",
)


def _geometry():
    return ConeBeamGeometry(
        volume_size=(11, 13, 9),
        n_angles=13,
        detector_size=(15, 12),
        detector_spacing=(0.91, 1.13),
        source_distance=36.4,
        detector_distance=17.8,
        detector_offset=(-0.63, 1.19),
        voxel_size=(0.62, 0.81, 1.17),
        angle_range=(4.9, 0.8),
    )


def _simulator(geometry, device, **kwargs):
    return CTSimulator(
        geometry,
        layout="BCXYZ",
        reconstruction=FDKConfig("hann", **kwargs),
        execution=ExecutionConfig(device=device, differentiable=True),
    )


def _compare(full, streamed, projections):
    reference = full.reconstruct(projections)
    actual = streamed.reconstruct(projections)
    assert actual.device == (
        torch.device("cpu") if streamed.reconstruction_config.offload_output else projections.device
    )
    torch.testing.assert_close(actual, reference.to(actual.device), rtol=3e-5, atol=3e-6)
    _compare_adjoint(reference, actual, projections)


def _compare_adjoint(reference, actual, projections):
    generator = torch.Generator().manual_seed(12)
    test_volume = torch.randn(reference.shape, generator=generator)
    expected_gradient = torch.autograd.grad(reference, projections, test_volume.to(reference.device))[0]
    actual_gradient = torch.autograd.grad(actual, projections, test_volume.to(actual.device))[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=4e-5, atol=5e-6)


@pytest.mark.parametrize(
    ("device", "input_device", "offload"),
    [
        ("cpu", "cpu", False),
        pytest.param("cuda", "cpu", False, marks=CUDA),
        pytest.param("cuda", "cuda", True, marks=CUDA),
    ],
)
def test_streamed_fdk_matches_full_volume_and_gradient(device, input_device, offload, monkeypatch):
    geometry = _geometry()
    generator = torch.Generator().manual_seed(9)
    # Transposing U and V leaves a valid, noncontiguous layout.
    projections = torch.randn((2, 2, 13, 12, 15), generator=generator).to(input_device)
    projections = projections.transpose(-2, -1).requires_grad_()
    original = projections.detach().clone()
    full = _simulator(geometry, device, memory_mode="full")
    streamed = _simulator(
        geometry, device, memory_mode="stream", workspace_bytes=6400, offload_output=offload
    )

    original_launch = _fdk_streaming.launch_fdk_slab
    launched = set()

    def inspect_launch(projection, volume, cosine, sine, plan, a_start, n_angles, z_start, *, transpose=False, **kwargs):
        launched.add((projection.shape[1], volume.shape[-1], transpose))
        return original_launch(
            projection, volume, cosine, sine, plan, a_start, n_angles, z_start, transpose=transpose, **kwargs,
        )

    monkeypatch.setattr(_fdk_streaming, "launch_fdk_slab", inspect_launch)
    _compare(full, streamed, projections)
    assert launched and all(views < 13 for views, _, _ in launched)
    for _, depth, transpose in launched:
        if not transpose and device == input_device and not offload:
            assert depth == geometry.volume_size[-1]
        else:
            assert depth < geometry.volume_size[-1]
    assert {transpose for _, _, transpose in launched} == {True, False}
    torch.testing.assert_close(projections, original, rtol=0, atol=0)


@CUDA
def test_auto_fdk_streams_when_full_volume_exceeds_available_cuda_memory(monkeypatch):
    geometry = _geometry()
    full = _simulator(geometry, "cuda", memory_mode="full")
    auto = _simulator(geometry, "cuda", memory_mode="auto", workspace_bytes=8192)
    data = torch.ones((1, 1, 13, 15, 12), requires_grad=True)

    def fail_full(*args, **kwargs):
        pytest.fail("Full reconstruction should not be attempted under the mocked memory limit")

    monkeypatch.setattr(auto.reconstructor, "_reconstruct_full", fail_full)
    monkeypatch.setattr(_fdk_streaming, "_available_cuda_bytes", lambda device: 24 * 1024)
    _compare(full, auto, data)


@CUDA
def test_auto_fdk_retries_full_allocation_failure(monkeypatch):
    geometry = _geometry()
    full = _simulator(geometry, "cuda", memory_mode="full")
    auto = _simulator(geometry, "cuda", memory_mode="auto", workspace_bytes=8192)
    data = torch.ones((1, 1, 13, 15, 12), requires_grad=True)

    def fail_full(*args, **kwargs):
        raise torch.OutOfMemoryError("simulated allocation failure")

    monkeypatch.setattr(auto.reconstructor, "_reconstruct_full", fail_full)
    _compare(full, auto, data)


@CUDA
def test_auto_fdk_uses_streaming_preference_only_for_large_host_inference(monkeypatch):
    geometry = _geometry()
    auto = _simulator(geometry, "cuda", memory_mode="auto", workspace_bytes=1 << 18)
    generator = torch.Generator().manual_seed(51)
    data = torch.randn((1, 1, *auto.projection_shape), generator=generator, requires_grad=True)
    calls = []
    full, launch_slab = auto.reconstructor._reconstruct_full, _fdk_streaming.launch_fdk_slab

    def dispatch_full(projections):
        calls.append("full")
        return full(projections)

    def dispatch_slab(*args, **kwargs):
        calls.append("stream")
        return launch_slab(*args, **kwargs)

    monkeypatch.setattr(auto.reconstructor, "_reconstruct_full", dispatch_full)
    monkeypatch.setattr(_fdk_streaming, "launch_fdk_slab", dispatch_slab)
    monkeypatch.setattr(_fdk_streaming, "_available_cuda_bytes", lambda device: 1 << 30)
    with torch.no_grad():
        reference = auto.reconstruct(data)
        assert calls == ["full"]
        calls.clear()
        monkeypatch.setattr(_fdk_streaming, "_MIN_HOST_STREAM_BYTES", data.numel() * data.element_size())
        streamed = auto.reconstruct(data)
        assert set(calls) == {"stream"}
    assert streamed.device.type == "cpu"
    torch.testing.assert_close(streamed, reference, rtol=3e-5, atol=3e-6)

    calls.clear()
    differentiable = auto.reconstruct(data)
    assert calls == ["full"] and differentiable.requires_grad
    torch.testing.assert_close(differentiable, reference)


@CUDA
@pytest.mark.parametrize("pinning_available", [True, False])
def test_cpu_offload_pinned_slabs_or_pageable_fallback(pinning_available, monkeypatch):
    geometry = _geometry()
    full = _simulator(geometry, "cuda", memory_mode="full")
    streamed = _simulator(
        geometry, "cuda", memory_mode="stream", offload_output=True, workspace_bytes=9000
    )
    data = torch.randn(1, 2, *streamed.projection_shape, requires_grad=True)
    original = data.detach().clone()
    original_empty = torch.empty
    pin_attempts = 0

    def empty(*shape, **kwargs):
        nonlocal pin_attempts
        if kwargs.get("pin_memory"):
            pin_attempts += 1
            if not pinning_available:
                raise RuntimeError("Simulated unavailable host pinning.")
        return original_empty(*shape, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(_fdk_streaming, "_MIN_PINNED_OFFLOAD_BYTES", 0)
    # The transfer events must follow the caller's current stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        _compare(full, streamed, data)
        assert streamed.reconstruct(data.detach()).is_contiguous()
    assert pin_attempts == (4 if pinning_available else 2)
    torch.testing.assert_close(data, original, rtol=0, atol=0)


@CUDA
@pytest.mark.parametrize("pinning_available", [True, False])
def test_cropped_cpu_offload_preserves_partial_tiles_and_retained_outputs(pinning_available, monkeypatch):
    geometry = replace(
        _geometry(), volume_size=(9, 7, 11), detector_size=(15, 13), detector_spacing=(0.91, 0.9),
        detector_offset=(-0.63, 3.0), voxel_size=(0.62, 0.81, 1.0),
    )
    full = _simulator(geometry, "cuda", memory_mode="full")
    streamed = _simulator(geometry, "cuda", memory_mode="stream", offload_output=True, workspace_bytes=1 << 18)
    batch, channels = 2, 3
    views, nu, nv = streamed.projection_shape
    storage = torch.full((batch, channels, views, nv, 2 * nu), torch.nan, dtype=torch.float64)
    generator = torch.Generator().manual_seed(713)
    payload = torch.randn((batch, channels, views, nv, nu), dtype=storage.dtype, generator=generator)
    payload *= torch.arange(1, 1 + batch * channels).reshape(batch, channels, 1, 1, 1)
    storage[..., 1::2] = payload
    projections = storage[..., 1::2].transpose(-2, -1).requires_grad_()
    assert not projections.is_contiguous()
    untouched = storage.clone()

    choose_tiles = _fdk_streaming._tile_shape
    monkeypatch.setattr(
        _fdk_streaming, "_tile_shape",
        lambda plan, budget, **kwargs: replace(choose_tiles(plan, budget, **kwargs), depth=2),
    )
    monkeypatch.setattr(
        _fdk_streaming, "_detector_tiles",
        lambda nu, nv, padded, budget, view_count, preferred_columns: (min(view_count, 4), min(nv, 5)),
    )
    monkeypatch.setattr(_fdk_streaming, "_slab_major_worthwhile", lambda plan, tiles, windows: True)
    monkeypatch.setattr(_fdk_streaming, "_MIN_PINNED_OFFLOAD_BYTES", 0)
    original_empty = torch.empty
    pin_attempts = 0

    def empty(*shape, **kwargs):
        nonlocal pin_attempts
        if kwargs.get("pin_memory"):
            pin_attempts += 1
            if not pinning_available:
                raise RuntimeError("Simulated unavailable host pinning.")
        return original_empty(*shape, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    launch_slab = _fdk_streaming.launch_fdk_slab
    view_blocks, slab_blocks, detector_windows = set(), set(), set()

    def inspect_launch(projection, volume, cosine, sine, plan, a_start, n_angles, z_start, *, transpose=False, **kwargs):
        if not transpose:
            view_blocks.add((a_start, projection.shape[1]))
            slab_blocks.add((z_start, volume.shape[-1]))
            detector_windows.add((kwargs.get("detector_v_start", 0), projection.shape[-1]))
        return launch_slab(
            projection, volume, cosine, sine, plan, a_start, n_angles, z_start, transpose=transpose, **kwargs,
        )

    monkeypatch.setattr(_fdk_streaming, "launch_fdk_slab", inspect_launch)
    with torch.cuda.stream(torch.cuda.Stream()):
        reference = full.reconstruct(projections)
        actual = streamed.reconstruct(projections)
        assert actual.device.type == "cpu" and actual.is_contiguous()
        snapshot = actual.detach().clone()
        torch.testing.assert_close(snapshot, reference, rtol=3e-5, atol=8e-6)
        # The offset detector misses early slices and partly covers the fourth.
        assert torch.count_nonzero(snapshot[..., :2]) == 0
        assert 0 < torch.count_nonzero(snapshot[..., 3]) < snapshot[..., 3].numel()
        assert torch.count_nonzero(snapshot[..., -1]) > 0

        reversed_sign = streamed.reconstruct(-projections.detach())
        torch.testing.assert_close(reversed_sign, -reference, rtol=3e-5, atol=8e-6)
        torch.testing.assert_close(actual, snapshot, rtol=0, atol=0)
        _compare_adjoint(reference, actual, projections)

    assert any(v_start > 0 and width < nv for v_start, width in detector_windows)
    assert (views - 1, 1) in view_blocks and (0, 4) in view_blocks
    maximum_depth = max(depth for _, depth in slab_blocks)
    assert any(start + depth == geometry.volume_size[-1] and depth < maximum_depth for start, depth in slab_blocks)
    assert pin_attempts == 2
    torch.testing.assert_close(storage, untouched, rtol=0, atol=0, equal_nan=True)


@CUDA
def test_cropped_cpu_offload_restarts_after_partial_resident_allocation_failure(monkeypatch):
    geometry = _geometry()
    full = _simulator(geometry, "cuda", memory_mode="full")
    streamed = _simulator(geometry, "cuda", memory_mode="stream", offload_output=True, workspace_bytes=9000)
    data = torch.randn((1, 2, *streamed.projection_shape), generator=torch.Generator().manual_seed(71))
    attempts = 0

    def fail_after_partial_output(data, output, *args):
        nonlocal attempts
        attempts += 1
        output.fill_(torch.nan)
        raise torch.OutOfMemoryError("Simulated CUDA allocation failure after writing output slabs.")

    monkeypatch.setattr(_fdk_streaming, "_slab_major_worthwhile", lambda plan, tiles, windows: True)
    monkeypatch.setattr(_fdk_streaming, "_stream_output_slabs", fail_after_partial_output)
    with torch.cuda.stream(torch.cuda.Stream()):
        reference = full.reconstruct(data)
        result = streamed.reconstruct(data)
        torch.testing.assert_close(result, reference, rtol=3e-5, atol=3e-6)
    assert attempts == 1


@CUDA
@pytest.mark.parametrize(
    ("layout", "leading", "input_device"),
    [("XYZ", (), "cpu"), ("BXYZ", (2,), "cpu"), ("BCXYZ", (2, 2), "cuda")],
)
def test_fdk_compute_output_preserves_layout_and_input_gradients(layout, leading, input_device, monkeypatch):
    geometry = _geometry()
    execution = ExecutionConfig(device="cuda", differentiable=True)

    def simulator(**kwargs):
        return CTSimulator(
            geometry, layout=layout, execution=execution,
            reconstruction=FDKConfig("hann", **kwargs),
        )

    reference = simulator(memory_mode="full")
    full = simulator(memory_mode="full", output_device="compute")
    streamed = simulator(memory_mode="stream", workspace_bytes=6400, output_device="compute")
    views, nu, nv = reference.projection_shape
    generator = torch.Generator().manual_seed(41)
    storage = torch.randn((*leading, views, nv, nu), dtype=torch.float64, generator=generator).to(input_device)
    projections = torch._neg_view(storage.transpose(-2, -1)).requires_grad_()
    snapshot = storage.clone()
    launch_slab = _fdk_streaming.launch_fdk_slab
    forward_blocks = set()

    def inspect_launch(projection, volume, cosine, sine, plan, a_start, n_angles, z_start, *, transpose=False, **kwargs):
        if not transpose:
            forward_blocks.add((a_start, volume.shape[-1], z_start))
        return launch_slab(
            projection, volume, cosine, sine, plan, a_start, n_angles, z_start, transpose=transpose, **kwargs,
        )

    monkeypatch.setattr(_fdk_streaming, "launch_fdk_slab", inspect_launch)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = reference.reconstruct(projections)
        assert expected.device == projections.device
        on_compute = full.reconstruct(projections)
        actual = streamed.reconstruct(projections)
        assert actual.shape == on_compute.shape == (*leading, *geometry.volume_size)
        assert actual.dtype == on_compute.dtype == torch.float32
        assert actual.device == on_compute.device == streamed.device
        torch.testing.assert_close(on_compute, expected.to(actual.device), rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(actual, on_compute, rtol=3e-5, atol=3e-6)
        _compare_adjoint(on_compute, actual, projections)
    assert len(forward_blocks) > 1
    assert {(depth, start) for _, depth, start in forward_blocks} == {(geometry.volume_size[-1], 0)}
    torch.testing.assert_close(storage, snapshot, rtol=0, atol=0)


@CUDA
@pytest.mark.parametrize("max_pinned_views", [1, 100])
def test_fdk_reuses_pinned_upload_only_after_side_stream_copy(monkeypatch, max_pinned_views):
    geometry = _geometry()
    full = _simulator(geometry, "cuda", memory_mode="full", output_device="compute")
    streamed = _simulator(geometry, "cuda", memory_mode="stream", workspace_bytes=24 << 10, output_device="compute")
    views, nu, nv = streamed.projection_shape
    generator = torch.Generator().manual_seed(29)
    source = torch.randn((2, 2, views, nv, nu), dtype=torch.float64, generator=generator).transpose(-2, -1)
    snapshot = source.clone()
    if _fdk_streaming._try_pinned_buffers(1, 1, streamed.device)[0] is None:
        pytest.skip("Pinned allocations are unavailable")
    monkeypatch.setattr(_fdk_streaming, "_MIN_PINNED_UPLOAD_BYTES", 0)
    monkeypatch.setattr(_fdk_streaming, "_MAX_PINNED_UPLOAD_BYTES", max_pinned_views * nu * nv * 4)
    upload = _fdk_streaming._PinnedViewUpload.upload
    uploads = []
    side = torch.cuda.Stream()

    def inspect_upload(uploader, block):
        assert uploader.buffer.numel() <= max_pinned_views * nu * nv
        if not uploads:
            # Keep the first queued DMA pending while the host reaches the
            # next block. Rewriting the shared buffer before its event would
            # corrupt whichever detector tiles have not yet arrived.
            torch.cuda._sleep(120_000_000)
        uploads.append((uploader.buffer.data_ptr(), block.shape[0]))
        return upload(uploader, block)

    with torch.no_grad(), torch.cuda.stream(side):
        expected = full.reconstruct(source)
        streamed.reconstruct(source)
        monkeypatch.setattr(_fdk_streaming._PinnedViewUpload, "upload", inspect_upload)
        actual = streamed.reconstruct(source)
    side.synchronize()

    assert len({storage for storage, _ in uploads}) == 1
    assert len({count for _, count in uploads}) > 1
    assert max(count for _, count in uploads) > 1
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(source, snapshot, rtol=0, atol=0)


def test_streamed_fdk_validates_workspace_and_filter_layout():
    geometry = _geometry()
    data = torch.ones((1, 1, 13, 15, 12))
    streamed = _simulator(geometry, "cpu", memory_mode="stream", workspace_bytes=1)
    with pytest.raises(ValueError, match="one view, one FFT row"):
        streamed.reconstruct(data)
    with pytest.raises(ValueError, match="requires BCAUV"):
        FDKFilter()(data[0, 0], geometry)
    with pytest.raises(ValueError, match="requires memory_mode"):
        FDKConfig(memory_mode="full", offload_output=True)
    with pytest.raises(ValueError, match="output_device"):
        FDKConfig(output_device="other")
    with pytest.raises(ValueError, match="cannot combine offload_output"):
        FDKConfig(offload_output=True, output_device="compute")
    with pytest.raises(ValueError, match="requires Torch output"):
        CTSimulator(
            geometry,
            layout="BCXYZ",
            reconstruction=FDKConfig(output_device="compute"),
            execution=ExecutionConfig(device="cpu", output="numpy"),
        )


def test_auto_fdk_host_inference_policy_checks_transfer_size_and_memory(monkeypatch):
    geometry = _geometry()
    simulator = _simulator(geometry, "cpu")
    data = torch.empty((1, 1, *simulator.projection_shape), requires_grad=True)
    plan = _fdk_streaming.StreamingFDKPlan(
        geometry, simulator.projector._plan, simulator.reconstructor.filter.filter_type, 24 * 1024,
    )
    compute = torch.device("cuda:0")
    cpu = torch.device("cpu")
    choose_stream = _fdk_streaming.host_fdk_prefers_stream
    monkeypatch.setattr(_fdk_streaming, "_available_cuda_bytes", lambda device: 1 << 30)
    with torch.no_grad():
        assert not choose_stream(data, plan, compute, cpu)

    monkeypatch.setattr(_fdk_streaming, "_MIN_HOST_STREAM_BYTES", data.numel() * data.element_size())
    assert not choose_stream(data, plan, compute, cpu)
    with torch.no_grad():
        assert choose_stream(data, plan, compute, cpu)
        assert not choose_stream(data, plan, compute, compute)
        compact = replace(plan, workspace_bytes=6400)
        assert choose_stream(data, compact, compute, compute)
        assert not choose_stream(data, compact, compute, cpu)
        monkeypatch.setattr(_fdk_streaming, "_available_cuda_bytes", lambda device: 1024)
        assert not choose_stream(data, plan, compute, cpu)
        assert not choose_stream(data, compact, compute, compute)


@CUDA
def test_streamed_backward_respects_cuda_determinism_with_cpu_output():
    simulator = _simulator(_geometry(), "cuda", memory_mode="stream", offload_output=True)
    projections = torch.ones((1, 1, *simulator.projection_shape), requires_grad=True)
    result = simulator.reconstruct(projections)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="nondeterministic CUDA"):
            result.sum().backward()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
