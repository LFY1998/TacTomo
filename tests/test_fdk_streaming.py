import importlib.util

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

    def inspect_launch(projection, volume, cosine, sine, plan, a_start, n_angles, z_start, *, transpose):
        launched.add((projection.shape[1], volume.shape[-1], transpose))
        return original_launch(
            projection, volume, cosine, sine, plan, a_start, n_angles, z_start, transpose=transpose
        )

    monkeypatch.setattr(_fdk_streaming, "launch_fdk_slab", inspect_launch)
    _compare(full, streamed, projections)
    assert launched and all(views < 13 and depth < 9 for views, depth, _ in launched)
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


def test_streamed_fdk_validates_workspace_and_filter_layout():
    geometry = _geometry()
    data = torch.ones((1, 1, 13, 15, 12))
    streamed = _simulator(geometry, "cpu", memory_mode="stream", workspace_bytes=1)
    with pytest.raises(ValueError, match="one view, one FFT row, and one Z plane"):
        streamed.reconstruct(data)
    with pytest.raises(ValueError, match="requires BCAUV"):
        FDKFilter()(data[0, 0], geometry)
    with pytest.raises(ValueError, match="requires memory_mode"):
        FDKConfig(memory_mode="full", offload_output=True)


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
