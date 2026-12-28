"""Verify projection-domain consistency correction on a high-pitch helix."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo.ct import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.tools import HelicalRebinPlan, helical_to_fan_slice, helical_to_parallel_slice


def _line_integrals(origin, direction):
    """Closed-form integrals of an asymmetric, axially varying phantom."""
    direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    output = 0.0
    for center, width, strength in (
        ((-7.5, 4.0, 1.4), (10.1, 10.6, 9.3), 0.021),
        ((19.7, -14.5, 13.0), (6.2, 7.7, 8.4), 0.017),
        ((-12.9, -22.2, -2.1), (4.3, 4.6, 5.8), 0.027),
        ((15.9, 13.3, 18.3), (3.4, 5.8, 5.3), 0.012),
    ):
        offset = (origin - np.asarray(center, dtype=direction.dtype)) / width
        ray = direction / width
        velocity_squared = (ray**2).sum(axis=-1)
        closest = -(offset * ray).sum(axis=-1) / velocity_squared
        squared_distance = ((offset + closest[..., None] * ray)**2).sum(axis=-1)
        output += strength * np.sqrt(math.tau / velocity_squared) * np.exp(-0.5 * squared_distance)
    return output


@pytest.fixture(scope="module")
def high_pitch():
    center = (2.5, -3.0, 5.0)
    source = ConeBeamGeometry.from_helix(
        (96, 96, 89), 480, (96, 40), detector_spacing=(1.62, 2.8), source_distance=100,
        detector_distance=50, axial_travel_per_turn=100, detector_offset=(-0.24, 0.56),
        angle_range=(0.19, 0.19 + 4 * math.tau), volume_center=center,
    )
    fan = FanBeamGeometry(
        (96, 96), 120, 94, 100, 50, detector_spacing=1.62, detector_offset=0.24, image_center=center[:2],
    )
    parallel = ParallelBeamGeometry((96, 96), 60, 94, detector_spacing=0.95, image_center=center[:2])
    vectors = source.view_vectors.reshape(-1, 4, 3)
    sinogram = np.empty((source.n_views, *source.detector_size), dtype=np.float32)
    u, v = (np.arange(count) - middle for count, middle in zip(source.detector_size, source.detector_center))
    for start in range(0, source.n_views, 16):
        source_xyz, panel, u_step, v_step = vectors[start:start + 16].transpose(1, 0, 2)
        source_xyz = source_xyz[:, None, None, :]
        point = panel[:, None, None, :] + u[None, :, None, None] * u_step[:, None, None, :]
        point = point + v[None, None, :, None] * v_step[:, None, None, :]
        sinogram[start:start + len(source_xyz)] = _line_integrals(source_xyz, point - source_xyz)
    return source, fan, parallel, sinogram


def _reference(target, z):
    origin, panel, step = target.view_vectors.reshape(-1, 3, 2).transpose(1, 0, 2)
    u = np.arange(target.n_detectors) - target.detector_center
    points = panel[:, None, :] + u[None, :, None] * step[:, None, :]
    if isinstance(target, FanBeamGeometry):
        position, direction = origin[:, None, :], points - origin[:, None, :]
    else:
        position, direction = points, origin[:, None, :]
    position = np.concatenate((position, np.full((*position.shape[:-1], 1), z)), axis=-1)
    return _line_integrals(position, np.pad(direction, ((0, 0), (0, 0), (0, 1))))


@pytest.mark.parametrize("index", [1, 2], ids=["fan", "parallel"])
def test_consistency_corrects_high_pitch_against_analytic_slice(high_pitch, index):
    source, _, _, samples = high_pitch
    target = high_pitch[index]
    rebin = helical_to_fan_slice if index == 1 else helical_to_parallel_slice
    z = 12.0
    reference = _reference(target, z)
    legacy, legacy_mask = rebin(samples, source, target, z=z, method="cone-linear", return_mask=True)
    result, mask = rebin(samples, source, target, z=z, method="cone-consistency", return_mask=True)

    np.testing.assert_array_equal(mask, legacy_mask)
    assert mask.all()
    legacy_error = np.linalg.norm(legacy - reference) / np.linalg.norm(reference)
    error = np.linalg.norm(result - reference) / np.linalg.norm(reference)
    assert legacy_error > 0.07
    assert error < 0.06
    assert error < 0.65 * legacy_error


def test_consistency_keeps_direct_result_when_both_transverse_edges_are_truncated(high_pitch):
    source, _, target, samples = high_pitch
    crop = 39
    cropped = np.ascontiguousarray(samples[:, crop:-crop, :])
    source = ConeBeamGeometry.from_vectors(
        source.volume_size, cropped.shape[-2:], source.view_vectors, volume_center=source.volume_center,
    )
    target = replace(target, n_detectors=12)
    options = dict(z=12.0, fill_value=0.0, return_mask=True)
    direct, coverage = helical_to_parallel_slice(cropped, source, target, method="cone-linear", **options)
    corrected, corrected_coverage = helical_to_parallel_slice(
        cropped, source, target, method="cone-consistency", **options,
    )
    np.testing.assert_array_equal(corrected_coverage, coverage)
    assert coverage.all()
    np.testing.assert_array_equal(corrected, direct)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_plan_rechecks_air_boundaries_on_strided_scans(high_pitch, device):
    source, _, target, samples = high_pitch
    options = dict(z=12.0, method="cone-consistency")
    plan = HelicalRebinPlan(source, target, ray_chunk_size=2048, device=device, **options)
    for baseline in (0.0, 0.5):
        data = torch.from_numpy(samples).to(device) + baseline
        # Scanners may store detector rows before columns. Preserve the view.
        strided = data.transpose(-1, -2).contiguous().transpose(-1, -2).requires_grad_()
        data.requires_grad_()
        assert not strided.is_contiguous()
        planned = plan(strided)
        direct = helical_to_parallel_slice(data, source, target, **options)
        torch.testing.assert_close(planned, direct)
        grad, = torch.autograd.grad(planned.square().sum(), strided)
        reference_grad, = torch.autograd.grad(direct.square().sum(), data)
        torch.testing.assert_close(grad, reference_grad, atol=1e-6, rtol=1e-5)
        # Adding a pedestal removes air at both edges and disables correction.
        linear = helical_to_parallel_slice(data.detach(), source, target, z=12.0, method="cone-linear")
        if baseline:
            torch.testing.assert_close(planned, linear)
        else:
            assert (planned - linear).abs().max() > 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_plan_samples_a_transposed_panel_without_copying_the_scan(high_pitch):
    source, _, target, samples = high_pitch
    target = replace(target, n_angles=1, n_detectors=17)
    plan = HelicalRebinPlan(source, target, z=12.0, method="cone-linear", device="cuda")
    scan = torch.from_numpy(samples).cuda()
    strided = scan.transpose(-1, -2).contiguous().transpose(-1, -2)
    reference = plan(scan)
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = plan(strided)
    extra = torch.cuda.max_memory_allocated() - baseline
    assert extra < scan.nbytes // 2
    torch.testing.assert_close(result, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_consistency_cuda_preserves_device_and_backward(high_pitch):
    source, _, target, samples = high_pitch
    target = replace(target, n_angles=48)
    cpu = torch.from_numpy(samples)[None, None].to(torch.float64).requires_grad_()
    gpu = cpu.detach().cuda().requires_grad_()
    options = dict(z=12.0, method="cone-consistency", return_mask=True, ray_chunk_size=4096)
    expected, expected_mask = helical_to_parallel_slice(cpu, source, target, **options)
    actual, actual_mask = helical_to_parallel_slice(gpu, source, target, **options)
    assert actual.shape == (1, 1, target.n_views, target.n_detectors)
    assert actual.device == actual_mask.device == gpu.device
    torch.testing.assert_close(actual_mask.cpu(), expected_mask)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-8, rtol=1e-7)

    weighting = torch.linspace(0.4, 1.3, target.n_detectors, dtype=cpu.dtype)
    expected_grad, = torch.autograd.grad((expected * weighting).sum(), cpu)
    loss = (actual * weighting.cuda()).sum()
    actual_grad, = torch.autograd.grad(loss, gpu)
    assert torch.isfinite(actual_grad).all() and actual_grad.abs().sum() > 0
    torch.testing.assert_close(actual_grad.cpu(), expected_grad, atol=1e-7, rtol=1e-6)
    # Positive rescaling preserves the relative air-boundary test, so the
    # directional derivative along the input includes the full correction.
    torch.testing.assert_close((gpu.detach() * actual_grad).sum(), loss.detach(), atol=1e-7, rtol=1e-8)
