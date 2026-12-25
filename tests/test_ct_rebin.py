"""Check rebinning against physical ray integrals and angular coverage."""

import math
import pickle
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo.ct import FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.tools import PlanarRebinPlan, fan_to_parallel, parallel_to_fan


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def _analytic_projections(geometry):
    first, panel, step = geometry.view_vectors.reshape(-1, 3, 2).transpose(1, 0, 2)
    bins = np.arange(geometry.n_detectors) - geometry.detector_center
    pixels = panel[:, None, :] + bins[None, :, None] * step[:, None, :]
    if isinstance(geometry, FanBeamGeometry):
        origin = first[:, None, :]
        direction = pixels - origin
    else:
        origin = pixels
        direction = first[:, None, :]
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)

    values = 0.0
    for center, scales, strength in [
        ((4.3, -2.1), (1.4, 2.8), 0.9),
        ((-0.8, 1.2), (2.6, 1.2), 0.5),
    ]:
        point = (origin - center) / scales
        ray = direction / scales
        a = (ray**2).sum(-1)
        b = (point * ray).sum(-1)
        c = (point**2).sum(-1)
        values += strength * np.sqrt(math.tau / a) * np.exp(-0.5 * (c - b**2 / a))
    return values


def test_fan_to_parallel_matches_independent_line_integrals():
    fan = FanBeamGeometry(
        (18, 20), 240, 135, 60.0, 40.0, detector_spacing=0.40, detector_offset=0.83,
        image_center=(6.0, -3.0), angle_range=(0.37, 0.37 - math.tau), angle_endpoint=True,
    )
    parallel = ParallelBeamGeometry(
        (18, 20), 121, 75, detector_spacing=0.30, detector_offset=-0.4,
        image_center=(3.0, -1.0), angle_range=(-0.8, -0.8 + math.pi),
    )
    source = _analytic_projections(fan)
    actual, coverage = fan_to_parallel(source, fan, parallel, return_mask=True)
    expected = _analytic_projections(parallel)
    assert isinstance(actual, np.ndarray) and actual.dtype == source.dtype
    assert coverage.dtype == np.bool_ and coverage.all()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.003


def test_parallel_to_fan_matches_independent_line_integrals_through_half_scan():
    parallel = ParallelBeamGeometry(
        (18, 20), 180, 151, detector_spacing=0.30, detector_offset=0.65,
        image_center=(3.0, -1.0), angle_range=(0.6, 0.6 - math.pi),
    )
    fan = FanBeamGeometry(
        (18, 20), 137, 121, 60.0, 40.0, detector_spacing=0.36, detector_offset=0.83,
        image_center=(6.0, -3.0), angle_range=(-1.1, -1.1 + math.tau),
    )
    source = _analytic_projections(parallel)
    actual = parallel_to_fan(source, parallel, fan)
    expected = _analytic_projections(fan)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.006


def test_parallel_half_scan_wraps_to_the_opposite_detector_coordinate():
    parallel = ParallelBeamGeometry(4, 4, 5)
    theta = 7 * math.pi / 8
    fan = FanBeamGeometry(
        4, 1, 1, 30.0, 20.0, angle_range=(theta - math.pi / 2, theta), image_center=(math.cos(theta), math.sin(theta)),
    )
    source = np.arange(4)[:, None] * 10.0 + np.arange(5)
    actual = parallel_to_fan(source, parallel, fan)
    np.testing.assert_allclose(actual, [[0.5 * (source[3, 3] + source[0, 1])]], atol=1e-12)

    # An offset detector only measures positive U. A mirrored first row is
    # necessary for this sample, so the seam cannot be filled by interpolation.
    offset = replace(parallel, detector_offset=2.0)
    actual, coverage = parallel_to_fan(source, offset, fan, fill_value=np.nan, return_mask=True)
    assert np.isnan(actual).all() and not coverage.any()


def test_fan_limited_arc_can_use_conjugate_ray_without_extrapolating():
    fan = FanBeamGeometry(4, 7, 9, 30.0, 20.0, angle_range=(0.2, 1.4))
    row, detector = 3, 7
    alpha = 0.8
    gamma = math.atan((detector - fan.detector_center) / 50.0)
    theta = alpha + gamma + 3 * math.pi / 2
    parallel = ParallelBeamGeometry(
        4, 1, 1, detector_offset=-30.0 * math.sin(gamma), angle_range=(theta, theta + 0.2)
    )
    source = np.arange(7)[:, None] * 10.0 + np.arange(9)
    np.testing.assert_allclose(fan_to_parallel(source, fan, parallel), [[source[row, detector]]], atol=1e-12)
    missing_angle = replace(parallel, angle_range=(0.2, 0.4), detector_offset=0.0)
    with pytest.raises(ValueError, match="1 target rays"):
        fan_to_parallel(source, fan, missing_angle)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_rebinning_keeps_leading_axes_and_gradients_for_only_measured_rays(device):
    fan = FanBeamGeometry(4, 19, 7, 30.0, 20.0)
    parallel = ParallelBeamGeometry(4, 11, 17)
    projections = torch.ones((2, 3, 19, 7), device=device, requires_grad=True, dtype=torch.float64)
    with pytest.raises(ValueError, match="outside the measured sampling grid"):
        fan_to_parallel(projections, fan, parallel)
    output, covered = fan_to_parallel(projections, fan, parallel, fill_value=-2, return_mask=True)
    assert tuple(output.shape) == (2, 3, 11, 17)
    assert covered.device == output.device == projections.device and output.dtype == projections.dtype
    expected_coverage = (torch.arange(17, device=device) - 8).abs() <= 1
    torch.testing.assert_close(covered, expected_coverage.expand(11, -1))
    torch.testing.assert_close(output, torch.where(covered, 1.0, -2.0).to(output.dtype).expand_as(output))
    gradient, = torch.autograd.grad(output.sum(), projections)
    torch.testing.assert_close(gradient.sum(dim=(-2, -1)),
                               gradient.new_full((2, 3), int(covered.sum())))
    assert torch.all(gradient >= 0.0)


def test_rebinning_does_not_silently_interpret_units_or_axis_order():
    fan = FanBeamGeometry(4, 7, 9, 30.0, 20.0)
    parallel = ParallelBeamGeometry(4, 3, 5, detector_spacing=0.3)
    with pytest.raises(ValueError, match="same physical unit"):
        fan_to_parallel(np.zeros((7, 9)), fan, replace(parallel, unit="cm"))
    with pytest.raises(ValueError, match="trailing"):
        fan_to_parallel(np.zeros((9, 7)), fan, parallel)
    with pytest.raises(TypeError, match="dense float"):
        fan_to_parallel(np.zeros((7, 9), dtype=np.int16), fan, parallel)
    calibrated = ParallelBeamGeometry.from_vectors((4, 4), parallel.n_detectors, parallel.view_vectors)
    with pytest.raises(ValueError, match="parameterized"):
        fan_to_parallel(np.zeros((7, 9)), fan, calibrated)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("direction", ["fan", "parallel"])
def test_reused_plan_preserves_outputs_and_gradients_across_precisions(device, direction):
    fan = FanBeamGeometry(5, 16, 9, 30.0, 20.0)
    parallel = ParallelBeamGeometry(5, 13, 11, detector_spacing=0.5)
    if direction == "fan":
        source, target, rebin = fan, parallel, fan_to_parallel
    else:
        source, target, rebin = parallel, fan, parallel_to_fan
    plan = PlanarRebinPlan(source, target)
    generator = torch.Generator(device=device).manual_seed(27)
    for dtype in (torch.float64, torch.float32, torch.float16, torch.float64):
        data = torch.randn((2, source.n_detectors, source.n_views), generator=generator, device=device, dtype=dtype)
        data = data.movedim(-1, -2).requires_grad_()
        expected, expected_mask = rebin(data, source, target, fill_value=-2.0, return_mask=True)
        actual, mask = plan(data, fill_value=-2.0, return_mask=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(mask, expected_mask)
        probe = torch.linspace(0.5, 1.5, actual.numel(), dtype=dtype, device=device).reshape(actual.shape)
        tolerance = 0.002 if dtype == torch.float16 else 2e-6 if dtype == torch.float32 else 1e-12
        expected_gradient, = torch.autograd.grad(expected, data, probe)
        actual_gradient, = torch.autograd.grad(actual, data, probe)
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=tolerance, atol=tolerance)


def test_plan_serialization_and_returned_mask_are_independent():
    fan = FanBeamGeometry(4, 19, 7, 30.0, 20.0)
    parallel = ParallelBeamGeometry(4, 11, 17)
    data = np.ones((19, 7), dtype=np.float64)
    plan = PlanarRebinPlan(fan, parallel)
    with pytest.raises(ValueError, match="outside the measured sampling grid"):
        plan(data)
    expected, mask = plan(data, fill_value=np.nan, return_mask=True)
    expected_mask = mask.copy()
    mask[:] = False
    restored = pickle.loads(pickle.dumps(plan))
    for saved_plan in (plan, restored):
        actual, mask = saved_plan(data, fill_value=-3.0, return_mask=True)
        np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_array_equal(actual, np.where(expected_mask, expected, -3.0))
    with pytest.raises(TypeError, match="as target"):
        PlanarRebinPlan(fan, fan)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("direction", ["fan", "parallel"])
def test_stencil_can_be_prepared_on_cuda_with_same_coverage_and_gradients(direction, monkeypatch):
    fan = FanBeamGeometry(
        16, 53, 31, 38.0, 24.0, detector_spacing=0.51, detector_offset=0.83,
        image_center=(2.6, -1.7), angle_range=(0.37, 0.37 - 1.55 * math.pi), angle_endpoint=True,
    )
    parallel = ParallelBeamGeometry(
        16, 49, 39, detector_spacing=0.39, detector_offset=-0.4,
        image_center=(0.5, -0.6), angle_range=(-0.4, -0.4 + math.pi),
    )
    source, target = (fan, parallel) if direction == "fan" else (parallel, fan)
    reference = PlanarRebinPlan(source, target)
    calls = []
    original = torch.remainder

    def check_angle_wrapping(angles, divisor):
        assert angles.is_cuda and angles.dtype == torch.float64
        calls.append(angles.numel())
        return original(angles, divisor)

    monkeypatch.setattr(torch, "remainder", check_angle_wrapping)
    plan = PlanarRebinPlan(source, target, device="cuda")
    assert calls
    data = torch.randn(
        (2, source.n_angles, source.n_detectors), dtype=torch.float64,
        generator=torch.Generator().manual_seed(61),
    )
    options = dict(fill_value=-10.0, return_mask=True)
    for dtype in (torch.float32, torch.float64):
        cuda_data = data.to(device="cuda", dtype=dtype).requires_grad_()
        expected, expected_mask = reference(cuda_data, **options)
        actual, actual_mask = plan(cuda_data, **options)
        tolerance = 2e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(actual_mask, expected_mask)
        assert actual_mask.any() and not actual_mask.all()
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        gradient, = torch.autograd.grad(actual.sum(), cuda_data)
        expected_gradient, = torch.autograd.grad(expected.sum(), cuda_data)
        torch.testing.assert_close(gradient, expected_gradient, rtol=tolerance, atol=tolerance)

    last_result, last_mask = plan(data, **options)
    restored = pickle.loads(pickle.dumps(plan))
    restored_result, restored_mask = restored(data.numpy(), **options)
    np.testing.assert_array_equal(restored_result, last_result.numpy())
    np.testing.assert_array_equal(restored_mask, last_mask.numpy())


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_plan_warmup_in_inference_mode_preserves_autograd(device):
    fan = FanBeamGeometry(4, 19, 9, 30.0, 20.0)
    parallel = ParallelBeamGeometry(4, 11, 7, detector_spacing=0.5)
    plan = PlanarRebinPlan(fan, parallel)
    data = torch.ones((19, 9), device=device, requires_grad=True)
    with torch.inference_mode():
        plan(data)
    result = plan(data)
    gradient, = torch.autograd.grad(result.sum(), data)
    torch.testing.assert_close(gradient.sum(), gradient.new_tensor(result.numel()))


@pytest.mark.parametrize("prepare_device", ["cpu", "cuda"])
def test_cuda_plan_reuses_stencils_across_streams_after_eviction(prepare_device):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    fan = FanBeamGeometry(4, 19, 9, 30.0, 20.0)
    parallel = ParallelBeamGeometry(4, 11, 7, detector_spacing=0.5)
    first = torch.cuda.Stream()
    second = torch.cuda.Stream()
    with torch.cuda.stream(first):
        plan = PlanarRebinPlan(fan, parallel, device=prepare_device)
        plan(torch.ones((19, 9), device="cuda"))
    with torch.cuda.stream(second):
        data = torch.ones((19, 9), device="cuda", requires_grad=True)
        result = plan(data)
    plan(torch.zeros((19, 9), dtype=torch.float64))
    with torch.cuda.stream(second):
        gradient, = torch.autograd.grad(result.sum(), data)
    second.synchronize()
    torch.testing.assert_close(result, torch.ones_like(result))
    torch.testing.assert_close(gradient.sum(), gradient.new_tensor(result.numel()))
