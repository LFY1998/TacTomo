import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CGLSConfig, CTSimulator, ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def _scanner(geometry_kind, device, config):
    if geometry_kind == "parallel":
        geometry = ParallelBeamGeometry((2, 3), 12, 7, detector_spacing=0.65)
        layout = "BCHW"
    elif geometry_kind == "calibrated-fan":
        ideal = FanBeamGeometry((2, 3), 12, 7, 20.0, 10.0, detector_spacing=0.65)
        vectors = ideal.view_vectors.copy()
        vectors[1, 3] += 0.35
        geometry = FanBeamGeometry.from_vectors(ideal.image_size, ideal.n_detectors, vectors)
        layout = "BCHW"
    else:
        layout = "BCXYZ"
        options = dict(detector_spacing=(0.8, 0.85), source_distance=20.0, detector_distance=10.0)
        if geometry_kind == "circular-cone":
            geometry = ConeBeamGeometry((3, 2, 2), 12, (7, 5), **options)
        else:
            geometry = ConeBeamGeometry.from_helix(
                (3, 2, 2), 24, (7, 5), angle_range=(0.1, 4 * math.pi + 0.1), axial_travel_per_turn=0.8, **options,
            )
    return CTSimulator(
        geometry, layout=layout, execution=ExecutionConfig(device=device, differentiable=True), reconstruction=config,
    )


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("geometry_kind", ["parallel", "calibrated-fan", "circular-cone", "helix"])
def test_weighted_cgls_and_measurement_gradient_match_dense_least_squares(geometry_kind, device):
    penalty = 0.45
    scanner = _scanner(geometry_kind, device, CGLSConfig(max_iterations=32, tolerance=1e-7, regularization=penalty))
    elements = math.prod(scanner.image_shape)
    basis = torch.eye(elements, device=device).reshape(elements, 1, *scanner.image_shape)
    matrix = scanner.project(basis).reshape(elements, -1).mT.double()

    data_shape = (2, 1, *scanner.projection_shape)
    data = torch.linspace(-1.2, 2.3, math.prod(data_shape), device=device).reshape(data_shape)
    weights = torch.linspace(0.2, 1.3, data.numel(), device=device).reshape(data_shape)
    weights.flatten(2)[0, 0, ::4] = 0
    weights.flatten(2)[1, 0, 1::5] = 0
    measured = torch.where(weights > 0, data, float("nan")).requires_grad_()
    weights.requires_grad_()

    result = scanner.reconstruct(measured, weights=weights)

    w = weights.detach().reshape(2, -1).double()
    y = data.reshape(2, -1).double()
    weighted_matrix = w[..., None] * matrix
    hessian = matrix.mT @ weighted_matrix + penalty * torch.eye(elements, dtype=matrix.dtype, device=device)
    rhs = matrix.mT @ (w * y)[..., None]
    expected = torch.linalg.solve(hessian, rhs).reshape_as(result)
    torch.testing.assert_close(result, expected.float(), atol=2e-5, rtol=1e-4)

    probe = torch.linspace(-1.0, 0.45, result.numel(), device=device).reshape_as(result)
    (gradient, weight_gradient) = torch.autograd.grad((result * probe).sum(), (measured, weights), allow_unused=True)
    expected_gradient = weighted_matrix @ torch.linalg.solve(hessian, probe.double().reshape(2, elements, 1))
    torch.testing.assert_close(gradient, expected_gradient.reshape_as(measured).float(), atol=2e-4, rtol=2e-4)
    assert weight_gradient is None


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_cgls_checkpoint_preserves_the_fixed_iteration_result_and_gradient(device):
    kwargs = dict(max_iterations=7, tolerance=0.0, regularization=0.25)
    scanner = _scanner("parallel", device, CGLSConfig(**kwargs))
    checkpointed = _scanner("parallel", device, CGLSConfig(**kwargs, checkpoint_interval=3))
    data = torch.randn((1, 1, *scanner.projection_shape), generator=torch.Generator().manual_seed(247)).to(device)
    data.requires_grad_()
    mask = torch.arange(data.shape[-1], device=device) != 0
    original = scanner.reconstruct(data, weights=mask)
    recomputed = checkpointed.reconstruct(data, weights=mask)
    torch.testing.assert_close(original, recomputed, atol=1e-6, rtol=1e-5)
    original_gradient, = torch.autograd.grad(original.square().sum(), data)
    recomputed_gradient, = torch.autograd.grad(recomputed.square().sum(), data)
    torch.testing.assert_close(original_gradient, recomputed_gradient, atol=1e-6, rtol=1e-5)


def test_zero_masks_and_batched_empty_input_return_the_zero_solution_without_nan():
    scanner = _scanner("parallel", "cpu", CGLSConfig(max_iterations=5, tolerance=0))
    data = torch.full((2, 3, *scanner.projection_shape), float("inf"), requires_grad=True)
    weights = np.zeros(scanner.projection_shape, dtype=np.bool_)
    result = scanner.reconstruct(data, weights=weights)
    assert result.shape == (2, 3, *scanner.image_shape)
    torch.testing.assert_close(result, torch.zeros_like(result))
    gradient, = torch.autograd.grad(result.sum(), data)
    torch.testing.assert_close(gradient, torch.zeros_like(data))
    empty = scanner.reconstruct(data[:0], weights=weights)
    assert empty.shape == (0, 3, *scanner.image_shape)


def test_cgls_scales_small_data_and_supports_numpy_output():
    scanner = CTSimulator(
        ParallelBeamGeometry((2, 3), 10, 8), layout="HW", execution=ExecutionConfig(device="cpu", output="numpy"),
        reconstruction=CGLSConfig(max_iterations=8),
    )
    truth = np.arange(6, dtype=np.float32).reshape(2, 3)
    data = scanner.project(truth)
    ordinary = scanner.reconstruct(data)
    scaled = scanner.reconstruct(data * np.float32(1e-28)) / np.float32(1e-28)
    assert isinstance(scaled, np.ndarray)
    np.testing.assert_allclose(scaled, ordinary, atol=2e-5)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("penalty", [0.0, 0.25])
def test_cgls_is_invariant_to_joint_scaling_of_weights_and_regularization(device, penalty):
    scanner = _scanner("parallel", device, CGLSConfig(max_iterations=12, regularization=penalty))
    image = torch.arange(6.0, device=device).reshape(1, 1, *scanner.image_shape)
    data = scanner.project(image).expand(2, 1, *scanner.projection_shape)
    weights = torch.linspace(0, 1, scanner.projection_shape[-1], dtype=torch.float64, device=device)
    expected = scanner.reconstruct(data, weights=weights)
    for factor in (1e-200, 1e200):
        scaled = _scanner("parallel", device, CGLSConfig(max_iterations=12, regularization=penalty * factor))
        torch.testing.assert_close(scaled.reconstruct(data, weights=weights * factor), expected, atol=2e-5, rtol=2e-5)


def test_cgls_rejects_invalid_weights_and_other_algorithms_do_not_ignore_masks():
    scanner = _scanner("parallel", "cpu", CGLSConfig(max_iterations=4))
    data = torch.ones((1, 1, *scanner.projection_shape))
    wrong_shape = torch.ones((2, *scanner.projection_shape))
    with pytest.raises(ValueError, match="broadcastable"):
        scanner.reconstruct(data, weights=wrong_shape)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        scanner.reconstruct(data, weights=-torch.ones(1))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        scanner.reconstruct(data, weights=torch.tensor(-1e-60, dtype=torch.float64))
    with pytest.raises(ValueError, match="positive weights"):
        scanner.reconstruct(data * float("nan"), weights=torch.ones(1))
    conventional = CTSimulator(scanner.geometry, layout=scanner.layout, execution=scanner.execution)
    with pytest.raises(ValueError, match="require CGLSConfig"):
        conventional.reconstruct(data, weights=torch.ones(1, dtype=torch.bool))


@pytest.mark.parametrize("options", [
    {"max_iterations": 0}, {"tolerance": float("inf")}, {"regularization": -1.0}, {"checkpoint_interval": True},
])
def test_invalid_cgls_configurations_are_rejected(options):
    with pytest.raises(ValueError):
        CGLSConfig(**options)
