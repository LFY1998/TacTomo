"""Known calibration, repeated and missing rays, outlier resistance and rank."""

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry, fit_ct_poses, project_with_poses


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.mark.parametrize("kind", ("parallel", "fan", "helix"))
def test_native_offset_with_missing_channels_and_subsampling(kind, device):
    if kind == "helix":
        geometry = ConeBeamGeometry.from_helix(
            (11, 9, 8), 9, (17, 16), detector_spacing=(1.1, 0.9), source_distance=90.0, detector_distance=52.0,
            axial_travel_per_turn=1.2, angle_range=(0.25, 5.68),
        )
        shape, layout = geometry.volume_size, "BXYZ"
        source, detector, u, v = torch.tensor(geometry.view_vectors, device=device).split(3, dim=-1)
        target = source.new_tensor([0.16, -0.21])

        def poses(p):
            return torch.cat((source, detector + p[0] * u + p[1] * v, u, v), dim=-1)

        calibrated = ConeBeamGeometry.from_vectors(shape, geometry.detector_size, poses(target).cpu().numpy())
    else:
        if kind == "parallel":
            geometry = ParallelBeamGeometry((19, 17), 19, 29, angle_range=(0.17, 2.95))
        else:
            geometry = FanBeamGeometry((19, 17), 19, 29, 101.0, 92.0, angle_range=(0.24, 5.78))
        shape, layout = geometry.img_size_2d, "BHW"
        source, detector, u = torch.tensor(geometry.view_vectors, device=device).split(2, dim=-1)
        target = source.new_tensor([0.23, -0.15])
        sine = torch.tensor(geometry.angles, device=device).sin()

        def poses(p):
            return torch.cat((source, detector + (p[0] + p[1] * sine)[:, None] * u, u), dim=-1)

        calibrated = type(geometry).from_vectors(shape, geometry.n_detectors, poses(target).cpu().numpy())
    scanner = CTSimulator(calibrated, layout=layout, execution=ExecutionConfig(device=device))
    grid = torch.meshgrid(*(torch.linspace(-1, 1, n, device=device) for n in shape), indexing="ij")
    image = torch.exp(-sum((v - 0.1 * j).square() * (j + 3) for j, v in enumerate(grid, 1)))
    images = torch.stack((image, image.flip(-1))).requires_grad_()
    measured = scanner(images).detach().cpu()
    ids = torch.arange(0, measured[0].numel(), 3)
    ids = torch.cat((ids.flip(0), ids[:30]))
    valid = torch.arange(measured.shape[-1]) % 7 != 0
    observations = measured.masked_fill(~valid, torch.nan)
    observations.flatten(1)[:, 1::3] = torch.nan  # unselected, no mask necessary
    initial = torch.zeros(2, device=device, dtype=torch.float64, requires_grad=True)
    result = fit_ct_poses(
        images, geometry, observations.numpy(), initial, poses, layout=layout, weights=valid,
        ray_indices=ids, ray_chunk_size=153, tolerance=1e-5,
    )
    torch.testing.assert_close(result.parameters, target.double(), atol=1e-4, rtol=0)
    assert result.status == "converged" and result.jacobian_rank == 2
    assert result.loss_history[-1] < 1e-6 * result.loss_history[0]
    assert all(a > b for a, b in zip(result.loss_history, result.loss_history[1:]))
    assert not result.parameters.requires_grad and not result.view_vectors.requires_grad
    assert not initial.detach().any() and initial.grad is None and images.grad is None
    heldout = torch.arange(1, measured[0].numel(), 3)
    prediction = project_with_poses(images, geometry, result.view_vectors, layout=layout, ray_indices=heldout)
    torch.testing.assert_close(prediction.cpu(), measured.flatten(1)[:, heldout], atol=1e-4, rtol=2e-5)


def _case(device):
    geometry = FanBeamGeometry((18, 21), 19, 32, 80.0, 56.0, angle_range=(0.21, 5.73))
    y, x = torch.meshgrid(torch.arange(18, device=device), torch.arange(21, device=device), indexing="ij")
    image = torch.exp(-((x - 8).square() + (y - 11).square()).double() / 22)
    source, detector, u = torch.tensor(geometry.view_vectors, device=device).split(2, dim=-1)

    def poses(p):
        return torch.cat((source, detector + p.sum() * u, u), dim=-1)

    def simulate(p):
        return project_with_poses(image, geometry, poses(image.new_tensor([p])), layout="HW")

    return image, geometry, poses, simulate


def test_robust_objective_and_chunking(device):
    image, geometry, poses, simulate = _case(device)
    data, nominal = simulate(0.18), simulate(0.0)
    outliers = (data - nominal).abs().flatten().topk(7).indices
    data.flatten()[outliers] += 5 * (data - nominal).flatten()[outliers].sign()
    weights = torch.linspace(0.5, 1.0, data.shape[-1], device=device)
    options = dict(layout="HW", weights=weights, tolerance=1e-7)
    start = np.zeros(1, dtype=np.float64)
    ordinary = fit_ct_poses(image, geometry, data, start, poses, **options)
    robust = fit_ct_poses(image, geometry, data, start, poses, huber_delta=0.01, **options)
    blocks = fit_ct_poses(image, geometry, data, start, poses, huber_delta=0.01, ray_chunk_size=117, **options)
    residual = torch.nn.functional.huber_loss(nominal, data, delta=0.01, reduction="none")
    expected = (residual * weights.double()).sum() / weights.double().expand_as(data).sum()
    assert robust.loss_history[0] == pytest.approx(float(expected), rel=1e-10)
    assert abs(float(ordinary.parameters) - 0.18) > 0.03
    assert abs(float(robust.parameters) - 0.18) < 0.001
    torch.testing.assert_close(robust.parameters, blocks.parameters, atol=1e-8, rtol=0)
    assert robust.parameters.device == image.device


def test_rank_deficient_or_constant_model_reported(device):
    image, geometry, poses, simulate = _case(device)
    measurements = simulate(0.12)
    with torch.inference_mode():
        result = fit_ct_poses(image, geometry, measurements, image.new_zeros(2), poses, layout="HW")
    assert result.status == "rank_deficient" and result.jacobian_rank == 1
    assert len(result.loss_history) == 1
    fixed = fit_ct_poses(image, geometry, measurements, image.new_zeros(1), lambda p: poses(p * 0), layout="HW")
    assert fixed.status == "rank_deficient" and fixed.jacobian_rank == 0


def test_invalid_calibration_inputs():
    image, geometry, poses, simulate = _case("cpu")
    y = simulate(0.07)
    p = image.new_zeros(1)
    for kwargs, message in (
        ({"weights": torch.zeros_like(y)}, "weights"),
        ({"weights": torch.ones(3)}, "weights"),
        ({"weights": -torch.ones_like(y)}, "weights"),
        ({"weights": torch.full_like(y, torch.inf)}, "weights"),
        ({"ray_indices": torch.tensor([-1])}, "ray_indices"),
        ({"damping": 0}, "damping"),
        ({"huber_delta": float("nan")}, "huber_delta"),
        ({"tolerance": -1}, "tolerance"),
        ({"max_iterations": 0}, "max_iterations"),
        ({"ray_chunk_size": True}, "ray_chunk_size"),
    ):
        with pytest.raises(ValueError, match=message):
            fit_ct_poses(image, geometry, y, p, poses, layout="HW", **kwargs)
    with pytest.raises(ValueError, match="full acquisition"):
        fit_ct_poses(image, geometry, y.flatten(), p, poses, layout="HW")
    with pytest.raises(ValueError, match="measurements"):
        fit_ct_poses(image, geometry, y * torch.nan, p, poses, layout="HW")
    with pytest.raises(ValueError, match="initial"):
        fit_ct_poses(image, geometry, y, p * torch.nan, poses, layout="HW")
