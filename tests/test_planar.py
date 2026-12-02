import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import FanBeamGeometry, FanBeamProjector, ParallelBeamGeometry, ParallelBeamProjector
from tactomo.ct.reconstruction.analytical import FBPReconstructor


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
        pytest.importorskip("cupy")
    return torch.device(request.param)


@pytest.mark.parametrize("fan", [False, True])
def test_axis_aligned_ray_traverses_the_whole_rectangular_image(device, fan):
    if fan:
        geometry = FanBeamGeometry((5, 3), 4, 7, 25.0, 15.0, pixel_size=0.7)
        projector = FanBeamProjector(geometry, layout="HW", execution=ExecutionConfig(device=device))
        expected = torch.tensor([2.1, 3.5, 2.1, 3.5], device=device)
    else:
        geometry = ParallelBeamGeometry((5, 3), 2, 7, pixel_size=0.7)
        projector = ParallelBeamProjector(geometry, layout="HW", execution=ExecutionConfig(device=device))
        expected = torch.tensor([3.5, 2.1], device=device)
    projections = projector(torch.ones(5, 3, device=device))
    torch.testing.assert_close(projections[:, 3], expected)


@pytest.mark.parametrize("fan", [False, True])
def test_projection_and_analytical_adjoint(device, fan):
    params = dict(image_size=(13, 17), n_angles=19, n_detectors=29, detector_offset=0.37)
    if fan:
        geometry = FanBeamGeometry(source_distance=30.0, detector_distance=20.0, **params)
        projector = FanBeamProjector(geometry, execution=ExecutionConfig(device=device, differentiable=True))
    else:
        geometry = ParallelBeamGeometry(**params)
        projector = ParallelBeamProjector(geometry, execution=ExecutionConfig(device=device, differentiable=True))
    generator = torch.Generator(device).manual_seed(42)
    image = torch.randn((2, 1, 17, 13), generator=generator, device=device).transpose(-2, -1)
    image.requires_grad_()
    rays = torch.randn((2, 1, 19, 29), generator=generator, device=device, requires_grad=True)

    loss = (projector(image) * rays).sum()
    expected_gradient = projector.adjoint(rays)
    torch.testing.assert_close(loss, (image * expected_gradient).sum(), atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(loss, image)[0], expected_gradient)

    reconstructor = FBPReconstructor(projector)
    reconstruction = reconstructor.reconstruct(rays)
    probe = image.detach()
    grad = torch.autograd.grad((reconstruction * probe).sum(), rays)[0]
    torch.testing.assert_close((grad * rays).sum(), (reconstruction * probe).sum(), atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("acquisition", ["parallel", "fan_full", "fan_short_reverse"])
def test_fbp_recovers_an_offaxis_disk_amplitude(device, acquisition):
    height, width = 40, 48
    center_x, center_y, radius = 3.2, -2.6, 9.0
    if acquisition == "parallel":
        geometry = ParallelBeamGeometry((height, width), 360, 161, detector_spacing=0.36)
        projector = ParallelBeamProjector(geometry, layout="HW", execution=ExecutionConfig(device=device))
    else:
        angle_range = (0.0, 2 * math.pi) if acquisition == "fan_full" else (math.pi + 0.90, 0.0)
        geometry = FanBeamGeometry(
            (height, width), 360, 225, 44.0, 28.0, detector_spacing=0.29,
            detector_offset=1.3, angle_range=angle_range,
        )
        projector = FanBeamProjector(geometry, layout="HW", execution=ExecutionConfig(device=device))

    u = (
        torch.arange(geometry.n_detectors, device=device) - geometry.detector_center
    ) * geometry.detector_spacing + geometry.detector_offset
    c = projector.angles_cos[:, None]
    s = projector.angles_sin[:, None]
    if acquisition == "parallel":
        distance = u - (center_x * c + center_y * s)
    else:
        dsd = geometry.source_distance + geometry.detector_distance
        gamma = torch.atan(u / dsd)
        distance = (
            (center_x * c + center_y * s + geometry.source_distance) * gamma.sin()
            - (-center_x * s + center_y * c) * gamma.cos()
        )
    sinogram = 2.0 * (radius**2 - distance.square()).clamp_min(0.0).sqrt()
    saved = sinogram.clone()

    with torch.inference_mode():
        image = FBPReconstructor(projector).reconstruct(sinogram)

    x = torch.arange(width, device=device) - (width - 1) * 0.5
    y = torch.arange(height, device=device) - (height - 1) * 0.5
    distance_squared = (x[None, :] - center_x).square() + (y[:, None] - center_y).square()
    core = image[distance_squared < (radius * 0.65) ** 2]
    background = image[(distance_squared > (radius + 3.0) ** 2) & (distance_squared < 15.0**2)]
    assert core.mean().item() == pytest.approx(1.0, abs=0.02)
    assert background.abs().mean().item() < 0.02
    torch.testing.assert_close(sinogram, saved, rtol=0, atol=0)


def test_filter_cache_can_be_reused_after_inference_mode(device):
    geometry = ParallelBeamGeometry(10, 16, 23)
    projector = ParallelBeamProjector(geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    reconstructor = FBPReconstructor(projector)
    sinogram = torch.ones(16, 23, device=device)
    with torch.inference_mode():
        expected = reconstructor.reconstruct(sinogram)
    sinogram.requires_grad_()
    result = reconstructor.reconstruct(sinogram)
    torch.testing.assert_close(result, expected)
    result.square().sum().backward()
    assert torch.isfinite(sinogram.grad).all()
