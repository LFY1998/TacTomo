import numpy as np
import pytest
import torch

from tactomo.ct import FanBeamGeometry
from tactomo.ct.kernels import _planar
from tactomo.ct.kernels._operators import apply_linear


def _box_path_lengths(geometry, focus_u, focus_radial):
    """Clip each physical source-to-cell line segment to the uniform image."""
    angles = geometry.angles.astype(np.float64)
    radial = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    tangent = np.stack((-radial[:, 1], radial[:, 0]), axis=-1)
    detector_u = (
        (np.arange(geometry.n_detectors) - geometry.detector_center) * geometry.detector_spacing
        + geometry.detector_offset
    )
    detector = geometry.detector_distance * radial[:, None] + detector_u[None, :, None] * tangent[:, None]
    source = (focus_radial - geometry.source_distance) * radial + focus_u * tangent
    direction = detector - source[:, None]
    half_box = 0.5 * np.array(geometry.img_size_2d[::-1]) * geometry.pixel_size
    entry = np.zeros(direction.shape[:-1])
    exit = np.ones_like(entry)
    for axis in range(2):
        coordinate = source[:, None, axis]
        speed = direction[..., axis]
        varies = speed != 0
        boundary = np.divide(-half_box[axis] - coordinate, speed, where=varies, out=np.zeros_like(speed))
        other = np.divide(half_box[axis] - coordinate, speed, where=varies, out=np.ones_like(speed))
        entry = np.maximum(entry, np.minimum(boundary, other))
        exit = np.minimum(exit, np.maximum(boundary, other))
        exit = np.where(~varies & (np.abs(coordinate) > half_box[axis]), 0.0, exit)
    return np.maximum(exit - entry, 0.0) * np.linalg.norm(direction, axis=-1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(("focus_u", "focus_radial"), [(-2.4, -6.0), (2.1, 8.4)])
def test_inclined_fan_ray_lengths_and_linear_transforms(device, focus_u, focus_radial):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cupy")
    geometry = FanBeamGeometry(
        (9, 11), 7, 19, 11.8, 9.3, 1.7,
        angle_range=(0.13, 2.83), detector_offset=0.43, pixel_size=0.8,
    )
    plan = _planar.make_plan(geometry)
    angles = torch.as_tensor(geometry.angles, device=device)
    cosine, sine = angles.cos(), angles.sin()
    settings = (
        plan.image_shape, plan.detector_shape,
        (*plan.ray_parameters, focus_u / geometry.pixel_size, focus_radial / geometry.pixel_size),
    )

    def project(data):
        return apply_linear(_planar.FOCAL_RAYS, data, settings, False, cosine, sine)

    paths = _box_path_lengths(geometry, focus_u, focus_radial)
    assert np.max(np.abs(paths - _box_path_lengths(geometry, focus_u, 0.0))) > 1.0
    torch.testing.assert_close(
        project(torch.ones((1, *plan.image_shape), device=device))[0],
        torch.as_tensor(paths, device=device, dtype=torch.float32),
        rtol=3e-6, atol=1.5e-5,
    )

    generator = torch.Generator(device=device).manual_seed(45)
    image = torch.randn((2, *plan.image_shape), device=device, generator=generator, requires_grad=True)
    direction = torch.randn(image.shape, device=device, generator=generator)
    primal, tangent = torch.func.jvp(project, (image,), (direction,))
    probe = torch.randn(primal.shape, device=device, generator=generator)
    transposed = apply_linear(_planar.FOCAL_RAYS, probe, settings, True, cosine, sine)
    gradient, = torch.autograd.grad(primal, image, probe)
    torch.testing.assert_close(tangent, project(direction))
    torch.testing.assert_close(gradient, transposed)
    torch.testing.assert_close(
        torch.sum(tangent * probe, dtype=torch.float64),
        torch.sum(direction * transposed, dtype=torch.float64),
        rtol=2e-6, atol=5e-6,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inclined_fan_near_detector_plane_retains_finite_path_lengths(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cupy")
    geometry = FanBeamGeometry((3, 5), 1, 3, 1e-21, 1e-21, 1.0)
    plan = _planar.make_plan(geometry)
    image = torch.ones((1, *plan.image_shape), device=device)
    cosine, sine = torch.ones(1, device=device), torch.zeros(1, device=device)
    settings = (plan.image_shape, plan.detector_shape, (*plan.ray_parameters, -1.0, 1e-21))
    projection = apply_linear(_planar.FOCAL_RAYS, image, settings, False, cosine, sine)
    torch.testing.assert_close(projection, image.new_tensor([[[0.0, 1.0, 2.0]]]), rtol=0, atol=1e-7)
