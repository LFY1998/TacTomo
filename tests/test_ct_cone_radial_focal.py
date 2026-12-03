import importlib.util

import numpy as np
import pytest
import torch

from tactomo.ct import ConeBeamGeometry
from tactomo.ct.kernels import cone
from tactomo.ct.kernels._operators import apply_linear


DEVICES = (
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available() or importlib.util.find_spec("cupy") is None,
            reason="CUDA and CuPy are required",
        ),
    ),
)


@pytest.mark.parametrize("device", DEVICES)
def test_cone_radial_subsource_inside_volume_clips_rays_at_source(device):
    geometry = ConeBeamGeometry(
        volume_size=(8, 6, 5),
        n_angles=4,
        detector_size=(9, 7),
        detector_spacing=(2.4, 2.1),
        source_distance=11.0,
        detector_distance=8.0,
        angle_range=(0.23, 2.31),
        detector_offset=(-0.36, 0.51),
        voxel_size=(0.92, 1.17, 0.88),
    )
    focus_u, focus_v, focus_radial = 1.8, -0.6, 9.2
    angles = geometry.angles.astype(np.float64)
    cosine = torch.as_tensor(np.cos(angles), dtype=torch.float32, device=device)
    sine = torch.as_tensor(np.sin(angles), dtype=torch.float32, device=device)
    plan = cone.make_plan(geometry)
    settings = (
        plan.image_shape,
        plan.detector_shape,
        (*plan.ray_parameters, focus_u, focus_v, focus_radial),
    )

    radial = np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=-1)
    tangent = np.stack((-np.sin(angles), np.cos(angles), np.zeros_like(angles)), axis=-1)
    axial = np.array((0.0, 0.0, 1.0))
    source = (focus_radial - geometry.source_distance) * radial + focus_u * tangent + focus_v * axial
    half_volume = 0.5 * np.multiply(geometry.volume_size, geometry.voxel_size)
    assert np.all(np.abs(source) < half_volume)
    panel_axes = [
        (np.arange(size) - (size - 1) / 2) * spacing + offset
        for size, spacing, offset in zip(
            geometry.detector_size, geometry.detector_spacing, geometry.detector_offset
        )
    ]
    panel = (
        geometry.detector_distance * radial[:, None, None, :]
        + panel_axes[0][None, :, None, None] * tangent[:, None, None, :]
        + panel_axes[1][None, None, :, None] * axial
    )
    source = source[:, None, None, :]
    ray = panel - source
    # The source starts inside the box, so t=0 is the exact entry point.
    distance_to_face = np.where(ray > 0, half_volume, -half_volume) - source
    face_time = np.divide(distance_to_face, ray, out=np.full_like(ray, np.inf), where=ray != 0)
    path = np.minimum(face_time.min(axis=-1), 1.0) * np.linalg.norm(ray, axis=-1)
    ones = torch.ones((1, *geometry.volume_size), device=device)
    measured_path = apply_linear(cone.FOCAL_RAYS, ones, settings, False, cosine, sine)
    expected_path = torch.as_tensor(path[None], dtype=ones.dtype, device=device)
    torch.testing.assert_close(measured_path, expected_path, atol=4e-6, rtol=2e-6)

    torch_generator = torch.Generator(device=device).manual_seed(395)
    volume = torch.randn((2, *geometry.volume_size), device=device, generator=torch_generator, requires_grad=True)
    projection = apply_linear(cone.FOCAL_RAYS, volume, settings, False, cosine, sine)
    cotangent = torch.randn(projection.shape, device=device, generator=torch_generator)
    transpose = apply_linear(cone.FOCAL_RAYS, cotangent, settings, True, cosine, sine)
    torch.testing.assert_close(
        (projection * cotangent).sum(), (volume * transpose).sum(), atol=4e-5, rtol=2e-5
    )
    gradient, = torch.autograd.grad(projection, volume, cotangent)
    torch.testing.assert_close(gradient, transpose, atol=3e-6, rtol=2e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_cone_focal_rays_stay_finite_near_detector_plane(device):
    gap = 1e-21
    geometry = ConeBeamGeometry(
        volume_size=(5, 3, 3),
        n_angles=1,
        detector_size=(3, 1),
        detector_spacing=(1.0, 1.0),
        source_distance=gap,
        detector_distance=gap,
    )
    plan = cone.make_plan(geometry)
    settings = (plan.image_shape, plan.detector_shape, (*plan.ray_parameters, -1.0, 0.0, gap))
    volume = torch.ones((1, *plan.image_shape), device=device, requires_grad=True)
    cosine = torch.ones(1, device=device)
    sine = torch.zeros_like(cosine)
    projection = apply_linear(cone.FOCAL_RAYS, volume, settings, False, cosine, sine)

    # All source-detector segments lie inside the box. The lateral displacements are 0, 1, and 2.
    expected = torch.tensor([gap, 1.0, 2.0], device=device)
    torch.testing.assert_close(projection.flatten(), expected, atol=0.0, rtol=2e-6)
    gradient, = torch.autograd.grad(projection.sum(), volume)
    torch.testing.assert_close(gradient.sum(), expected.sum())
