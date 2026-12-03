import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI
from tactomo.mri.tools import extract_cartesian_acs, trajectory_to_cycles_per_pixel


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


@pytest.mark.parametrize("units, options, scale", [
    ("cycles/pixel", {}, (1.0, 1.0)),
    ("rad/pixel", {}, (1 / math.tau, 1 / math.tau)),
    ("cycles/mm", {"pixel_spacing_mm": (1.4, 0.8)}, (1.4, 0.8)),
    ("rad/mm", {"pixel_spacing_mm": (1.4, 0.8)}, (1.4 / math.tau, 0.8 / math.tau)),
    ("cycles/fov", {"image_shape": (6, 9)}, (1 / 6, 1 / 9)),
])
def test_trajectory_units_scale_explicit_row_and_column_axes(units, options, scale):
    xy = np.array([[[0.4, -0.2], [-0.9, 0.7]], [[0.0, 0.0], [2.1, -0.5]]], dtype=np.float64)
    result = trajectory_to_cycles_per_pixel(xy, units=units, order="xy", **options)
    torch.testing.assert_close(result, torch.from_numpy(xy[..., ::-1].copy() * scale))


def test_mri_scanner_trajectory_matches_an_independent_fourier_phase(device):
    spacing = (1.4, 0.8)
    shape = (7, 9)
    # Put an object two rows above and one column right of the centered origin.
    displacement_mm = (-2 * spacing[0], spacing[1])
    xy = torch.tensor([[0.01, 0.3], [1.27, -0.2], [-0.9, 0.7]], dtype=torch.float64, device=device)
    xy.requires_grad_()
    converted = trajectory_to_cycles_per_pixel(xy, units="rad/mm", order="xy", pixel_spacing_mm=spacing)
    gradient, = torch.autograd.grad(converted.sum(), xy)
    expected_grad = xy.new_tensor(spacing[::-1]).expand_as(xy) / math.tau
    torch.testing.assert_close(gradient, expected_grad)

    model = NonCartesianMRI(shape, converted, layout="HW", execution=ExecutionConfig(device=device))
    image = torch.zeros(shape, dtype=xy.dtype, device=device)
    image[shape[0] // 2 - 2, shape[1] // 2 + 1] = 1.0
    phase = -torch.sum(xy.detach() * xy.new_tensor(displacement_mm[::-1]), dim=-1)
    expected = torch.exp(1j * phase) / math.sqrt(math.prod(shape))
    torch.testing.assert_close(model(image), expected)


@pytest.mark.parametrize("shape, acs_shape", [((5, 8), (4, 5)), ((6, 9), (3, 2))])
def test_cartesian_acs_keeps_dc_aligned_and_preserves_batch_coil_axes(device, shape, acs_shape):
    kspace = torch.zeros((2, 3, *shape), dtype=torch.complex128, device=device)
    dc = (shape[0] // 2, shape[1] // 2)
    cropped_dc = (acs_shape[0] // 2, acs_shape[1] // 2)
    kspace[..., dc[0], dc[1]] = 2.0 - 0.1j
    kspace.requires_grad_()
    acs = extract_cartesian_acs(kspace, acs_shape)
    assert acs.shape == (2, 3, *acs_shape) and acs.device == kspace.device
    torch.testing.assert_close(acs[..., cropped_dc[0], cropped_dc[1]], kspace[..., dc[0], dc[1]])
    gradient, = torch.autograd.grad(acs[..., cropped_dc[0], cropped_dc[1]].real.sum(), kspace)
    expected = torch.zeros_like(kspace)
    expected[..., dc[0], dc[1]] = 1.0
    torch.testing.assert_close(gradient, expected)


def test_mri_tools_reject_incomplete_or_invalid_geometry_metadata():
    trajectory = np.zeros((5, 2))
    with pytest.raises(ValueError, match="pixel_spacing_mm"):
        trajectory_to_cycles_per_pixel(trajectory, units="cycles/mm", order="yx")
    with pytest.raises(ValueError, match="image_shape"):
        trajectory_to_cycles_per_pixel(trajectory, units="cycles/fov", order="yx")
    with pytest.raises(ValueError, match="order"):
        trajectory_to_cycles_per_pixel(trajectory, units="cycles/pixel", order="zx")
    with pytest.raises(ValueError, match="finite"):
        trajectory_to_cycles_per_pixel(np.ones((5, 2)) * np.nan, units="cycles/pixel", order="yx")
    with pytest.raises(ValueError, match="fit"):
        extract_cartesian_acs(np.zeros((2, 8, 9)), (9, 9))
