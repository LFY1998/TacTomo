import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.core import LinearImagingSystem
from tactomo.mri import CartesianMRI


DEVICES = (
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
)


def test_constant_image_maps_to_centered_dc():
    mri = CartesianMRI((5, 8), layout="HW", execution=ExecutionConfig(device="cpu"))
    image = torch.full(mri.image_shape, 1.25, dtype=torch.float32)
    expected = torch.zeros(mri.measurement_shape, dtype=torch.complex64)
    expected[2, 4] = 1.25 * math.sqrt(40)
    assert isinstance(mri, LinearImagingSystem)
    torch.testing.assert_close(mri(image), expected)
    torch.testing.assert_close(mri.reconstruct(expected), image.to(torch.complex64))


def test_offset_impulse_has_analytic_phase_on_centered_grid():
    height, width = 7, 6
    mri = CartesianMRI((height, width), layout="HW", execution=ExecutionConfig(device="cpu"))
    offset_row, offset_col = 1, -2
    image = torch.zeros((height, width), dtype=torch.complex128)
    image[height // 2 + offset_row, width // 2 + offset_col] = 1.2 - 0.8j
    k_row = torch.arange(height, dtype=torch.float64) - height // 2
    k_col = torch.arange(width, dtype=torch.float64) - width // 2
    phase = -2j * math.pi * (k_row[:, None] * offset_row / height + k_col * offset_col / width)
    expected = (1.2 - 0.8j) * phase.exp() / math.sqrt(height * width)
    torch.testing.assert_close(mri.simulate(image), expected, rtol=1e-13, atol=1e-13)


def test_dc_only_acquisition_zero_fills_other_coefficients():
    shape = (5, 6)
    sampling_mask = torch.zeros(shape, dtype=torch.int32)
    sampling_mask[2, 3] = 1
    mri = CartesianMRI(shape, sampling_mask=sampling_mask, execution=ExecutionConfig(device="cpu"))
    sampling_mask.fill_(0)

    image = torch.arange(2 * 3 * 5 * 6, dtype=torch.float32).reshape(2, 3, *shape)
    measurements = mri(image)
    expected_measurements = torch.zeros_like(measurements)
    expected_measurements[..., 2, 3] = image.sum(dim=(-2, -1)) / math.sqrt(30)
    torch.testing.assert_close(measurements, expected_measurements)

    measurements[..., 0, 1] = complex(float("nan"), 1)
    expected_reconstruction = image.mean(dim=(-2, -1), keepdim=True).expand_as(image).to(torch.complex64)
    torch.testing.assert_close(mri.reconstruct(measurements), expected_reconstruction)


@pytest.mark.parametrize("device", DEVICES)
def test_complex_adjoint_and_autograd(device):
    shape = (5, 7)
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[:, ::2] = True
    mask[2, :] = True
    mri = CartesianMRI(
        shape, sampling_mask=mask, execution=ExecutionConfig(device=device, differentiable=True)
    )
    generator = torch.Generator(device=device).manual_seed(7)
    image = torch.randn((2, 3, 7, 5), generator=generator, device=device, dtype=torch.complex128)
    image = image.transpose(-1, -2).requires_grad_()
    measurement_weights = torch.randn(
        (2, 3, *shape), generator=generator, device=device, dtype=torch.complex128
    )
    measured = mri(image)
    adjoint = mri.adjoint(measurement_weights)
    torch.testing.assert_close(
        torch.vdot(measured.flatten(), measurement_weights.flatten()),
        torch.vdot(image.flatten(), adjoint.flatten()),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        torch.autograd.grad(measured, image, measurement_weights)[0],
        adjoint,
        rtol=1e-12,
        atol=1e-12,
    )


def test_numpy_complex_round_trip_with_negative_strides():
    original = np.arange(35, dtype=np.float64).reshape(5, 7).astype(np.complex128)
    original += (original / 7) * 1j
    image = original[::-1, :]
    mri = CartesianMRI((5, 7), layout="HW", execution=ExecutionConfig(device="cpu", output="numpy"))
    kspace = mri(image)
    assert isinstance(kspace, np.ndarray)
    assert kspace.dtype == np.complex128
    np.testing.assert_allclose(mri.reconstruct(kspace), image, rtol=1e-12, atol=1e-12)


def test_execution_policy_and_layout_validation():
    with pytest.raises(ValueError, match="layout"):
        CartesianMRI((5, 7), layout="BHW")
    with pytest.raises(ValueError, match="two positive integers"):
        CartesianMRI((5, True))
    with pytest.raises(ValueError, match="only zeros and ones"):
        CartesianMRI((5, 7), sampling_mask=torch.full((5, 7), 0.5))
    with pytest.raises(ValueError, match="sampling_mask.*shape"):
        CartesianMRI((5, 7), sampling_mask=torch.ones(7, 5, dtype=torch.bool))

    mri = CartesianMRI((5, 7), execution=ExecutionConfig(device="cpu"))
    with pytest.raises(ValueError, match="Image in BCHW layout"):
        mri(torch.zeros(5, 7))
    image = torch.zeros((0, 1, 5, 7), dtype=torch.float16, requires_grad=True)
    result = mri(image)
    assert result.shape == image.shape
    assert result.dtype == torch.complex64
    assert not result.requires_grad


def test_torch_compile_fullgraph_training():
    mri = CartesianMRI(
        (5, 6), sampling_mask=torch.eye(5, 6, dtype=torch.bool),
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    compiled = torch.compile(mri, backend="aot_eager", fullgraph=True)
    image = torch.randn(1, 2, 5, 6, requires_grad=True)
    initial = image.detach().clone()
    optimizer = torch.optim.SGD([image], lr=0.1)
    result = compiled(image)
    torch.testing.assert_close(result, mri(image))
    result.abs().square().mean().backward()
    optimizer.step()
    assert not torch.equal(image.detach(), initial)
