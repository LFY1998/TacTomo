"""Differentiable MRI trajectories, coil maps and bounded-memory replay."""

import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI, encode_with_trajectory


DEVICES = ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["direct", "nufft"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_trainable_matches_fixed_and_replay(device, backend, dtype):
    torch.manual_seed(84)
    shape = (7, 10)
    image = torch.randn((2, 1, 7, 20), dtype=dtype, device=device)[..., ::2].requires_grad_()
    coils = torch.randn((3, *shape), dtype=dtype, device=device).conj().requires_grad_()
    points = torch.rand((19, 2), dtype=image.real.dtype, device=device) - 0.5
    points[0] = 0
    points[1] = -0.5
    points[-1] = points[3]
    points.requires_grad_()
    fixed = NonCartesianMRI(
        shape, points, coil_sensitivities=coils, backend=backend, execution=ExecutionConfig(device=device),
    )
    expected = fixed(image)
    probe = torch.randn_like(expected)
    kwargs = dict(backend=backend, coil_sensitivities=coils)
    output = encode_with_trajectory(image, points, checkpoint=False, **kwargs)
    replay = encode_with_trajectory(image, points, workspace_bytes=4096, coil_batch_size=2, **kwargs)
    options = dict(rtol=4e-5, atol=8e-6) if dtype == torch.complex64 else dict(rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(output, expected, **options)
    torch.testing.assert_close(output[..., -1], output[..., 3], **options)
    torch.testing.assert_close(replay, output, **options)
    grads = torch.autograd.grad(output, (image, points, coils), probe)
    again = torch.autograd.grad(replay, (image, points, coils), probe)
    torch.testing.assert_close(grads[0], fixed.adjoint(probe), **options)
    for a, b in zip(grads, again):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, **options)


@pytest.mark.parametrize("backend", ["direct", "nufft"])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_calibration_mixed_derivatives(backend, checkpoint):
    torch.manual_seed(123)
    image = torch.randn((3, 4), dtype=torch.complex128, requires_grad=True)
    coils = torch.randn((2, 3, 4), dtype=torch.complex128, requires_grad=True)
    # Avoid NUFFT stencil switches in finite differences.
    points = torch.tensor([[0.13, -0.09], [-0.27, 0.33], [1.13, 0.91]], dtype=torch.float64, requires_grad=True)

    def encode(x, k, c):
        return encode_with_trajectory(
            x, k, layout="HW", coil_sensitivities=c, backend=backend,
            coil_batch_size=1, workspace_bytes=1800, checkpoint=checkpoint,
        )

    inputs = (image, points, coils)
    assert torch.autograd.gradcheck(encode, inputs, fast_mode=True, check_forward_ad=not checkpoint)
    assert torch.autograd.gradgradcheck(encode, inputs, fast_mode=True)


@pytest.mark.parametrize("device", DEVICES)
def test_mri_coordinate_convention_and_chunked_moment(device):
    image = torch.zeros((4, 5), device=device)
    image[0, 3] = 1
    points = torch.tensor([[0.0, 0.0], [-0.23, 0.4], [0.77, -0.6]], device=device,
                          dtype=torch.float64, requires_grad=True)
    position = points.new_tensor([-2.0, 1.0])
    expected = torch.exp(-2j * math.pi * (points @ position)) / math.sqrt(image.numel())
    result = encode_with_trajectory(image, points, layout="HW", workspace_bytes=128)
    torch.testing.assert_close(result, expected)
    derivative, = torch.autograd.grad(result.imag.sum(), points)
    torch.testing.assert_close(derivative, -2 * math.pi * expected.real[:, None] * position)


@pytest.mark.parametrize("backend", ["direct", "nufft"])
def test_mri_empty_and_argument_checks(backend):
    x = torch.empty((0, 1, 3, 4), requires_grad=True)
    k = torch.zeros((8, 2), requires_grad=True)
    c = torch.ones((1, 3, 4), requires_grad=True)
    output = encode_with_trajectory(x, k, backend=backend, coil_sensitivities=c)
    assert output.shape == (0, 1, 1, 8)
    for value in torch.autograd.grad(output.real.sum(), (x, k, c)):
        assert not torch.count_nonzero(value)
    for options in (
        dict(layout="HW"), dict(backend="unknown"), dict(coil_sensitivities=c[..., :-1]),
        dict(coil_sensitivities=c * torch.nan), dict(coil_batch_size=False), dict(workspace_bytes=0),
    ):
        with pytest.raises(ValueError):
            encode_with_trajectory(x, k, **options)
    with pytest.raises(TypeError):
        encode_with_trajectory(x, k.int())
    with pytest.raises(ValueError):
        encode_with_trajectory(x, k * torch.inf)
    with pytest.raises(ValueError):
        encode_with_trajectory(x, k.mT)


@pytest.mark.parametrize("backend", ["direct", "nufft"])
def test_mri_trajectory_hessian_vector_product(backend):
    torch.manual_seed(14)
    image = torch.randn((3, 4), dtype=torch.float64)
    k = torch.rand((5, 2), dtype=torch.float64, requires_grad=True)

    def objective(points):
        prediction = encode_with_trajectory(image, points, layout="HW", checkpoint=False, backend=backend)
        return prediction.abs().square().sum()

    direction = torch.randn_like(k)
    _, actual = torch.func.jvp(torch.func.grad(objective), (k,), (direction,))
    first, = torch.autograd.grad(objective(k), k, create_graph=True)
    expected, = torch.autograd.grad(first, k, direction)
    torch.testing.assert_close(actual, expected)
