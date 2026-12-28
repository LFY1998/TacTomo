import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.mri import CartesianMRI, NonCartesianMRI
from tactomo.mri import _nufft_cuda, noncartesian


DEVICES = (
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
)


def _dense_matrix(shape, trajectory):
    height, width = shape
    rows = np.arange(height) - height // 2
    columns = np.arange(width) - width // 2
    phase = trajectory[:, 0, None, None] * rows[None, :, None] + (
        trajectory[:, 1, None, None] * columns[None, None, :]
    )
    return np.exp(-2j * np.pi * phase).reshape(len(trajectory), -1) / np.sqrt(height * width)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("coil_batch_size", [None, 2])
def test_gridding_matches_complex_dense_reference_and_paired_adjoint(device, coil_batch_size):
    shape = (27, 32)
    rng = np.random.default_rng(70)
    trajectory = rng.uniform(-0.5, 0.5, size=(121, 2))
    trajectory[0] = (0, 0)
    trajectory[1] = (0.5, -0.5)
    trajectory[2] = trajectory[1] + (1, -1)
    coils = rng.uniform(0.5, 1.5, size=(3, *shape)) * np.exp(1j * rng.normal(size=(3, *shape)))
    image = rng.normal(size=(2, 1, *shape)) + 1j * rng.normal(size=(2, 1, *shape))
    probe = rng.normal(size=(2, 1, 3, len(trajectory))) + 1j * rng.normal(size=(2, 1, 3, len(trajectory)))
    matrix = _dense_matrix(shape, trajectory)[None] * coils.reshape(3, 1, -1)
    expected = np.einsum("bcp,knp->bckn", image.reshape(2, 1, -1), matrix)
    expected_adjoint = np.einsum("bckn,knp->bcp", probe, matrix.conj()).reshape(image.shape)
    model = NonCartesianMRI(
        shape, trajectory, coil_sensitivities=coils, workspace_bytes=4096, backend="nufft",
        execution=ExecutionConfig(device=device, differentiable=True), coil_batch_size=coil_batch_size,
    )
    scene = torch.from_numpy(image).to(device).requires_grad_()
    direction = torch.from_numpy(probe).to(device)
    # Calibration first built in inference mode remains usable for training.
    with torch.inference_mode():
        model(scene)
    signal = model(scene)
    adjoint = model.adjoint(direction)
    torch.testing.assert_close(signal[..., 1], signal[..., 2], rtol=0, atol=0)
    for result, reference in ((signal, expected), (adjoint, expected_adjoint)):
        delta = result.detach().cpu().numpy() - reference
        assert np.linalg.norm(delta) / np.linalg.norm(reference) < 2e-5
    torch.testing.assert_close(
        torch.vdot(signal.flatten(), direction.flatten()), torch.vdot(scene.flatten(), adjoint.flatten()),
        rtol=1e-12, atol=1e-12,
    )
    gradient, = torch.autograd.grad(signal, scene, direction)
    torch.testing.assert_close(gradient, adjoint, rtol=1e-12, atol=1e-12)


def test_gridding_rebuilds_trajectory_plan_and_supports_batch_transforms():
    shape = (4, 5)
    trajectory = torch.tensor([[0.0, 0.0], [-0.2, 0.31], [0.37, -0.11]], dtype=torch.float64)
    execution = ExecutionConfig(device="cpu", differentiable=True)
    model = NonCartesianMRI(shape, trajectory, layout="HW", execution=execution, backend="nufft")
    samples = torch.rand(2, *shape, dtype=torch.float64)
    initial = model(samples[0])
    changed = NonCartesianMRI(shape, trajectory / 2, layout="HW", execution=execution, backend="nufft")
    model.load_state_dict(changed.state_dict())
    expected = torch.stack([changed(image) for image in samples])
    torch.testing.assert_close(torch.vmap(model)(samples), expected)
    assert not torch.equal(initial, expected[0])
    _, tangent = torch.func.jvp(model, (samples[0],), (samples[1],))
    torch.testing.assert_close(tangent, expected[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gridding_calibration_is_shared_safely_between_cuda_streams():
    shape = (9, 8)
    generator = torch.Generator().manual_seed(72)
    trajectory = torch.rand(509, 2, generator=generator) - 0.5
    image = torch.rand(shape, generator=generator).cuda()
    execution = ExecutionConfig(device="cuda")
    model = NonCartesianMRI(shape, trajectory, layout="HW", execution=execution, backend="nufft")
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        first = model(image)
    with torch.cuda.stream(consumer):
        second = model(image)
    torch.cuda.current_stream().wait_stream(producer)
    torch.cuda.current_stream().wait_stream(consumer)
    torch.testing.assert_close(second, first, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_fused_nufft_matches_torch_for_strided_inputs_and_backward(dtype, monkeypatch):
    rng = torch.Generator(device="cuda").manual_seed(387)
    trajectory = torch.rand(277, 2, device="cuda", generator=rng) - 0.5
    if not _nufft_cuda.available(trajectory):
        pytest.skip("Native NUFFT kernels unavailable")
    trajectory[-4:] = trajectory[:4]
    model = NonCartesianMRI(
        (17, 10), trajectory, backend="nufft", execution=ExecutionConfig(device="cuda", differentiable=True),
    )
    # Both polarities of Fourier shift, non-contiguous samples and a conjugate
    # view exercise the raw-pointer layout of the accelerated path.
    image = torch.randn(2, 1, 17, 20, dtype=dtype, device="cuda", generator=rng)[..., ::2].requires_grad_()
    probe = torch.randn(2, 1, 554, dtype=dtype, device="cuda", generator=rng)[..., ::2]
    encoded = model(image)
    adjoint = model.adjoint(probe)
    gradient, = torch.autograd.grad(encoded, image, probe.conj())
    with monkeypatch.context() as deterministic:
        deterministic.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        assert not _nufft_cuda.available(probe, spread=True)
        torch.testing.assert_close(model.adjoint(probe), adjoint)
    monkeypatch.setattr(_nufft_cuda, "_kernels", lambda index: None)
    expected = model(image)
    expected_gradient, = torch.autograd.grad(expected, image, probe.conj())
    torch.testing.assert_close(encoded, expected)
    torch.testing.assert_close(adjoint, model.adjoint(probe))
    torch.testing.assert_close(gradient, expected_gradient)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("shape, samples", [((51, 65), 8313), ((3, 5), 8192)])
def test_nufft_tiles_handle_wrapped_halos_duplicate_points_and_tails(shape, samples, monkeypatch):
    rng = torch.Generator(device="cuda").manual_seed(583)
    trajectory = torch.rand(samples, 2, device="cuda", generator=rng) - 0.5
    if not _nufft_cuda.available(trajectory, spread=True):
        pytest.skip("Native NUFFT spreading unavailable")
    # The stencil at zero crosses both periodic boundaries. More than a block
    # of repeated samples forces separate partial tiles to share grid cells.
    trajectory[:385] = 0
    trajectory[-2:] = torch.tensor([[0.5, -0.5], [1.5, 0.5]])
    model = NonCartesianMRI(
        shape, trajectory, backend="nufft", execution=ExecutionConfig(device="cuda", differentiable=True),
        workspace_bytes=16384,
    )
    scene = torch.randn(2, 1, *shape, device="cuda", dtype=torch.complex64, generator=rng, requires_grad=True)
    samples_view = torch.randn(2, 1, samples * 2, device="cuda", dtype=torch.complex64, generator=rng)[..., 1::2]
    signal = model(scene)
    plan = model._gridding_plan().spread_plan
    assert plan is not None
    adjoint = model.adjoint(samples_view)
    gradient, = torch.autograd.grad(signal, scene, samples_view)
    model.trajectory[::3] += 0.25
    updated = model.adjoint(samples_view)
    assert model._gridding_plan().spread_plan is not plan

    def fail_sort(*args):
        raise torch.cuda.OutOfMemoryError("no sort workspace")

    with monkeypatch.context() as constrained:
        constrained.setattr(_nufft_cuda, "spread_plan", fail_sort)
        model.trajectory.add_(0)  # Rebuild the plan for the same trajectory.
        fallback = model.adjoint(samples_view)
        assert model._gridding_plan().spread_plan is None
        assert (updated - fallback).norm() < fallback.norm() * 3e-6

    monkeypatch.setattr(_nufft_cuda, "_kernels", lambda index: None)
    expected_updated = model.adjoint(samples_view)
    assert (updated - expected_updated).norm() < expected_updated.norm() * 3e-6
    model.trajectory.copy_(trajectory)
    torch.testing.assert_close(signal, model(scene), rtol=3e-5, atol=1e-5)
    expected = model.adjoint(samples_view)
    for value in (adjoint, gradient):
        assert (value - expected).norm() < expected.norm() * 3e-6


@pytest.mark.parametrize("device", DEVICES)
def test_weighted_gridding_reconstruction_matches_its_dense_solve(device):
    shape = (3, 4)
    rng = np.random.default_rng(61)
    trajectory = rng.uniform(-0.49, 0.49, size=(19, 2))
    coils = rng.uniform(0.25, 1, size=(2, *shape)) * np.exp(1j * rng.uniform(-1, 1, size=(2, *shape)))
    weights = torch.linspace(0.2, 1.2, len(trajectory), dtype=torch.float64, device=device)
    model = NonCartesianMRI(
        shape, trajectory, coil_sensitivities=coils, workspace_bytes=4096, backend="nufft",
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    impulses = torch.eye(math.prod(shape), dtype=torch.complex128, device=device).reshape(-1, 1, *shape)
    matrix = model(impulses).flatten(1).mT.contiguous()
    penalty = 0.07
    weighted_adjoint = matrix.mH * weights.repeat(2)
    normal = weighted_adjoint @ matrix + penalty * torch.eye(math.prod(shape), dtype=matrix.dtype, device=device)
    values = rng.normal(size=(2, 1, 2, len(trajectory))) + 1j * rng.normal(size=(2, 1, 2, len(trajectory)))
    data = torch.from_numpy(values).to(device).requires_grad_()
    reference = torch.linalg.solve(normal, weighted_adjoint @ data.flatten(1).mT).mT.reshape(2, 1, *shape)
    reconstructed = model.reconstruct(data, sample_weights=weights, regularization=penalty,
                                      tolerance=1e-13, iterations=18)
    torch.testing.assert_close(reconstructed, reference, rtol=1e-9, atol=1e-10)
    gradient, = torch.autograd.grad(reconstructed.abs().square().sum(), data)
    expected, = torch.autograd.grad(reference.abs().square().sum(), data)
    torch.testing.assert_close(gradient, expected, rtol=1e-8, atol=1e-9)


def test_gridding_rejects_an_interpolation_workspace_smaller_than_one_stencil():
    model = NonCartesianMRI(
        (3, 5), torch.zeros(4, 2), backend="nufft", workspace_bytes=32,
        execution=ExecutionConfig(device="cpu"),
    )
    with pytest.raises(ValueError, match="one sample and channel"):
        model(torch.zeros(1, 1, 3, 5))


@pytest.mark.parametrize("device", DEVICES)
def test_nonuniform_off_center_impulse_with_explicit_coordinates(device):
    shape = (5, 6)
    points = torch.tensor([[0, 0], [0.19, -0.37], [-0.45, 0.28], [1.19, -2.37]], dtype=torch.float64)
    mri = NonCartesianMRI(shape, points, layout="HW", execution=ExecutionConfig(device=device))
    image = torch.zeros(shape, dtype=torch.complex128, device=device)
    strength = 0.8 - 0.3j
    image[shape[0] // 2 + 1, shape[1] // 2 - 2] = strength
    expected = strength * (-2j * math.pi * (points[:, 0] - 2 * points[:, 1])).exp() / math.sqrt(30)
    assert mri.measurement_layout == "N"
    assert mri.measurement_shape == (4,)
    torch.testing.assert_close(mri(image), expected.to(device), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("device", DEVICES)
def test_multicoil_forward_adjoint_and_complex_derivative_match_numpy(device):
    shape = (5, 4)
    rng = np.random.default_rng(31)
    trajectory = rng.uniform(-0.47, 0.49, size=(17, 2))
    coils = rng.normal(size=(3, *shape)) + 1j * rng.normal(size=(3, *shape))
    image = rng.normal(size=(2, 2, *shape)) + 1j * rng.normal(size=(2, 2, *shape))
    probe = rng.normal(size=(2, 2, 3, 17)) + 1j * rng.normal(size=(2, 2, 3, 17))
    matrix = _dense_matrix(shape, trajectory)[None] * coils.reshape(3, 1, -1)
    expected = np.einsum("bcp,knp->bckn", image.reshape(2, 2, -1), matrix)
    expected_adjoint = np.einsum("bckn,knp->bcp", probe, matrix.conj()).reshape(image.shape)

    mri = NonCartesianMRI(
        shape, trajectory, coil_sensitivities=coils, workspace_bytes=1024,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    assert mri.measurement_layout == "BCKN"
    assert mri.measurement_shape == (3, 17)
    model_input = torch.from_numpy(image).to(device).requires_grad_()
    measurement_probe = torch.from_numpy(probe).to(device)
    result = mri(model_input)
    adjoint = mri.adjoint(measurement_probe)
    torch.testing.assert_close(result, torch.from_numpy(expected).to(device), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(adjoint, torch.from_numpy(expected_adjoint).to(device), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.vdot(result.flatten(), measurement_probe.flatten()),
                               torch.vdot(model_input.flatten(), adjoint.flatten()))
    (gradient,) = torch.autograd.grad(result, model_input, measurement_probe)
    torch.testing.assert_close(gradient, adjoint)


@pytest.mark.parametrize("shape", [(5, 4), (4, 5)])
def test_cartesian_grid_matches_centered_fft(shape):
    execution = ExecutionConfig(device="cpu")
    frequencies = [(torch.arange(size, dtype=torch.float64) - size // 2) / size for size in shape]
    trajectory = torch.cartesian_prod(*frequencies)
    image = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape) * (1 + 2j)
    direct = NonCartesianMRI(shape, trajectory, layout="HW", execution=execution)
    cartesian = CartesianMRI(shape, layout="HW", execution=execution)
    torch.testing.assert_close(direct(image).reshape(shape), cartesian(image), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_weighted_regularized_reconstruction_and_gradient_match_dense_solve(device):
    shape = (3, 4)
    rng = np.random.default_rng(28)
    trajectory = rng.uniform(-0.49, 0.49, size=(14, 2))
    coils = rng.uniform(0.25, 1, size=(2, *shape)) * np.exp(1j * rng.uniform(-1, 1, size=(2, *shape)))
    weights = torch.linspace(0.12, 1.2, 14, dtype=torch.float64, device=device)
    matrix = torch.from_numpy(_dense_matrix(shape, trajectory)[None] * coils.reshape(2, 1, -1)).to(device)
    matrix = matrix.reshape(28, -1)
    penalty = 0.08
    weighted_adjoint = matrix.mH * weights.repeat(2)
    regularized_normal = weighted_adjoint @ matrix + penalty * torch.eye(12, dtype=matrix.dtype, device=device)
    values = (np.arange(56, dtype=np.float64).reshape(1, 2, 2, 14) / 28) * (0.4 - 0.3j)
    measurements = torch.from_numpy(values).to(device).requires_grad_()
    rhs = measurements.reshape(2, -1) @ weighted_adjoint.mT
    reference = torch.linalg.solve(regularized_normal, rhs.mT).mT.reshape(1, 2, *shape)

    mri = NonCartesianMRI(
        shape, trajectory, coil_sensitivities=coils, workspace_bytes=4096,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    estimate = mri.reconstruct(measurements, sample_weights=weights, regularization=penalty,
                               tolerance=1e-13, iterations=18)
    torch.testing.assert_close(estimate, reference, rtol=1e-10, atol=1e-11)
    assert (mri(estimate) - measurements).abs().norm() < (mri(mri.adjoint(measurements)) - measurements).abs().norm()
    gradient, = torch.autograd.grad(estimate.abs().square().sum(), measurements)
    expected_gradient, = torch.autograd.grad(reference.abs().square().sum(), measurements)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["direct", "nufft"])
def test_checkpointed_prior_reconstruction_matches_dense_system_and_unrolled_gradient(device, backend):
    shape = (3, 4)
    generator = torch.Generator().manual_seed(9102)
    trajectory = torch.rand((21, 2), dtype=torch.float64, generator=generator) - 0.5
    weights = torch.linspace(0.4, 1.8, len(trajectory), dtype=torch.float64, device=device)
    maps = torch.randn((2, *shape), dtype=torch.complex128, generator=generator)
    mri = NonCartesianMRI(
        shape, trajectory, backend=backend, coil_sensitivities=maps,
        execution=ExecutionConfig(device=device, differentiable=True), coil_batch_size=1,
    )
    raw = torch.randn((1, 2, 2, len(weights)), dtype=torch.complex128, generator=generator)
    data = raw.to(device).requires_grad_()
    prior = torch.randn((1, 2, *shape), dtype=torch.complex128, generator=generator).to(device).requires_grad_()
    penalty = 0.2
    args = dict(iterations=17, regularization=penalty, prior_image=prior, sample_weights=weights, tolerance=1e-13)
    native = mri.reconstruct(data, **args)
    checkpointed = mri.reconstruct(data, **args, checkpoint_interval=4)
    matrix = _dense_matrix(shape, trajectory.numpy())[None] * maps.numpy().reshape(2, 1, -1)
    operator = torch.from_numpy(matrix.reshape(2 * len(weights), -1)).to(device)
    adjoint = operator.mH * weights.repeat(2)
    normal = adjoint @ operator + penalty * torch.eye(math.prod(shape), dtype=data.dtype, device=device)
    rhs = data.reshape(2, -1) @ adjoint.mT + penalty * prior.reshape(2, -1)
    reference = torch.linalg.solve(normal, rhs.mT).mT.reshape_as(prior)

    torch.testing.assert_close(checkpointed, reference, rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(checkpointed, native, rtol=1e-10, atol=1e-10)
    expected = torch.autograd.grad(native.abs().square().sum(), (data, prior))
    expected_dense = torch.autograd.grad(reference.abs().square().sum(), (data, prior))
    # Backward must replay the trajectory plan used by the forward result.
    mri.trajectory.mul_(0.5)
    replayed = torch.autograd.grad(checkpointed.abs().square().sum(), (data, prior))
    for measured, unrolled, dense in zip(replayed, expected, expected_dense):
        torch.testing.assert_close(measured, unrolled, rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(measured, dense, rtol=7e-5, atol=1e-5)


def test_tiny_workspace_tiles_both_axes_and_backward_recomputes(monkeypatch):
    shape = (5, 7)
    trajectory = torch.linspace(-0.4, 0.45, 18, dtype=torch.float64).reshape(9, 2)
    mri = NonCartesianMRI(
        shape, trajectory, layout="HW", workspace_bytes=128,
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    basis = noncartesian._fourier_basis
    blocks, saved = [], []

    def observe_block(frequencies, positions, scale):
        blocks.append((len(frequencies), len(positions)))
        return basis(frequencies, positions, scale)

    def observe_saved(value):
        saved.append(tuple(value.shape))
        return value

    monkeypatch.setattr(noncartesian, "_fourier_basis", observe_block)
    image = torch.linspace(0, 1, 35, dtype=torch.float64).reshape(shape).to(torch.complex128).requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(observe_saved, lambda value: value):
        encoded = mri(image)
    forward_blocks = len(blocks)
    torch.autograd.grad(encoded, image, torch.ones_like(encoded))
    torch.testing.assert_close(encoded, torch.from_numpy(_dense_matrix(shape, trajectory.numpy())) @ image.flatten())
    assert len(blocks) > forward_blocks
    assert max(samples * pixels for samples, pixels in blocks) <= 128 // 32
    assert all(samples < 9 and pixels < 35 for samples, pixels in blocks)
    assert saved == [(9, 2), (35, 2)]


def test_fixed_calibration_batch_transforms_and_numpy_output():
    shape = (2, 3)
    trajectory = np.array([[0.0, 0.0], [-0.2, 0.31], [0.37, -0.11]], dtype=np.float32)
    execution = ExecutionConfig(device="cpu", differentiable=True)
    mri = NonCartesianMRI(shape, trajectory, layout="HW", execution=execution)
    source = torch.rand(2, *shape)
    direction = source.flip(0)
    result = torch.vmap(mri)(source)
    torch.testing.assert_close(result, torch.stack([mri(image) for image in source]))
    _, tangent = torch.func.jvp(mri, (source[0],), (direction[0],))
    torch.testing.assert_close(tangent, mri(direction[0]))

    model = NonCartesianMRI(
        shape, trajectory.astype(np.float64), layout="HW",
        execution=ExecutionConfig(device="cpu", output="numpy"),
    ).half()
    expected_trajectory = trajectory.astype(np.float64)
    measurements = model.simulate(np.ones(shape)[::-1])
    assert isinstance(measurements, np.ndarray)
    assert measurements.dtype == np.complex128
    torch.testing.assert_close(model.trajectory, torch.from_numpy(expected_trajectory), rtol=0, atol=0)
    np.testing.assert_allclose(measurements, _dense_matrix(shape, expected_trajectory).sum(1), rtol=1e-12, atol=1e-12)


def test_validation_and_empty_or_zero_weight_batches():
    execution = ExecutionConfig(device="cpu", differentiable=True)
    points = torch.zeros(4, 2)
    with pytest.raises(ValueError, match="trajectory.*shape"):
        NonCartesianMRI((3, 5), torch.zeros(2, 4))
    with pytest.raises(ValueError, match="finite coordinates"):
        NonCartesianMRI((3, 5), points + torch.nan)
    with pytest.raises(ValueError, match="workspace_bytes"):
        NonCartesianMRI((3, 5), points, workspace_bytes=31)

    model = NonCartesianMRI((3, 5), points, execution=execution)
    empty = torch.zeros(0, 2, 3, 5, requires_grad=True)
    assert model(empty).shape == (0, 2, 4)
    assert model.reconstruct(model(empty), iterations=2).shape == empty.shape
    measurement = torch.ones(2, 1, 4, requires_grad=True)
    with pytest.raises(ValueError, match="sample_weights.*shape"):
        model.reconstruct(measurement, sample_weights=torch.ones(2, 4))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        model.reconstruct(measurement, sample_weights=-torch.ones(4))
    zero = model.reconstruct(measurement, sample_weights=torch.zeros(4), iterations=4)
    torch.testing.assert_close(zero, torch.zeros_like(zero))
    (gradient,) = torch.autograd.grad(zero.real.sum(), measurement)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient))
