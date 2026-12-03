import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.mri import CartesianMRI, CoilTransform, NonCartesianMRI, estimate_coil_sensitivities, estimate_noise_covariance


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _complex_normal(random, shape):
    return random.normal(size=shape) + 1j * random.normal(size=shape)


def _centered_coordinates(shape):
    return tuple(np.arange(size) - size // 2 for size in shape)


def _coil_map_reference(images, threshold):
    rss = np.sqrt(np.sum(abs(images) ** 2, axis=0))
    support = (rss > 0) & (rss > rss.max() * threshold)
    maps = np.divide(images, rss, out=np.zeros_like(images), where=support)
    return maps, support


def _hann(frequencies, radius):
    distance = np.linalg.norm(frequencies, axis=-1)
    return np.where(distance < radius, 0.5 * (1 + np.cos(np.pi * distance / radius)), 0.0)


def _noise_mixer():
    return np.array([[1.5, 0, 0], [0.3 + 0.4j, 0.75, 0], [-0.2j, 0.4 - 0.1j, 1.1]])


def test_cartesian_sensitivity_calibration_matches_centered_fft_and_support(device):
    shape, radius, threshold = (4, 7), 0.39, 0.72
    random = np.random.default_rng(479)
    kspace = _complex_normal(random, (3, *shape))
    weights = random.uniform(0.0, 1.7, size=shape)
    iy, ix = _centered_coordinates(shape)
    coordinates = np.stack(np.meshgrid(iy / shape[0], ix / shape[1], indexing="ij"), axis=-1)
    center_filter = _hann(coordinates, radius) * weights
    low_k = np.fft.ifftshift(kspace * center_filter, axes=(-2, -1))
    low_images = np.fft.fftshift(np.fft.ifft2(low_k, norm="ortho"), axes=(-2, -1))
    expected, support = _coil_map_reference(low_images, threshold)
    assert support.any() and not support.all()

    source = torch.from_numpy(kspace.swapaxes(-2, -1).copy()).to(device).transpose(-2, -1).requires_grad_()
    actual = estimate_coil_sensitivities(
        source, calibration_radius=radius, sample_weights=weights, support_threshold=threshold,
    )
    assert actual.device == source.device
    assert actual.dtype == torch.complex128
    assert not actual.requires_grad
    torch.testing.assert_close(actual, source.new_tensor(expected), rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(actual.abs().square().sum(dim=0), source.real.new_tensor(support.astype(float)))
    torch.testing.assert_close(source, source.new_tensor(kspace))


def test_cartesian_acs_crop_preserves_dc_for_mixed_grid_parity(device):
    shape, input_shape, radius = (8, 7), (3, 4), 0.34
    random = np.random.default_rng(97)
    crop = _complex_normal(random, (3, *input_shape))
    weights = random.uniform(0.3, 1.2, size=input_shape)
    dy, dx = _centered_coordinates(input_shape)
    frequency = np.stack(np.meshgrid(dy / shape[0], dx / shape[1], indexing="ij"), axis=-1)
    full = np.zeros((3, *shape), dtype=np.complex128)
    full[:, dy[:, None] + shape[0] // 2, dx[None, :] + shape[1] // 2] = crop * weights * _hann(frequency, radius)
    low = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(full, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
    expected, _ = _coil_map_reference(low, 0.0)
    source = torch.from_numpy(crop).to(device)
    actual = estimate_coil_sensitivities(
        source, image_shape=shape, calibration_radius=radius, sample_weights=weights, support_threshold=0,
    )
    torch.testing.assert_close(actual, source.new_tensor(expected), rtol=1e-11, atol=1e-12)


def test_noncartesian_coil_calibration_matches_independent_dft_and_radial_window(device):
    shape, radius, threshold = (5, 6), 0.29, 0.22
    random = np.random.default_rng(987)
    trajectory = random.uniform(-0.39, 0.39, size=(53, 2))
    trajectory[:4] = [(0.0, 0.0), (radius, 0.0), (0.0, -radius), (-0.2, 0.005)]
    weights = random.uniform(0.2, 1.5, size=len(trajectory))
    weights[0] = 0
    kspace = _complex_normal(random, (3, len(trajectory)))
    kspace[:, 1:3] = 100_000j  # Samples at either radius endpoint must contribute zero.
    iy, ix = _centered_coordinates(shape)
    phase = trajectory[:, 0, None, None] * iy[None, :, None] + trajectory[:, 1, None, None] * ix[None, None, :]
    basis = np.exp(2j * np.pi * phase).reshape(len(trajectory), -1) / math.sqrt(math.prod(shape))
    low_images = ((kspace * weights * _hann(trajectory, radius)) @ basis).reshape(3, *shape)
    expected, support = _coil_map_reference(low_images, threshold)
    assert support.any()

    source = torch.from_numpy(kspace).to(device)
    actual = estimate_coil_sensitivities(
        source, trajectory=trajectory, image_shape=shape, calibration_radius=radius,
        sample_weights=weights, support_threshold=threshold, workspace_bytes=4096,
    )
    torch.testing.assert_close(actual, source.new_tensor(expected), rtol=3e-5, atol=5e-6)
    torch.testing.assert_close(actual.abs().square().sum(dim=0), source.real.new_tensor(support.astype(float)))


@pytest.mark.parametrize("noncartesian", [False, True])
def test_single_precision_coil_maps_are_invariant_to_calibration_units(device, noncartesian):
    random = np.random.default_rng(496)
    options = {"calibration_radius": 0.36}
    if noncartesian:
        trajectory = random.uniform(-0.38, 0.38, size=(31, 2)).astype(np.float32)
        options.update(trajectory=trajectory, image_shape=(5, 6))
        shape = (len(trajectory),)
    else:
        shape = (5, 6)
    kspace = torch.from_numpy(_complex_normal(random, (3, *shape)).astype(np.complex64)).to(device)
    weights = torch.from_numpy(random.uniform(0, 1, size=shape).astype(np.float32)).to(device)
    baseline = estimate_coil_sensitivities(kspace, sample_weights=weights, **options)
    assert baseline.dtype == torch.complex64 and torch.count_nonzero(baseline)
    for scale in (1e-20, 1e20):
        scaled = estimate_coil_sensitivities(kspace * scale, sample_weights=weights * scale, **options)
        torch.testing.assert_close(scaled, baseline, rtol=2e-5, atol=2e-6)
    zero = estimate_coil_sensitivities(torch.zeros_like(kspace), sample_weights=weights, **options)
    torch.testing.assert_close(zero, torch.zeros_like(baseline))


@pytest.mark.parametrize("noncartesian", [False, True])
def test_coil_map_scaling_ignores_outside_window_and_zero_weight_samples(device, noncartesian):
    options = {"calibration_radius": 0.25}
    if noncartesian:
        trajectory = np.array([(0, 0), (0, 0.125), (0.125, 0), (0, 0.25), (0, 0.4)], dtype=np.float32)
        options.update(trajectory=trajectory, image_shape=(5, 6))
        shape = (len(trajectory),)
        center, inner, zero_weight, outside = (0,), (1,), (2,), (4,)
    else:
        shape = (5, 6)
        center, inner, zero_weight, outside = (2, 3), (2, 4), (1, 3), (0, 0)
    kspace = torch.zeros((2, *shape), dtype=torch.complex64, device=device)
    kspace[(slice(None), *center)] = kspace.new_tensor([1 + 2j, 2 - 1j])
    kspace[(slice(None), *inner)] = kspace.new_tensor([0.5j, 0.3 + 0.8j])
    weights = torch.ones(shape, device=device)
    weights[zero_weight] = 0
    expected = estimate_coil_sensitivities(kspace, sample_weights=weights, **options)
    assert torch.count_nonzero(expected)

    kspace[(slice(None), *outside)] = 1e30j
    kspace[(slice(None), *zero_weight)] = -1e30 + 1e30j
    torch.testing.assert_close(estimate_coil_sensitivities(kspace, sample_weights=weights, **options), expected)
    weights[outside] = 1e30
    torch.testing.assert_close(estimate_coil_sensitivities(kspace, sample_weights=weights, **options), expected)


def test_noise_covariance_centers_explicit_nonleading_coil_axis(device):
    random = np.random.default_rng(879)
    white = _complex_normal(random, (3, 5 * 11))
    physical = _noise_mixer() @ white + np.array([2.0 - 0.5j, -2.5 + 1.4j, 0.3 + 1.7j])[:, None]
    noise = torch.from_numpy(physical.reshape(3, 5, 11)).to(device).movedim(0, 1).requires_grad_()
    centered = physical - physical.mean(axis=1, keepdims=True)
    expected = centered @ centered.conj().T / (centered.shape[1] - 1)
    cov = estimate_noise_covariance(noise, coil_axis=-2)
    assert not cov.requires_grad
    assert abs(expected[0, 1].imag) > 0.2
    torch.testing.assert_close(cov, noise.new_tensor(expected), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(cov, cov.mH)


def test_cholesky_whitening_matches_reference_and_preserves_coil_axes(device):
    random = np.random.default_rng(148)
    calibration = _complex_normal(random, (3, 7, 5))
    mixer = _noise_mixer()
    covariance = mixer @ mixer.conj().T
    expected_matrix = np.linalg.solve(mixer, np.eye(3))
    source = torch.from_numpy(calibration).to(device)
    transform = CoilTransform.fit(source, noise_covariance=covariance)
    torch.testing.assert_close(transform.matrix, source.new_tensor(expected_matrix), rtol=1e-12, atol=1e-12)
    whitened = transform.matrix @ source.new_tensor(covariance) @ transform.matrix.mH
    torch.testing.assert_close(whitened, source.new_tensor(np.eye(3)), rtol=1e-12, atol=1e-12)
    values = source.permute(1, 2, 0)
    actual = transform(values, coil_axis=-1)
    expected = (expected_matrix @ calibration.reshape(3, -1)).reshape(calibration.shape).transpose(1, 2, 0)
    torch.testing.assert_close(actual, source.new_tensor(expected), rtol=1e-12, atol=1e-12)


def test_coil_compression_retains_whitened_signal_subspace_and_complex_gradient(device):
    random = np.random.default_rng(385)
    mixer = _noise_mixer()
    covariance = mixer @ mixer.conj().T
    right = _complex_normal(random, (3, 35))
    left, _ = np.linalg.qr(_complex_normal(random, (3, 3)))
    whitened = (left * np.array([4.0, 1.6, 0.18])) @ right
    calibration = (mixer @ whitened).reshape(3, 5, 7).transpose(1, 0, 2)
    source = torch.from_numpy(calibration).to(device).requires_grad_()
    transform = CoilTransform.fit(source, noise_covariance=covariance, n_coils=2, coil_axis=1)
    matrix = transform.matrix
    assert matrix.shape == (2, 3) and not matrix.requires_grad
    compressed = matrix @ source.new_tensor(mixer)
    left_svd, _, _ = np.linalg.svd(whitened, full_matrices=False)
    subspace = left_svd[:, :2] @ left_svd[:, :2].conj().T
    # SVD vectors can differ in complex phase while spanning the same subspace.
    torch.testing.assert_close(compressed.mH @ compressed, source.new_tensor(subspace), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(compressed @ compressed.mH, source.new_tensor(np.eye(2)), rtol=1e-12, atol=1e-12)

    data = source.new_tensor(_complex_normal(random, (2, 3, 7, 5))).requires_grad_()
    values = transform(data, coil_axis=1)
    direction = data.new_tensor(_complex_normal(random, values.shape))
    expected = torch.einsum("oi,binm->bonm", matrix, data)
    torch.testing.assert_close(values, expected)
    scalar = torch.vdot(direction.flatten(), values.flatten()).real
    gradient = torch.autograd.grad(scalar, data)[0]
    torch.testing.assert_close(gradient, torch.einsum("io,bonm->binm", matrix.mH, direction))


def test_one_coil_transform_preserves_cartesian_and_noncartesian_encodings(device):
    shape = (4, 5)
    random = np.random.default_rng(702)
    source = _complex_normal(random, (2, 1, *shape)).astype(np.complex64)
    maps = _complex_normal(random, (3, *shape)).astype(np.complex64)
    trajectory = random.uniform(-0.4, 0.4, size=(13, 2)).astype(np.float32)
    sampling = random.uniform(size=shape) > 0.4
    calibration = _complex_normal(random, (3, 19)).astype(np.complex64)
    transform = CoilTransform.fit(torch.from_numpy(calibration).to(device), n_coils=2)
    maps = torch.from_numpy(maps).to(device)
    compressed_maps = transform(maps)
    data = torch.from_numpy(source).to(device)
    assert compressed_maps.dtype == torch.complex64
    execution = ExecutionConfig(device=device)
    for constructor, arguments in (
        (CartesianMRI, {"sampling_mask": sampling}), (NonCartesianMRI, {"trajectory": trajectory}),
    ):
        physical = constructor(shape, coil_sensitivities=maps, execution=execution, **arguments)
        virtual = constructor(shape, coil_sensitivities=compressed_maps, execution=execution, **arguments)
        expected = transform(physical.simulate(data), coil_axis=2)
        torch.testing.assert_close(virtual.simulate(data), expected, rtol=2e-5, atol=3e-6)


def test_mri_calibration_rejects_invalid_layouts_and_noise_covariances():
    calibration = torch.ones((3, 4, 7), dtype=torch.complex128)
    for noise, axis in ((torch.ones(3, 1), 0), (torch.ones(3, 7), 2), (torch.full((3, 5), math.nan), 0)):
        with pytest.raises((TypeError, ValueError)):
            estimate_noise_covariance(noise, coil_axis=axis)
    for covariance in (
        np.eye(2), np.ones((3, 3)), np.diag([1.0, 0.5, -0.1]), np.array([[1, 1j, 0], [1j, 1, 0], [0, 0, 1]]),
    ):
        with pytest.raises((TypeError, ValueError)):
            CoilTransform.fit(calibration, noise_covariance=covariance)
    for count in (0, 4, True):
        with pytest.raises((TypeError, ValueError)):
            CoilTransform.fit(calibration, n_coils=count)
    for options in (
        {"calibration_radius": 0.0}, {"support_threshold": -0.1}, {"sample_weights": np.ones((1, 7))},
        {"sample_weights": -np.ones((4, 7))},
    ):
        with pytest.raises((TypeError, ValueError)):
            estimate_coil_sensitivities(calibration, **options)
