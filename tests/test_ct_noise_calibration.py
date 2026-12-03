import math

import numpy as np
import pytest
import torch

from tactomo.ct import DetectorNoiseCalibration, fit_detector_noise


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _exact_frames():
    channels = 3
    panel = (2, 2)
    # Opposite pairs have zero mean and unit unbiased covariance.
    residual = np.concatenate((np.eye(channels), -np.eye(channels))) * np.sqrt((2 * channels - 1) / 2)
    dark_offsets = np.arange(12).reshape(*panel, channels) * 3.8 - 19.0
    mixes = np.array([[1.3, 0.0, 0.0], [0.4, 1.1, 0.0], [-0.2, 0.3, 0.7]])
    mixes = mixes * (1 + 0.19 * np.arange(4).reshape(*panel, 1, 1))
    read_covariance = mixes @ mixes.swapaxes(-1, -2)
    dark = dark_offsets + np.einsum("rc,...kc->r...k", residual, mixes)
    effective_gain = np.linspace(0.0, 2.1, num=12).reshape(*panel, channels)
    dark_subtracted = np.array([2.0, 7.0, 22.0])[:, None, None, None] * (
        0.9 + np.arange(12).reshape(*panel, channels) / 15
    )
    flat_covariance = read_covariance + np.eye(channels) * (effective_gain * dark_subtracted)[..., None, :]
    flat = (dark_offsets + dark_subtracted)[:, None] + np.einsum(
        "rc,l...kc->lr...k", residual, np.linalg.cholesky(flat_covariance),
    )
    return dark, flat, effective_gain, read_covariance


@pytest.mark.parametrize("pool", [False, True])
def test_fit_noise_matches_independent_temporal_moments_and_slopes(device, pool):
    dark, flat, gains, read_noise = _exact_frames()
    flats = torch.from_numpy(flat).to(device).requires_grad_()
    fit = fit_detector_noise(dark, flats, pool_detector=pool)
    expected_dark = dark.mean(axis=0)
    if pool:
        read_noise = read_noise.mean(axis=(0, 1))
        net = flat.mean(axis=1) - expected_dark
        excess = flat.var(axis=1, ddof=1) - read_noise.diagonal()
        axes = (0, 1, 2)
        gains = np.maximum(0.0, (net * excess).sum(axis=axes) / (net**2).sum(axis=axes))

    for actual, expected in ((fit.dark_mean, expected_dark), (fit.read_covariance, read_noise), (fit.shot_gain, gains)):
        assert actual.dtype == torch.float64 and actual.device == flats.device and not actual.requires_grad
        torch.testing.assert_close(actual, flats.new_tensor(expected), rtol=3e-13, atol=3e-13)

    noise = np.random.default_rng(294)
    above_dark = noise.uniform(-2, 10, size=(2, 4, *expected_dark.shape)).astype(np.float32)
    signal = torch.from_numpy(above_dark).to(device).requires_grad_()
    covariance = fit.covariance(signal, variance_floor=0.25)
    expected = read_noise + np.eye(3) * (np.maximum(above_dark, 0) * gains + 0.25)[..., None, :]
    assert covariance.dtype == torch.float64 and covariance.device == signal.device
    torch.testing.assert_close(covariance, covariance.new_tensor(expected), rtol=3e-13, atol=3e-13)
    derivative = torch.autograd.grad(covariance.sum(), signal)[0]
    torch.testing.assert_close(derivative, signal.new_tensor((above_dark > 0) * gains))
    assert fit.covariance(signal[:0]).shape == (0, 4, 2, 2, 3, 3)


def test_fit_shot_gain_ignores_nonpositive_net_and_constrains_slopes():
    dark = np.array([[-2.0, 0.0, -1.0], [2.0, 0.0, 1.0]])
    # Channel 0 has variance below dark with positive net. Channel 1 only
    # contributes at the first level. Channel 2 has no positive net level.
    flats = np.array([[[5.0, 4.0, -20.0], [5.0, 8.0, -1.0]], [[7.0, -22.0, -3.0], [7.0, -4.0, -1.0]]])
    result = fit_detector_noise(dark, flats)
    torch.testing.assert_close(result.shot_gain, torch.tensor([0.0, 8.0 / 6.0, 0.0], dtype=torch.float64))


def test_noise_calibration_preserves_semidefinite_read_covariance_and_copies_fields():
    dark = np.array([[4.0, 9.0], [5.0, 7.0]])
    shot = np.array([1.5, 0.5])
    read = np.array([[2.0, -2.0], [-2.0, 2.0]])
    calibration = DetectorNoiseCalibration(dark, shot, read)
    dark[:] = 0
    shot[:] = 0
    read[:] = 0
    actual = calibration.covariance(np.array([-3.0, 8.0]))
    torch.testing.assert_close(actual, actual.new_tensor([[2.0, -2.0], [-2.0, 6.0]]))
    torch.testing.assert_close(calibration.dark_mean, actual.new_tensor([[4.0, 9.0], [5.0, 7.0]]))


def test_detector_noise_rejects_invalid_layout_and_nonphysical_calibration():
    dark = np.ones((3, 2, 3))
    flat = np.ones((2, 4, 2, 3))
    for invalid_dark, invalid_flat in ((dark[:1], flat), (dark, flat[:, :1]), (dark, flat[..., :2]), (dark, flat[0])):
        with pytest.raises(ValueError):
            fit_detector_noise(invalid_dark, invalid_flat)
    with pytest.raises(ValueError, match="finite"):
        fit_detector_noise(dark, np.full_like(flat, math.inf))
    calibration = fit_detector_noise(dark, flat)
    with pytest.raises(ValueError, match="channel dimension"):
        calibration.covariance(np.ones(2))
    with pytest.raises(ValueError, match="variance_floor"):
        calibration.covariance(np.ones(3), variance_floor=-1.0)

    offset, slope = np.zeros(2), np.ones(2)
    for matrix in (np.array([[1.0, 0.0], [0.1, 1.0]]), np.array([[1.0, -2.0], [-2.0, 1.0]]), -np.eye(2)):
        with pytest.raises(ValueError, match="covariance"):
            DetectorNoiseCalibration(offset, slope, matrix)
    with pytest.raises(ValueError, match="shot_gain"):
        DetectorNoiseCalibration(offset, -slope, np.eye(2))


def test_unpooled_channel_calibration_requires_matching_panel_support():
    dark, flat, _, _ = _exact_frames()
    calibration = fit_detector_noise(dark, flat, pool_detector=False)
    with pytest.raises(ValueError, match="broadcast"):
        calibration.covariance(np.ones((2, 3)))
