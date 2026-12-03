"""Independent flux-sweep and temporal-noise references."""

import numpy as np
import pytest
import torch

from tactomo.ct import ParallelBeamGeometry, PhotonCountingDetector, PulsePileup, SpectralCT, XRaySpectrum
from tactomo.ct.detector_calibration import fit_photon_counting_gain, fit_photon_counting_rate


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
)])
def test_flux_sweep_recovers_rate_gain_dark_noise_and_predicts_unseen_exposures(device):
    tau = 64e-9
    gain = 2.8
    dark = 9.0
    rates = np.array([0, 1e4, 2e5, 1e6, 5e6, 2e7, 4e7])
    times = np.array([0.1, 0.02, 0.005, 0.002, 0.015, 0.012, 0.009])
    valid = rates > 0
    # Work directly from the sum of the expected live wait and the refractory time.
    means = np.full_like(rates, dark)
    means[valid] += gain * times[valid] / (1 / rates[valid] + tau)
    adapter = lambda array: torch.as_tensor(array, device=device)
    fit = fit_photon_counting_rate(
        adapter(rates),
        means,
        adapter(times),
        dark_frames=np.array([7.0, 9.0, 11.0]),
        sample_weights=adapter(np.array([1.0, 1.0, 2.0, 1.0, 2.5, 3.0, 4.0])),
    )
    assert fit.dead_time_s == pytest.approx(tau, rel=1e-8)
    assert fit.gain == pytest.approx(gain, rel=1e-8)
    assert fit.dark_offset == dark
    assert fit.read_noise_std == 2
    assert fit.weighted_rmse < 1e-4
    assert 1 < fit.jacobian_condition < 100

    heldout = adapter(np.array([[2e3, 7e4], [3e6, 8e7]])).requires_grad_()
    heldout_time = 0.004
    reference = dark + gain * heldout_time / (1 / heldout + tau)
    estimate = fit.predict_mean(heldout, heldout_time)
    assert estimate.device == heldout.device
    torch.testing.assert_close(estimate, reference, rtol=1e-8, atol=1e-8)
    (derivative,) = torch.autograd.grad(estimate.sum(), heldout)
    torch.testing.assert_close(
        derivative, gain * heldout_time / torch.square(1 + tau * heldout), rtol=1e-8, atol=1e-12
    )


def test_known_gain_one_positive_rate_and_zero_rate_residual():
    rates = np.array([0.0, 2e6])
    time = 0.016
    tau = 4e-7
    mean_counts = np.array([0.2, time / (tau + 1 / rates[-1])])
    fit = fit_photon_counting_rate(rates, mean_counts, time, gain=1, dark_offset=0)
    assert fit.dead_time_s == pytest.approx(tau, rel=1e-8)
    assert fit.gain == 1
    assert fit.dark_offset == 0
    assert fit.read_noise_std is None
    assert fit.jacobian_condition == 1
    assert fit.weighted_rmse == pytest.approx(0.2 / np.sqrt(2))


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
)])
def test_paralyzable_fit_covers_turnover_and_differentiates_heldout_rates(device):
    tau = 0.75e-6
    gain = 2.15
    dark = 6.0
    rates = np.array([0, 2e4, 1.5e5, 5e5, 1.3e6, 2.5e6, 6e6, 2.5e7, 5e7])
    times = np.array([0.02, 0.004, 0.003, 0.007, 0.009, 0.006, 0.012, 0.01, 0.02])
    means = dark + gain * times * rates * np.exp(-tau * rates)
    means[-1] = 10**15
    weights = np.array([1.0, 1.5, 2.0, 4.0, 2.5, 2.5, 3.0, 4.0, 0.0])
    fit = fit_photon_counting_rate(
        torch.as_tensor(rates, device=device), means, times,
        dark_frames=np.array([dark - 1, dark, dark + 1]), sample_weights=weights,
        dead_time_model="paralyzable",
    )
    assert fit.dead_time_s == pytest.approx(tau, rel=1e-8)
    assert fit.gain == pytest.approx(gain, rel=1e-8)
    assert fit.dead_time_model == "paralyzable"
    assert fit.read_noise_std == 1
    assert fit.weighted_rmse < 1e-7
    assert 1 < fit.jacobian_condition < 100

    heldout = torch.tensor([[0, 6e4], [2.1e6, 8e6]], dtype=torch.float64, device=device, requires_grad=True)
    prediction = fit.predict_mean(heldout, 0.008)
    assert prediction.dtype == torch.float64 and prediction.device == heldout.device
    live = torch.exp(-tau * heldout)
    torch.testing.assert_close(prediction, dark + gain * 0.008 * heldout * live, rtol=1e-8, atol=1e-8)
    (derivative,) = torch.autograd.grad(prediction.sum(), heldout)
    torch.testing.assert_close(derivative, gain * 0.008 * live * (1 - tau * heldout), rtol=1e-8, atol=1e-12)
    assert derivative[0, 1] > 0 and derivative[1, 0] < 0


def test_paralyzable_known_gain_recovers_dead_time_from_a_descending_side_point():
    rates = np.array([0.0, 3e6])
    tau, gain, dark, time = 0.6e-6, 2.2, 3, 0.006
    means = dark + gain * time * rates * np.exp(-tau * rates)
    means[0] += 0.4
    fit = fit_photon_counting_rate(
        rates, means, time, gain=gain, dark_offset=dark, dead_time_model="paralyzable",
    )
    assert fit.dead_time_s == pytest.approx(tau, rel=1e-8)
    assert fit.gain == gain
    assert fit.dark_offset == dark
    assert fit.jacobian_condition == 1
    assert fit.weighted_rmse == pytest.approx(0.4 / np.sqrt(2))


def test_paralyzable_gain_is_identified_from_positive_suppressed_rates():
    rates = np.array([2e6, 3e6, 4e6])
    tau, gain = 4e-6, 7.4
    means = gain * rates * np.exp(-tau * rates)
    fit = fit_photon_counting_rate(rates, means, 1.0, dead_time_model="paralyzable")
    assert fit.dead_time_s == pytest.approx(tau, rel=1e-8)
    assert fit.gain == pytest.approx(gain, rel=1e-8)
    assert fit.weighted_rmse < 1e-6


@pytest.mark.parametrize("survival", [1e-12, 1e-210])
def test_paralyzable_known_gain_accepts_strongly_suppressed_positive_readout(survival):
    rates = np.array([1.0])
    means = 2.5 * survival * rates
    fit = fit_photon_counting_rate(rates, means, 1.0, gain=2.5, dead_time_model="paralyzable")
    assert fit.dead_time_s == pytest.approx(-np.log(survival), rel=1e-12)
    torch.testing.assert_close(fit.predict_mean(rates, 1.0), torch.from_numpy(means), rtol=1e-12, atol=0)


@pytest.mark.parametrize(("rates", "means", "extra", "error"), [
    ([1, 2], [1, 2], {"dead_time_model": "extendable"}, "dead_time_model"),
    ([1, 2], [-1, 1e-12], {"gain": 1, "dead_time_model": "paralyzable"}, "saturated"),
    ([1, 2], [1, 0], {"dead_time_model": "paralyzable"}, "saturated|identify"),
    ([1, 2], [1, 1e-12], {"dead_time_model": "paralyzable"}, "saturated|identify"),
])
def test_paralyzable_calibration_rejects_absence_of_informative_flux_sweep(rates, means, extra, error):
    with pytest.raises(ValueError, match=error):
        fit_photon_counting_rate(np.array(rates), np.array(means), 1.0, **extra)


def test_fit_settings_transfer_to_pileup_detector_on_an_unseen_spectrum():
    tau = 110e-9
    gain = 2.3
    dark = 3
    rates = np.array([6e4, 8e5, 2e6, 6e6])
    time = 0.003
    means = dark + gain * time / (1 / rates + tau)
    fit = fit_photon_counting_rate(
        rates, means, time, dark_frames=np.array([dark - 1, dark, dark + 1], dtype=np.float64)
    )
    heldout_spectrum = torch.tensor([2_000.0, 4_000.0, 7_000.0])
    exposure = 0.001
    scanner = SpectralCT(
        ParallelBeamGeometry(2, 4, 3),
        spectrum=XRaySpectrum(torch.tensor([25.0, 47.0, 73.0]), heldout_spectrum[None]),
        detector=PhotonCountingDetector(
            pileup=PulsePileup(
                dead_time_s=fit.dead_time_s,
                exposure_time_s=exposure,
                energy_thresholds_kev=(20.0,),
            ),
            gain=fit.gain,
            dark_offset=fit.dark_offset,
            read_noise_std=fit.read_noise_std,
        ),
        attenuation_mm_inv=torch.tensor([[0.1, 0.09, 0.04]]),
    )
    heldout_rate = heldout_spectrum.sum().item() / exposure
    reference = dark + gain * exposure / (1 / heldout_rate + tau)
    torch.testing.assert_close(scanner.air_scan(), torch.full_like(scanner.air_scan(), reference))


def test_paralyzable_calibration_transfers_to_detector_at_another_exposure():
    rates = np.array([1.2e5, 1.6e6, 6.5e6, 1.4e7])
    tau, gain, dark = 310e-9, 2.8, 1.6
    means = dark + gain * 0.001 * rates * np.exp(-tau * rates)
    fit = fit_photon_counting_rate(rates, means, 0.001, dark_offset=dark, dead_time_model="paralyzable")
    heldout_spectrum = torch.tensor([800.0, 1250.0, 6750.0])
    exposure = 0.0016
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 2, 1),
        spectrum=XRaySpectrum(torch.tensor([25.0, 47.0, 73.0]), heldout_spectrum[None]),
        detector=PhotonCountingDetector(
            pileup=PulsePileup(
                dead_time_s=fit.dead_time_s, exposure_time_s=exposure,
                energy_thresholds_kev=(0,), dead_time_model=fit.dead_time_model,
            ),
            gain=fit.gain, dark_offset=fit.dark_offset,
        ),
        attenuation_mm_inv=torch.tensor([[0.1, 0.09, 0.04]]),
    )
    heldout_rate = heldout_spectrum.sum().item() / exposure
    reference = dark + gain * exposure * heldout_rate * np.exp(-tau * heldout_rate)
    torch.testing.assert_close(scanner.air_scan(), torch.full_like(scanner.air_scan(), reference))


def test_low_flux_gain_recovers_independent_poisson_readout_variance():
    rng = np.random.default_rng(170)
    gain = 2.4
    dark = -4
    noise_std = 1.5
    repeats = 90_000
    dark_frames = rng.normal(dark, noise_std, repeats)
    counts = rng.poisson(np.array([2, 8, 20, 40])[:, None], size=(4, repeats))
    observations = dark + gain * counts + rng.normal(0, noise_std, counts.shape)
    fit = fit_photon_counting_gain(
        dark_frames,
        observations.mean(axis=1),
        observations.var(axis=1, ddof=1),
        sample_weights=np.linspace(4, 1, len(observations)),
    )
    assert fit.gain == pytest.approx(gain, rel=0.02)
    assert fit.dark_offset == pytest.approx(dark, abs=0.02)
    assert fit.read_noise_std == pytest.approx(noise_std, rel=0.02)
    heldout = dark + gain * rng.poisson(60, repeats) + rng.normal(0, noise_std, repeats)
    prediction = fit.read_noise_std**2 + fit.gain * (heldout.mean() - fit.dark_offset)
    assert prediction == pytest.approx(heldout.var(ddof=1), rel=0.025)


def test_boundary_dead_time_and_disabled_uncalibrated_exposures():
    rates = np.array([2000.0, 4000.0, 8000.0])
    means = np.array([200.0, 400.0, 1e10])
    fit = fit_photon_counting_rate(rates, means, 0.01, sample_weights=np.array([1.0, 2.0, 0.0]))
    assert fit.gain == pytest.approx(10)
    assert fit.dead_time_s < 1e-14
    fixed = fit_photon_counting_rate(rates[:2], means[:2] * 1.02, 0.01, gain=10)
    assert fixed.dead_time_s == 0


@pytest.mark.parametrize(("rates", "means", "kwargs", "error"), [
    ([0.0, 0.0], [1.0, 2.0], {}, "positive absorbed rate"),
    ([1.0, 1.0], [1.0, 2.0], {}, "distinct positive"),
    ([1.0, 2.0], [1.0, 2.0], {"sample_weights": np.array([1.0, 0.0])}, "distinct positive"),
    ([1.0, 2.0], [1.0, 2.0], {"dark_frames": np.array([1.0])}, "at least two"),
    ([1.0, 2.0], [1.0, 2.0], {"dark_frames": np.array([1.0, 1.0]), "dark_offset": 1}, "dark_frames or"),
    ([1.0, 2.0], [1.0, 2.0], {"gain": 0}, "positive"),
    ([1.0, 2.0], [1e-12, 1e-12], {"gain": 1}, "saturated"),
])
def test_fit_rejects_unidentifiable_or_invalid_measurements(rates, means, kwargs, error):
    with pytest.raises(ValueError, match=error):
        fit_photon_counting_rate(np.asarray(rates), np.asarray(means), 1.0, **kwargs)


def test_gain_requires_an_illuminated_shot_noise_slope():
    dark_frames = np.array([-1., 0., 1.])
    with pytest.raises(ValueError, match="positive gain"):
        fit_photon_counting_gain(dark_frames, np.array([3.0, 7.0]), np.array([0.4, 0.7]))
