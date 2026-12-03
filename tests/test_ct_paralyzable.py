import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ParallelBeamGeometry, PhotonCountingDetector, PulsePileup, SpectralCT, XRaySpectrum
from tactomo.ct.pileup import _PileupReadout


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _paralyzable(dead_time, exposure, windows, **kwargs):
    return PulsePileup(dead_time, exposure, windows, dead_time_model="paralyzable", **kwargs)


def _readout(energy, spectra, config, device):
    return _PileupReadout(
        torch.as_tensor(energy, dtype=torch.float64), torch.as_tensor(spectra, dtype=torch.float64), config,
    ).to(device)


@pytest.mark.parametrize("summing", [0.0, 0.014])
def test_window_means_and_gradients_including_after_the_throughput_peak(device, summing):
    durations = (1.2, 0.55)
    dead_time = 0.031
    config = _paralyzable(
        dead_time, durations, (0, 80, 120), integration_time_s=summing,
        efficiency=torch.tensor([0.72], dtype=torch.float64),
        pulse_height_kev=(40,), pulse_height_response=torch.ones(1, 1, dtype=torch.float64),
    )
    photons = (44.0, 73.0)
    readout = _readout([60], [[photons[0]], [photons[1]]], config, device)
    fraction = torch.tensor([[0], [0.19], [0.4], [0.81], [1.0]], dtype=torch.float64, device=device, requires_grad=True)
    source_counts = fraction.new_tensor(photons) * 0.72
    exposure_times = fraction.new_tensor(durations)

    def oracle(transmission):
        absorbed = transmission * source_counts
        rate = absorbed / exposure_times
        eta = rate * summing
        no_extra = (-eta).exp()
        one_extra = eta * no_extra
        mass = torch.stack((no_extra, one_extra, -torch.expm1(-eta) - one_extra), dim=-1)
        accepted = absorbed * (-rate * dead_time).exp()
        return accepted[..., None] * mass

    actual, expected = readout.means(fraction), oracle(fraction)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=5e-13)
    direction = fraction.new_tensor([[0.15], [0.31], [-0.11], [0.22], [1.0]])
    _, actual_tangent = torch.func.jvp(readout.means, (fraction,), (direction,))
    _, expected_tangent = torch.func.jvp(oracle, (fraction,), (direction,))
    torch.testing.assert_close(actual_tangent, expected_tangent, rtol=1e-11, atol=5e-13)
    assert actual_tangent[0, 0, 0] > 0
    assert actual_tangent[-1, 1].sum() < 0  # The second exposure is beyond turnover.

    weights = actual.new_tensor([[0.25, -0.15, 0.92], [-0.41, 0.22, 0.35]])
    measured_gradient, = torch.autograd.grad((actual * weights).sum(), fraction)
    reference_gradient, = torch.autograd.grad((expected * weights).sum(), fraction)
    torch.testing.assert_close(measured_gradient, reference_gradient, rtol=1e-11, atol=5e-13)

    attenuation = fraction.new_tensor([[0.13], [0.45]])
    with torch.inference_mode():
        _, local = readout.path_means_and_jacobian(fraction.detach(), attenuation)
    expected_local = torch.stack([
        torch.func.jvp(oracle, (fraction.detach(),), (-fraction.detach() * coefficient,))[1]
        for coefficient in attenuation
    ], dim=-1)
    torch.testing.assert_close(local, expected_local, rtol=1e-11, atol=5e-13)


def _sample_event_chronology(trials, rate, duration, dead_time, summing, heights, probabilities, windows):
    """Use a stationary Poisson process on the exact interval that can affect the exposure."""
    rng = np.random.default_rng(9386)
    counts = rng.poisson(rate * (duration + dead_time + summing), size=trials)
    valid = np.arange(counts.max())[None, :] < counts[:, None]
    times = np.where(valid, rng.uniform(-dead_time, duration + summing, size=valid.shape), np.inf)
    times.sort(axis=-1)
    previous = np.pad(times[:, :-1], ((0, 0), (1, 0)), constant_values=-np.inf)
    row, start = np.nonzero((times > 0) & (times < duration) & (previous <= times - dead_time))
    marks = np.where(valid, rng.choice(heights, p=probabilities, size=valid.shape), 0)
    cumulative = np.pad(marks.cumsum(-1), ((0, 0), (1, 0)))
    end = (times[row] <= times[row, start, None] + summing).sum(-1)
    bins = np.searchsorted(windows, cumulative[row, end] - cumulative[row, start], side="right") - 1
    reported = bins >= 0
    pulses = np.zeros((trials, len(windows)), dtype=np.int64)
    np.add.at(pulses, (row[reported], bins[reported]), 1)
    return pulses


def _compare_sample_means(left, right, absolute_margin):
    standard_error = np.sqrt(left.var(0, ddof=1) / len(left) + right.var(0, ddof=1) / len(right))
    difference = np.abs(left.mean(0) - right.mean(0))
    bound = 5 * standard_error + absolute_margin
    assert np.all(difference < bound), (difference, bound)


def _compare_marked_moments(actual, expected):
    _compare_sample_means(actual, expected, 0.015)
    # The mean of centered products estimates the covariance matrix.
    a, b = actual - actual.mean(0), expected - expected.mean(0)
    _compare_sample_means(a[:, :, None] * a[:, None, :], b[:, :, None] * b[:, None, :], 0.035)


def test_sample_matches_stationary_chronology_and_conditional_mark_statistics(device):
    rate, duration, dead_time, summing = 35.0, 1.0, 0.032, 0.030
    heights, probabilities, windows = (13, 43), (0.45, 0.55), (0, 46, 80, 125)
    config = _paralyzable(
        dead_time, duration, windows, integration_time_s=summing,
        efficiency=torch.tensor([0.7, 0.875], dtype=torch.float64), pulse_height_kev=heights,
        pulse_height_response=torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64),
    )
    # The two absorbed streams are both 17.5/s, before marking.
    readout = _readout([31, 55], [[25, 20]], config, device)
    trials = 16000
    fraction = torch.ones(trials, 2, dtype=torch.float64, device=device)
    observed = readout.sample(fraction, torch.Generator(device=device).manual_seed(315))[:, 0].cpu().numpy()
    reference = _sample_event_chronology(trials, rate, duration, dead_time, summing, heights, probabilities, windows)
    _compare_marked_moments(observed, reference)
    totals = observed.sum(-1)
    ref_totals = reference.sum(-1)
    trigger_rate = rate * math.exp(-rate * dead_time)
    interval = min(duration, dead_time)
    # Accepted starts have zero pair intensity within dead time and the
    # product intensity beyond it, since their preceding gaps are disjoint.
    variance = trigger_rate * duration - trigger_rate**2 * interval * (2 * duration - interval)
    assert totals.mean() == pytest.approx(trigger_rate * duration, abs=0.08)
    assert totals.var(ddof=1) == pytest.approx(variance, abs=0.17)

    middle = round(trigger_rate * duration)
    _compare_marked_moments(observed[totals == middle], reference[ref_totals == middle])
    # A high fraction of low marks correlates with more accepted starts.
    # Drawing marks independently after sampling the total misses this.
    for select in (lambda n: (n > 0) & (n <= middle - 2), lambda n: n >= middle + 3):
        keep, keep_ref = select(totals), select(ref_totals)
        _compare_sample_means(
            observed[keep] / totals[keep, None], reference[keep_ref] / ref_totals[keep_ref, None], 0.01,
        )


def test_short_exposure_has_at_most_one_trigger_and_can_sum_after_close(device):
    rate, duration, dead_time, summing = 24.0, 0.012, 0.040, 0.031
    config = _paralyzable(dead_time, duration, (0, 80), integration_time_s=summing)
    readout = _readout([40], [[rate * duration]], config, device)
    fraction = torch.ones(12000, 1, dtype=torch.float64, device=device)
    seed = 521
    first = readout.sample(fraction, torch.Generator(device=device).manual_seed(seed))[:, 0]
    second = readout.sample(fraction, torch.Generator(device=device).manual_seed(seed))[:, 0]
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert (first.sum(-1) <= 1).all()
    trigger_probability = rate * duration * math.exp(-rate * dead_time)
    single = math.exp(-rate * summing)
    assert first[:, 1].any()
    torch.testing.assert_close(
        first.mean(0), first.new_tensor([single, 1 - single]) * trigger_probability, rtol=0, atol=0.013,
    )
    empty = readout.sample(torch.zeros_like(fraction[:3]), torch.Generator(device=device).manual_seed(seed))
    assert torch.count_nonzero(empty) == 0


def test_zero_dead_time_has_the_same_limit_in_both_modes(device):
    fraction = torch.tensor([[0.2, 0.6], [0.4, 0.9]], dtype=torch.float64, device=device)
    timing = (0, (0.1, 0.2), (0, 31, 50))
    paralyzable = _readout([27, 55], [[11, 5], [5, 14]], _paralyzable(*timing), device)
    default = _readout([27, 55], [[11, 5], [5, 14]], PulsePileup(*timing), device)
    torch.testing.assert_close(paralyzable.means(fraction), default.means(fraction), rtol=0, atol=0)


def _inverse_scanner(device, *, first_exposure=(3.0, 1.0), field=None):
    config = _paralyzable(
        0.125, (1.0, 0.5), (0, 41, 70), integration_time_s=0.054, pulse_height_kev=(10, 27, 54),
        pulse_height_response=torch.tensor([[0.2, 0.75, 0.05], [0.05, 0.27, 0.68]]),
    )
    source = XRaySpectrum(torch.tensor([28.0, 54.0]), torch.tensor([first_exposure, (0.5, 2.5)]), field=field)
    return SpectralCT(
        ParallelBeamGeometry(1, 2, 3, detector_spacing=0.28, pixel_size=2.0),
        spectrum=source, attenuation_mm_inv=torch.tensor([[0.11, 0.071], [0.24, 0.095]]),
        detector=PhotonCountingDetector(pileup=config), execution=ExecutionConfig(device=device, differentiable=True),
    )


def test_ascending_branch_joint_inverse_recovers_paths_and_propagates_raw_gradients(device):
    field = torch.tensor([[1.0, 0.96], [0.81, 1.05], [0.95, 1.06]])
    scanner = _inverse_scanner(device, field=field)
    scene = torch.tensor([[0.57, 0.33], [0.19, 0.73]], device=device).reshape(2, 2, 1, 1).requires_grad_()
    measured = scanner.simulate(scene)
    paths = scanner.decompose_material_paths(measured, iterations=12)
    expected = (2 * scene).expand_as(paths)
    torch.testing.assert_close(paths, expected, rtol=8e-5, atol=1e-5)

    probe = paths.new_tensor([0.61, -0.35])[None, :, None, None] * torch.ones_like(paths)
    raw_gradient, = torch.autograd.grad((paths * probe).sum(), measured, retain_graph=True)
    assert torch.isfinite(raw_gradient).all() and raw_gradient.norm() > 0
    scene_gradient, = torch.autograd.grad((paths * probe).sum(), scene)
    torch.testing.assert_close(scene_gradient, 2 * probe.sum((2, 3), keepdim=True), rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize(("first_exposure", "spatial_factor"), [
    pytest.param((6.0, 2.0), None, id="at-turnover"),
    pytest.param((6.5, 2.0), None, id="past-turnover"),
    pytest.param((3.0, 1.0), 2.0, id="one-cell-at-turnover"),
    pytest.param((3.0, 1.0), 2.125, id="one-cell-past-turnover"),
])
def test_joint_inverse_rejects_open_beam_turnover_even_with_attenuated_measurements(device, first_exposure, spatial_factor):
    field = None
    if spatial_factor is not None:
        field = torch.ones(2, 3, 2)
        field[0, 1] = spatial_factor
    scanner = _inverse_scanner(device, first_exposure=first_exposure, field=field)
    # Attenuation brings the measured rays below the turnover rate. The
    # calibrated open-beam domain nevertheless includes both branches.
    measured = scanner.simulate(torch.ones(1, 2, 1, 1, device=device))
    assert torch.isfinite(measured).all()
    with pytest.raises(ValueError, match="turnover|ascending"):
        scanner.decompose_material_paths(measured)


def test_invalid_paralyzable_configuration():
    with pytest.raises(ValueError, match="dead_time_model|paralyzable"):
        PulsePileup(0.02, 1.0, (0,), dead_time_model="extendable")
    with pytest.raises(ValueError, match="positive"):
        _paralyzable(0.02, 0, (0,))
    with pytest.raises(ValueError, match="integration_time_s"):
        _paralyzable(0.02, 1.0, (0,), integration_time_s=0.03)
