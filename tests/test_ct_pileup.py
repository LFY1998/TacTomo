import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    FanBeamGeometry,
    FlatFieldCalibration,
    GaussianScatter,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    PulsePileup,
    SpectralCT,
    XRaySpectrum,
)
from tactomo.ct.pileup import _PileupReadout


def _scanner(config, *, device="cpu", scatter=None, dark_offset=0.0, gain=1.0):
    return SpectralCT(
        ParallelBeamGeometry(1, 2, 1, pixel_size=2),
        spectrum=XRaySpectrum(torch.tensor([40.0]), torch.tensor([[36.0], [45.0]])),
        attenuation_mm_inv=torch.tensor([[0.08]]),
        detector=PhotonCountingDetector(pileup=config, dark_offset=dark_offset, gain=gain),
        scatter=scatter,
        execution=ExecutionConfig(device=device, differentiable=True),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_monoenergetic_windows_and_material_gradient(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cupy")
    dead_time, integration_time = 0.04, 0.02
    exposures = (1.2, 0.6)
    scanner = _scanner(
        PulsePileup(dead_time, exposures, (20, 80, 120), integration_time_s=integration_time),
        device=device,
    )
    scene = torch.tensor([[[[0.6]]]], device=device, requires_grad=True)
    incident = torch.tensor([36.0, 45.0], device=device) * torch.exp(-0.16 * scene.reshape(-1))
    t = torch.tensor(exposures, device=device)
    first = torch.exp(-incident * integration_time / t)
    second = first * incident * integration_time / t
    accepted = incident / (1 + incident * dead_time / t)
    reference = accepted[:, None] * torch.stack((first, second, 1 - first - second), dim=-1)
    influence = torch.tensor([[0.2, -0.4, 0.9], [1.0, 0.3, -1.0]], device=device)
    counts = scanner(scene)
    assert tuple(counts.shape) == (1, 2, 3, 2, 1)
    torch.testing.assert_close(counts[0, :, :, 0, 0], reference, rtol=2e-5, atol=4e-6)
    gradient, = torch.autograd.grad((counts[0, :, :, 0, 0] * influence).sum(), scene)
    expected_gradient, = torch.autograd.grad((reference * influence).sum(), scene)
    torch.testing.assert_close(gradient, expected_gradient, rtol=2e-5, atol=5e-6)
    _, tangent = torch.func.jvp(scanner, (scene.detach(),), (torch.ones_like(scene),))
    torch.testing.assert_close(
        (tangent[0, :, :, 0, 0] * influence).sum(), expected_gradient.squeeze(), rtol=2e-5, atol=5e-6,
    )
    torch.testing.assert_close(scanner.air_scan(), scanner(torch.zeros_like(scene))[..., :1, :])


def test_polychromatic_means_match_independent_poisson_mark_convolution():
    config = PulsePileup(0.03, 1.0, (35, 65, 100, 150), integration_time_s=0.02)
    source = np.array([70.0, 30.0])
    energies = np.array([30, 55])
    readout = _PileupReadout(torch.tensor(energies, dtype=torch.float64), torch.tensor([source.tolist()]), config)
    calculated = readout.means(torch.ones(2))[0].numpy()

    distribution = np.zeros(energies.max() + 1)
    distribution[energies] = source / source.sum()
    marks = distribution.copy()
    eta = source.sum() * config.integration_time_s
    probability = math.exp(-eta)
    expected = np.zeros(4)
    edges = (*config.energy_thresholds_kev, np.inf)
    for order in range(1, 35):
        for k, (left, right) in enumerate(zip(edges, edges[1:])):
            allowed = (np.arange(marks.size) >= left) & (np.arange(marks.size) < right)
            expected[k] += probability * marks[allowed].sum()
        marks = np.convolve(marks, distribution)
        probability *= eta / order
    expected *= source.sum() / (1 + source.sum() * config.dead_time_s)
    np.testing.assert_allclose(calculated, expected, rtol=2e-5, atol=1e-6)


def test_rare_high_energy_pileup_survives_low_flux_roundoff():
    config = PulsePileup(1e-4, 1.0, (0, 160), integration_time_s=5e-5)
    readout = _PileupReadout(torch.tensor([40.0]), torch.tensor([[20.0]]), config)
    fraction = torch.ones(1, requires_grad=True)
    mean = readout.means(fraction)[0, 1]
    eta = 20 * config.integration_time_s
    probability = math.exp(-eta) * math.fsum(eta**m / math.factorial(m) for m in range(3, 15))
    expected = 20 / (1 + 20 * config.dead_time_s) * probability
    assert mean.item() == pytest.approx(expected, rel=2e-5, abs=1e-18)
    gradient, = torch.autograd.grad(mean, fraction)
    assert torch.isfinite(gradient).all() and (gradient > 0).all()


def test_zero_incident_flux_has_finite_gradient_with_enabled_pileup():
    config = PulsePileup(0.02, 1.0, (0, 80))
    readout = _PileupReadout(torch.tensor([40.0]), torch.tensor([[25.0]]), config)
    fraction = torch.zeros(1, requires_grad=True)
    mean = readout.means(fraction)
    torch.testing.assert_close(mean, torch.zeros_like(mean))
    gradient, = torch.autograd.grad(mean.sum(), fraction)
    torch.testing.assert_close(gradient, torch.tensor([25.0]))


def _event_simulation(trials, config, rng):
    # Simulate arrivals in real time and discard a pre-exposure warm-up.
    # The last pulse may integrate beyond the end of the exposure.
    starts = -1.0
    stop = config.exposure_time_s + config.dead_time_s
    output = np.zeros((trials, len(config.energy_thresholds_kev)))
    for trial in range(trials):
        photons = rng.poisson(66 * (stop - starts))
        arrival = np.sort(rng.uniform(starts, stop, size=photons))
        energies = rng.choice((30, 50), size=photons, p=(42 / 66, 24 / 66))
        photon = 0
        while photon < photons and arrival[photon] < config.exposure_time_s:
            start = arrival[photon]
            if start >= 0:
                summed_until = np.searchsorted(arrival, start + config.integration_time_s)
                energy = energies[photon:summed_until].sum()
                k = np.searchsorted(config.energy_thresholds_kev, energy, side="right") - 1
                if k >= 0:
                    output[trial, k] += 1
            photon = np.searchsorted(arrival, start + config.dead_time_s)
    return output


def test_stationary_samples_match_independent_event_simulation_in_mean_and_covariance():
    config = PulsePileup(0.03, 1.3, (0, 60, 100), integration_time_s=0.017)
    readout = _PileupReadout(
        torch.tensor([30.0, 50.0]), torch.tensor([[42.0, 24.0]]) * config.exposure_time_s, config,
    )
    trials = 7000
    pulses = readout.sample(torch.ones(trials, 2), torch.Generator().manual_seed(271))[:, 0].numpy()
    direct = _event_simulation(trials, config, np.random.default_rng(669))
    expected = readout.means(torch.ones(2))[0].numpy()
    np.testing.assert_allclose(pulses.mean(axis=0), expected, atol=0.18)
    np.testing.assert_allclose(pulses.mean(axis=0), direct.mean(axis=0), atol=0.22)
    np.testing.assert_allclose(np.cov(pulses.T), np.cov(direct.T), atol=0.46)
    assert pulses.sum(axis=-1).var() < 0.2 * pulses.sum(axis=-1).mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_renewal_sampler_is_seeded_and_sub_poisson():
    device = torch.device("cuda")
    config = PulsePileup(0.02, 1.1, (0, 75), integration_time_s=0.01)
    readout = _PileupReadout(torch.tensor([40.0, 70.0]), torch.tensor([[60.0, 32.0]]), config).to(device)
    fraction = torch.ones(5000, 2, device=device)
    first = readout.sample(fraction, torch.Generator(device=device).manual_seed(51))
    second = readout.sample(fraction, torch.Generator(device=device).manual_seed(51))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    means = readout.means(fraction)[0]
    torch.testing.assert_close(first.mean(0), means, rtol=0, atol=0.25)
    occupancy = 92 * config.dead_time_s / config.exposure_time_s
    variance = 92 / (1 + occupancy)**3
    assert abs(first.sum(dim=-1).var().item() - variance) < 0.8


@pytest.mark.parametrize("dead_time", [0, 0.03])
def test_zero_summing_and_all_energy_bins_below_photon_energy(dead_time):
    config = PulsePileup(dead_time, 2.0, (0, 10, 20), integration_time_s=0)
    readout = _PileupReadout(torch.tensor([40.0]), torch.tensor([[25.0]]), config)
    expected = torch.tensor([[0, 0, 25 / (1 + 25 * dead_time / 2)]])
    torch.testing.assert_close(readout.means(torch.ones(1)), expected)
    samples = readout.sample(torch.ones(15, 1), torch.Generator().manual_seed(12))
    assert tuple(samples.shape) == (15, 1, 3)
    assert not samples[..., :2].any()


def test_pileup_monotone_thickness_and_raw_count_inverse():
    scanner = _scanner(PulsePileup(0.03, (1.0, 0.5), (0,)), dark_offset=2.0, gain=2.75)
    fractions = torch.tensor([0.2, 0.6, 0.9]).reshape(-1, 1, 1, 1)
    raw = scanner(fractions)
    thickness = scanner.material_equivalent_paths(raw, material_index=0, max_path_mm=3)
    torch.testing.assert_close(thickness, torch.broadcast_to(2 * fractions.reshape(-1, 1, 1, 1, 1), raw.shape))
    measured = (raw - 2.0) * 1.4 + 12.0
    calibration = FlatFieldCalibration(flat=(scanner.air_scan() - 2.0) * 1.4 + 12.0, dark=12.0)
    corrected = scanner.material_equivalent_paths(measured, material_index=0, max_path_mm=3, calibration=calibration)
    torch.testing.assert_close(corrected, thickness)
    expected = (2 * fractions).expand(-1, -1, 2, 1)
    torch.testing.assert_close(scanner.decompose_material_paths(raw), expected, atol=6e-6, rtol=2e-5)

    multiple_windows = _scanner(PulsePileup(0.03, (1.0, 0.5), (0, 80)))
    with pytest.raises(ValueError, match="monotonic"):
        multiple_windows.material_equivalent_paths(multiple_windows(fractions), material_index=0, max_path_mm=20)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_two_material_inverse_uses_calibrated_pulse_heights_and_spatial_illumination(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cupy")
    geometry = FanBeamGeometry((4, 6), 3, 7, 22.0, 15.0, 1.43, pixel_size=0.83)
    config = PulsePileup(
        0.008, (1.0, 0.8), (20.0, 46.0, 65.0, 100.0), integration_time_s=0.0035,
        efficiency=torch.tensor([0.93, 0.79, 0.64]),
        pulse_height_kev=(16.0, 28.0, 52.0, 61.0, 78.0, 89.0),
        pulse_height_response=torch.tensor([
            [0.14, 0.86, 0, 0, 0, 0], [0.04, 0.11, 0.8, 0.05, 0, 0], [0.02, 0.07, 0.06, 0.09, 0.71, 0.05],
        ]),
    )
    execution = ExecutionConfig(device=device, differentiable=True)
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(
            torch.tensor([28.0, 52.0, 78.0]), torch.tensor([[82.0, 42.0, 9.0], [15.0, 27.0, 123.0]]),
            field=torch.linspace(0.55, 1.44, 21).reshape(7, 3),
        ),
        attenuation_mm_inv=torch.tensor([[0.32, 0.119, 0.065], [0.09, 0.075, 0.069]]),
        detector=PhotonCountingDetector(pileup=config, gain=1.5, dark_offset=4.0),
        scatter=GaussianScatter(0.12, 1.4), execution=execution, ray_chunk_size=10,
    )
    scene = torch.rand((1, 2, 4, 6), generator=torch.Generator().manual_seed(13)).to(device) * 0.8
    expected = CTSimulator(geometry, execution=execution).project(scene)
    with torch.inference_mode():
        raw = scanner.simulate(scene)
        scatter = scanner.scatter_signal(scene)
        estimate = scanner.decompose_material_paths(raw, scatter=scatter, iterations=8)
    torch.testing.assert_close(estimate, expected, atol=2e-5, rtol=1e-5)

    # External electronics change both air and object counts. Scatter remains
    # a marginal change in the same readout units, without another dark term.
    gain, dark = 1.7, 15.0
    calibration = FlatFieldCalibration(flat=(scanner.air_scan() - 4) * gain + dark, dark=dark)
    raw = ((raw - 4) * gain + dark).requires_grad_(True)
    estimates = scanner.decompose_material_paths(raw, scatter=scatter * gain, calibration=calibration, iterations=8)
    derivative, = torch.autograd.grad(estimates.square().mean(), raw)
    torch.testing.assert_close(estimates, expected, atol=2e-5, rtol=1e-5)
    assert torch.isfinite(derivative).all() and derivative.abs().max() > 0


def test_scatter_is_marginal_signal_with_pileup_and_excludes_dark_offset():
    config = PulsePileup(0.03, 1.0, (0, 80), efficiency=torch.tensor([0.8]))
    scatter = GaussianScatter(fraction=0.2, sigma_mm=1.0)
    plus = _scanner(config, scatter=scatter, dark_offset=13.0, gain=2.5)
    primary = _scanner(config, dark_offset=13.0, gain=2.5)
    native = _scanner(config, scatter=scatter)
    image = torch.ones(1, 1, 1, 1)
    torch.testing.assert_close(plus.scatter_signal(image), plus(image) - primary(image), atol=2e-6, rtol=4e-6)
    torch.testing.assert_close(plus.scatter_signal(image), native.scatter_signal(image) * 2.5)

    pulse = native.sample(image, generator=torch.Generator().manual_seed(19))
    readout = plus.sample(image, generator=torch.Generator().manual_seed(19))
    torch.testing.assert_close(readout, pulse * 2.5 + 13.0)


def test_pileup_calibration_validation():
    with pytest.raises(ValueError, match="0 <= integration"):
        PulsePileup(0.02, 1.0, (20, 50), integration_time_s=0.03)
    with pytest.raises(ValueError, match="positive"):
        PulsePileup(0.02, 0, (20, 50))
    with pytest.raises(ValueError, match="strictly increasing"):
        PulsePileup(0.02, 1.0, (20, 20))
    config = PulsePileup(0.02, 1.0, (20, 50))
    with pytest.raises(ValueError, match="instead of response"):
        SpectralCT(
            ParallelBeamGeometry(1, 2, 1),
            spectrum=XRaySpectrum(torch.tensor([40.0]), torch.tensor([[10.0]])),
            attenuation_mm_inv=torch.tensor([[0.08]]),
            detector=PhotonCountingDetector(response=torch.ones(1, 1), pileup=config),
            execution=ExecutionConfig(device="cpu"),
        )
    with pytest.raises(ValueError, match="one exposure time"):
        _scanner(PulsePileup(0.02, (1.0,), (0,)))
