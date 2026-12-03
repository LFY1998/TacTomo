import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ParallelBeamGeometry, PhotonCountingDetector, PulsePileup, SpectralCT, XRaySpectrum
from tactomo.ct.pileup import _PileupReadout


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cupy")
    return request.param


def _values(data):
    return torch.as_tensor(data, dtype=torch.float32)


def _scanner(energies, spectra, attenuation, detector, device, field=None):
    return SpectralCT(
        ParallelBeamGeometry(1, 2, 1, pixel_size=2.0),
        spectrum=XRaySpectrum(_values(energies), _values(spectra), field=None if field is None else _values(field)),
        attenuation_mm_inv=_values(attenuation)[None], detector=detector,
        execution=ExecutionConfig(device=device, differentiable=True),
    )


def _compound_poisson(incident, heights, response, efficiency, thresholds, dead_time, integration_time, durations):
    expected = []
    for ray_spectrum, duration in zip(incident, durations):
        marked_rates = (ray_spectrum * efficiency) @ response
        total = marked_rates.sum()
        single = np.zeros(max(heights) + 1)
        single[heights] = marked_rates / total
        eta = total * integration_time / duration
        poisson = math.exp(-eta)
        order = single.copy()
        counts = np.zeros(len(thresholds))
        for extra in range(35):
            for k, (low, high) in enumerate(zip(thresholds, (*thresholds[1:], None))):
                counts[k] += poisson * order[low:high].sum()
            order = np.convolve(order, single)
            poisson *= eta / (extra + 1)
        expected.append(counts * total / (1 + total * dead_time / duration))
    return np.stack(expected)


def test_identity_marks_match_implicit_incident_energy_pileup(device):
    energy = _values((28, 56))
    spectra = _values(((42, 20), (10, 61)))
    options = dict(efficiency=_values((0.71, 0.88)), integration_time_s=0.013, energy_step_kev=2.0)
    timing = (0.029, (1.1, 0.9), (8, 29, 60, 100))
    implicit = _PileupReadout(energy, spectra, PulsePileup(*timing, **options)).to(device)
    explicit = _PileupReadout(energy, spectra, PulsePileup(
        *timing, **options, pulse_height_kev=energy, pulse_height_response=torch.eye(2),
    )).to(device)
    fraction = _values(((0.32, 0.75), (1.0, 1.0))).to(device)
    torch.testing.assert_close(explicit.means(fraction), implicit.means(fraction))
    absolute = fraction[:, None, :] * spectra.to(device)
    torch.testing.assert_close(explicit.photon_means(absolute), implicit.photon_means(absolute))
    left = explicit.sample(fraction, torch.Generator(device=device).manual_seed(86))
    right = implicit.sample(fraction, torch.Generator(device=device).manual_seed(86))
    torch.testing.assert_close(left, right, atol=0, rtol=0)


@pytest.mark.parametrize("spatial_field", [False, True])
def test_energy_dependent_pulse_height_response_precedes_pileup_and_material_gradients(device, spatial_field):
    energies = (35.0, 71.0)
    spectra = np.array([[64.0, 26.0], [19.0, 82.0]])
    attenuation = np.array([0.15, 0.069])
    efficiency = np.array([0.69, 0.84])
    heights = [7, 22, 45, 72]
    response = np.array([[0.5, 0.35, 0.15, 0.0], [0.05, 0.15, 0.35, 0.45]])
    dead_time, integration_time = 0.029, 0.016
    durations = (1.2, 0.67)
    thresholds = (16, 32, 72, 107)
    fluence = np.array([[0.86, 1.23]]) if spatial_field else None
    config = PulsePileup(
        dead_time, durations, thresholds, integration_time_s=integration_time, efficiency=_values(efficiency),
        pulse_height_kev=_values(heights), pulse_height_response=_values(response),
    )
    scanner = _scanner(energies, spectra, attenuation, PhotonCountingDetector(pileup=config), device, field=fluence)

    def oracle(material):
        incident = spectra * np.exp(-2.0 * material * attenuation)
        if fluence is not None:
            incident *= fluence
        return _compound_poisson(incident, heights, response, efficiency, thresholds, dead_time, integration_time, durations)

    value = 0.63
    scene = torch.full((1, 1, 1, 1), value, device=device, requires_grad=True)
    observed = scanner.simulate(scene)[0, :, :, 0, 0]
    reference = oracle(value)
    slope = (oracle(value + 1e-4) - oracle(value - 1e-4)) / 2e-4
    torch.testing.assert_close(observed, observed.new_tensor(reference), atol=8e-6, rtol=2e-5)
    torch.testing.assert_close(scanner.air_scan()[0, :, :, 0, 0], observed.new_tensor(oracle(0.0)), atol=8e-6, rtol=2e-5)
    _, tangent = torch.func.jvp(scanner.simulate, (scene.detach(),), (torch.ones_like(scene),))
    torch.testing.assert_close(tangent[0, :, :, 0, 0], observed.new_tensor(slope), atol=8e-6, rtol=3e-5)
    probe = observed.new_tensor([[0.5, 0.25, -0.42, 0.22], [0.14, -0.51, 0.42, -0.9]])
    backward, = torch.autograd.grad((observed * probe).sum(), scene)
    torch.testing.assert_close(backward.squeeze(), (observed.new_tensor(slope) * probe).sum(), atol=8e-6, rtol=3e-5)


def test_no_dead_time_matches_the_independent_single_pulse_threshold_response(device):
    energies, spectra, attenuation = (29.0, 61.0), ((110, 50), (50, 110)), (0.23, 0.11)
    efficiency = _values((0.8, 0.6))
    heights = _values((8, 22, 37, 61))
    response = _values(((0.4, 0.4, 0.2, 0.0), (0.1, 0.1, 0.25, 0.55)))
    pileup = PulsePileup(
        0, 1, (20, 37, 61), efficiency=efficiency, pulse_height_kev=heights, pulse_height_response=response,
    )
    # Windows [20,37), [37,61), and [61,∞) use columns 1–3. The
    # first column triggers below every reported window.
    ideal = PhotonCountingDetector(response=response[:, 1:].T * efficiency)
    expected = _scanner(energies, spectra, attenuation, ideal, device)
    actual = _scanner(energies, spectra, attenuation, PhotonCountingDetector(pileup=pileup), device)
    image = _values((0.35, 0.74)).reshape(2, 1, 1, 1).to(device)
    torch.testing.assert_close(actual(image), expected(image))
    torch.testing.assert_close(actual.air_scan(), expected.air_scan())


def test_subthreshold_heights_still_trigger_dead_time_and_can_sum_into_a_reported_bin(device):
    energy, spectra = _values([45.0]), _values([[60.0]])
    efficiency = _values([0.5])
    options = dict(efficiency=efficiency, pulse_height_kev=_values([9.0, 31.0]))
    config = PulsePileup(
        0.03, 1.0, (30, 60), integration_time_s=0, pulse_height_response=_values([[0.75, 0.25]]), **options,
    )
    electronics = _PileupReadout(energy, spectra, config).to(device)
    unit = torch.ones(1, device=device)
    expected = 30.0 * 0.25 / (1 + 30.0 * 0.03)
    torch.testing.assert_close(electronics.means(unit), unit.new_tensor([[expected, 0.0]]))

    # Only 9-keV marks enter the electronics. At least four are required
    # to reach 30 keV, even though the incident photons themselves are 45 keV.
    stacked = PulsePileup(
        0.03, 1.0, (30, 60), integration_time_s=0.02, pulse_height_response=_values([[1.0, 0.0]]), **options,
    )
    electronics = _PileupReadout(energy, spectra, stacked).to(device)
    expected = _compound_poisson(
        np.array([[60.0]]), [9, 31], np.array([[1.0, 0.0]]), np.array([0.5]), (30, 60), 0.03, 0.02, (1.0,),
    )
    observed = electronics.means(unit)
    assert 0 < observed[0, 1] < observed[0, 0]
    torch.testing.assert_close(observed, unit.new_tensor(expected), atol=2e-7, rtol=2e-5)


def test_sampled_height_windows_match_independent_discrete_means(device):
    energies, photons = _values((30, 60)), _values(((42, 65),))
    heights = [12, 30, 50]
    efficiency = np.array([0.71, 0.9])
    response = np.array([[0.65, 0.35, 0.0], [0.25, 0.1, 0.65]])
    thresholds = (20, 40, 75)
    config = PulsePileup(
        0.027, 1.3, thresholds, integration_time_s=0.015, efficiency=_values(efficiency),
        pulse_height_kev=_values(heights), pulse_height_response=_values(response),
    )
    readout = _PileupReadout(energies, photons, config).to(device)
    trials = 6000
    samples = readout.sample(torch.ones(trials, 2, device=device), torch.Generator(device=device).manual_seed(143))[:, 0]
    expected = _compound_poisson(photons.numpy(), heights, response, efficiency, thresholds, 0.027, 0.015, (1.3,))[0]
    tolerance = 5 * samples.std(dim=0) / math.sqrt(trials) + 0.01
    assert torch.all((samples.mean(dim=0) - samples.new_tensor(expected)).abs() < tolerance)


def test_grid_quantizes_recorded_heights_and_merges_collisions(device):
    # Both 5.5 and 6.1 keV round to the 6-keV grid point. The unused 0.3-keV
    # height and the 0.2-keV incident energy do not enter the pulse grid.
    config = PulsePileup(
        0.03, 1, (5, 7, 20), integration_time_s=0.015, energy_step_kev=2, efficiency=_values([0.7, 0.6]),
        pulse_height_kev=_values([0.3, 5.5, 6.1, 20]),
        pulse_height_response=_values([[0, 0.4, 0.6, 0], [0, 0, 0.25, 0.75]]),
    )
    readout = _PileupReadout(_values([0.2, 50]), _values([[25, 50]]), config).to(device)
    fractions = torch.ones(2, device=device)
    expected = _compound_poisson(
        np.array([[25, 50]]), [6, 20], np.array([[1.0, 0.0], [0.25, 0.75]]), np.array([0.7, 0.6]),
        (5, 7, 20), 0.03, 0.015, (1.0,),
    )
    torch.testing.assert_close(readout.means(fractions), fractions.new_tensor(expected))


@pytest.mark.parametrize("integration_time", [0, 0.015])
def test_checkpoints_restore_pulse_height_weights_with_matching_grid_and_timing(device, integration_time):
    energy, spectrum = _values([25, 50]), _values([[40, 80]])

    def readout(probabilities):
        configuration = PulsePileup(
            0.031, 1.2, (20, 42, 80), integration_time_s=integration_time,
            pulse_height_kev=_values([14, 30, 53]), pulse_height_response=_values(probabilities),
        )
        return _PileupReadout(energy, spectrum, configuration).to(device)

    saved = readout([[0.55, 0.30, 0.15], [0.10, 0.25, 0.65]])
    loaded = readout([[0.20, 0.45, 0.35], [0.35, 0.25, 0.40]])
    fraction = _values([[0.38, 0.94], [0.56, 0.5]]).to(device)
    expected = saved.means(fraction)
    assert not torch.allclose(loaded.means(fraction), expected)
    loaded.load_state_dict(saved.state_dict())
    torch.testing.assert_close(loaded.means(fraction), expected)


@pytest.mark.parametrize(("heights", "response"), [
    (None, [[1.0, 0.0], [0.0, 1.0]]), ([12, 40], None),
    ([0, 40], [[1.0, 0.0], [0.0, 1.0]]), ([12, 12], [[1.0, 0.0], [0.0, 1.0]]),
    ([40, 12], [[1.0, 0.0], [0.0, 1.0]]), ([12, math.nan], [[1.0, 0.0], [0.0, 1.0]]),
    ([12, 40], [[1.0, 0.0]]), ([12, 40], [[1.0], [1.0]]),
    ([12, 40], [[0.3, 0.5], [0.0, 1.0]]), ([12, 40], [[0.0, 1.2], [0.0, 1.0]]),
    ([12, 40], [[-0.1, 1.1], [0.0, 1.0]]), ([12, 40], [[math.nan, 1.0], [0.0, 1.0]]),
])
def test_invalid_pulse_height_calibrations_are_rejected(heights, response):
    with pytest.raises(ValueError, match="(?i)pulse.height|response|probabilit|energy"):
        config = PulsePileup(
            0.02, 1.0, (0, 30), pulse_height_kev=None if heights is None else _values(heights),
            pulse_height_response=None if response is None else _values(response),
        )
        _PileupReadout(_values([25, 50]), _values([[1, 1]]), config)
