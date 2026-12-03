import math

import numpy as np
import pytest
import torch

from tactomo.ct.rate_response import RateDependentResponse, _RateDependentReadout


def _readout(*, device="cpu", dead_time=0.01, exposure_time=(0.5, 2.0)):
    knots = np.array([8.0, 26.0, 65.0])
    table = np.array([
        [[0.8, 0.15, 0.0], [0.2, 0.55, 0.4], [0.0, 0.0, 0.5]],
        [[0.7, 0.5, 0.12], [0.15, 0.3, 0.18], [0.0, 0.0, 0.5]],
        [[0.6, 0.65, 0.3], [0.14, 0.1, 0.1], [0.0, 0.0, 0.4]],
    ])
    efficiency = np.array([0.9, 0.6, 0.8])
    spectra = np.array([[17.0, 13.0, 20.0], [12.0, 9.0, 32.0]])
    config = RateDependentResponse(knots, table, exposure_time, dead_time, efficiency)
    readout = _RateDependentReadout(
        torch.tensor([28.0, 53.0, 75.0], dtype=torch.float64), torch.from_numpy(spectra), config,
    )
    return readout.to(device), config, spectra


def _direct_mean(incident, response, knots, exposure_time, dead_time, efficiency):
    absorbed = np.asarray(incident, dtype=np.float64) * efficiency
    summed = absorbed.sum(-1)
    rate = summed / exposure_time
    calculated = np.zeros((*rate.shape, response.shape[1]))
    for ray in np.ndindex(rate.shape):
        for channel in range(response.shape[1]):
            for energy in range(response.shape[2]):
                probability = np.interp(rate[ray], knots, response[:, channel, energy])
                calculated[(*ray, channel)] += probability * absorbed[(*ray, energy)]
    return calculated / (1 + dead_time * rate[..., None])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_mean_interpolates_by_absorbed_rate_and_closes_count_budget(device):
    readout, config, spectra = _readout(device=device)
    fraction = np.array([[[0., 0., 0.], [0.07, 0.7, 0.04]], [[1., 1., 1.], [0.9, 0.4, 0.45]]])
    incident = fraction[..., None, :] * spectra
    expected = _direct_mean(
        incident, config.response, config.rate_knots_hz, np.asarray(config.exposure_time_s),
        config.dead_time_s, config.efficiency,
    )
    fraction = torch.from_numpy(fraction).to(device)
    absolute = torch.from_numpy(incident).to(device)
    actual = readout.means(fraction)
    torch.testing.assert_close(actual, torch.from_numpy(expected).to(device))
    torch.testing.assert_close(actual, readout.photon_means(absolute))
    torch.testing.assert_close(readout._single_photon_response.cpu(), torch.from_numpy(config.response[0] * config.efficiency))
    absorbed = (incident * config.efficiency).sum(-1)
    accepted = absorbed / (1 + config.dead_time_s * absorbed / np.asarray(config.exposure_time_s))
    assert (actual.cpu().numpy().sum(-1) <= accepted + 1e-12).all()
    assert (actual[0, 0] == 0).all()


def test_gradcheck_jvp_vmap_and_inference_mode_path_jacobian():
    readout, config, spectra = _readout()
    lengths = torch.tensor([[0.1, 0.4], [0.8, 1.2], [7.0, 10.]], dtype=torch.float64, requires_grad=True)
    mu = torch.tensor([[0.25, 0.10, 0.04], [0.30, 0.20, 0.13]], dtype=torch.float64)

    def transmission(paths):
        return (-paths @ mu).exp()

    def model(paths):
        return readout.means(transmission(paths))

    torch.autograd.gradcheck(model, (lengths,), raise_exception=True)
    torch.autograd.gradgradcheck(model, (lengths,), raise_exception=True)
    expected = model(lengths)
    with torch.inference_mode():
        actual, jacobian = readout.path_means_and_jacobian(transmission(lengths), mu)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.func.vmap(model)(lengths), expected)
    torch.testing.assert_close(torch.func.vmap(torch.func.jacrev(model))(lengths), jacobian)
    perturbation = torch.tensor([[0.07, -0.01], [-0.06, 0.12], [0.2, 0.3]], dtype=torch.float64)
    _, tangent = torch.func.jvp(model, (lengths,), (perturbation,))
    torch.testing.assert_close(tangent, torch.einsum("...skm,...m->...sk", jacobian, perturbation))

    # A separate scalar hand calculation probes the derivative on each side of
    # the rate clamps through independent finite differences.
    def direct(paths):
        incident = np.exp(-paths @ mu.numpy())[..., None, :] * spectra
        return _direct_mean(
            incident, config.response, config.rate_knots_hz, config.exposure_time_s, config.dead_time_s, config.efficiency,
        )

    epsilon = 1e-5
    baseline = lengths.detach().numpy()
    high = direct(baseline + epsilon * perturbation.numpy())
    low = direct(baseline - epsilon * perturbation.numpy())
    derivative = (high - low) / (2 * epsilon)
    np.testing.assert_allclose(tangent.detach().numpy(), derivative, rtol=1e-7, atol=1e-8)


def test_batched_knot_projection_matches_energy_window_reference_and_gradient():
    rng = np.random.default_rng(547)
    table = rng.uniform(size=(3, 2, 12))
    table /= table.sum(axis=1, keepdims=True) + 1.0
    photons = torch.from_numpy(rng.uniform(0, 4, size=(2, 1, 12))).requires_grad_()
    knots, exposure, dead_time = (0.0, 34.0, 72.0), 0.8, 0.001
    readout = _RateDependentReadout(
        torch.linspace(20., 80., 12, dtype=torch.float64), torch.ones(1, 12, dtype=torch.float64),
        RateDependentResponse(knots, table, exposure, dead_time),
    )
    expected = _direct_mean(photons.detach().numpy(), table, knots, exposure, dead_time, 1.0)
    torch.testing.assert_close(readout.photon_means(photons), torch.from_numpy(expected))
    torch.autograd.gradcheck(readout.photon_means, (photons,), raise_exception=True)
    torch.testing.assert_close(torch.vmap(readout.photon_means)(photons), torch.from_numpy(expected))


def _simulate_arrivals(num, rate, probs, dead_time, time):
    rng = np.random.default_rng(5827)
    start = -2.0
    distribution = np.cumsum(probs)
    channel_counts = np.zeros((num, len(probs)), dtype=np.float64)
    for realization in range(num):
        arrived = np.sort(rng.uniform(start, time, size=rng.poisson(rate * (time - start))))
        next_index = 0
        while next_index < arrived.size:
            event_time = arrived[next_index]
            if event_time >= 0:
                channel = np.searchsorted(distribution, rng.random())
                if channel < len(probs):
                    channel_counts[realization, channel] += 1
            next_index = np.searchsorted(arrived, event_time + dead_time)
    return channel_counts


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_sample_preserves_rate_conditioned_means_and_renewal_covariance(device):
    table = np.array([[[0.9], [0.1]], [[0.0], [0.6]]])
    time, dead_time, rate = 1.25, 0.045, 36.0
    config = RateDependentResponse((0.0, 72.), table, time, dead_time)
    readout = _RateDependentReadout(
        torch.tensor([45.], dtype=torch.float64), torch.tensor([[rate * time]], dtype=torch.float64), config,
    ).to(device)
    count = 9000
    fraction = torch.ones((count, 1), dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(866)
    drawn = readout.sample(fraction, generator)[:, 0].cpu().numpy()
    probabilities = table.mean(0)[:, 0]
    expected = probabilities * rate * time / (1 + dead_time * rate)
    np.testing.assert_allclose(drawn.mean(0), expected, rtol=0.0, atol=0.12)
    assert drawn.sum(1).max() <= math.ceil(time / dead_time)
    covariance = np.cov(drawn.T)
    assert covariance[0, 1] < 0.0
    if device == "cpu":
        direct = _simulate_arrivals(count, rate, probabilities, dead_time, time)
        np.testing.assert_allclose(drawn.mean(0), direct.mean(0), rtol=0, atol=0.17)
        np.testing.assert_allclose(covariance, np.cov(direct.T), rtol=0, atol=0.3)


def test_poisson_sampling_preserves_zeros_and_reuses_seed():
    readout = _RateDependentReadout(
        torch.tensor([35.0]), torch.tensor([[26.0]]),
        RateDependentResponse((0.0, 10.0), torch.tensor([[[1.0], [0.0]], [[0.3], [0.0]]]), 1.0),
    )
    photons = torch.tensor([[26.0], [0.0]]).reshape(2, 1, 1).expand(4000, -1, -1, -1)
    a = readout.photon_sample(photons, torch.Generator().manual_seed(266))
    b = readout.photon_sample(photons, torch.Generator().manual_seed(266))
    torch.testing.assert_close(a, b)
    assert a[..., 1].count_nonzero() == 0
    assert a[:, 1].count_nonzero() == 0
    means = readout.photon_means(photons)
    torch.testing.assert_close(a.mean(0), means[0], atol=0.15, rtol=0)
    torch.testing.assert_close(a.var(0), means[0], atol=0.5, rtol=0)


@pytest.mark.parametrize("knots", [(0.,), (2., 2.), (1., 0.), (-1., 2.), (0., math.inf), (False, 5.)])
def test_invalid_knots_rejected(knots):
    with pytest.raises(ValueError, match="rate"):
        RateDependentResponse(knots, np.ones((2, 1, 1)), 1.0)


def test_response_validation():
    for table in (torch.ones((2, 2, 1)), torch.tensor([[[0.5]], [[float('nan')]]]), torch.tensor([[[-0.02]], [[1.0]]])):
        with pytest.raises(ValueError, match="probabilities"):
            RateDependentResponse((0., 1.), table, 1.0)
    with pytest.raises(ValueError, match="shape"):
        RateDependentResponse((0., 1.), torch.ones((2, 3)), 1.0)
    with pytest.raises(ValueError, match="Exposure times"):
        RateDependentResponse((0., 1.), torch.ones((2, 1, 1)), 0.0)
    with pytest.raises(ValueError, match="dead_time"):
        RateDependentResponse((0., 1.), torch.ones((2, 1, 1)), 1.0, -0.2)
    with pytest.raises(ValueError, match="one exposure time"):
        _readout(exposure_time=(0.5,))
