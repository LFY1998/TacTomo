import math

import pytest
import torch

from tactomo.ct import PulsePileup
from tactomo.ct.pileup import _PileupReadout


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


DENSE = ((0.10, 0.49, 0.20, 0.14, 0.07), (0.05, 0.20, 0.39, 0.27, 0.09), (0.02, 0.08, 0.17, 0.29, 0.44))
SPARSE = ((0.0, 0.91, 0.09, 0.0, 0.0), (0.0, 0.0, 0.81, 0.19, 0.0), (0.0, 0.0, 0.0, 0.06, 0.94))


def _fixture(device, *, thresholds, dead_time, summing, probabilities, spatial):
    energy = torch.tensor([24, 50, 82], dtype=torch.float64)
    photons = torch.tensor([[70, 27, 12], [11, 36, 68]], dtype=torch.float64)
    config = PulsePileup(
        dead_time, (1.2, 0.8), thresholds, integration_time_s=summing,
        efficiency=torch.tensor([0.74, 0.85, 0.91], dtype=torch.float64),
        pulse_height_kev=(8, 18, 33, 53, 86), pulse_height_response=torch.tensor(probabilities, dtype=torch.float64),
    )
    readout = _PileupReadout(energy, photons, config).to(device)
    attenuation = energy.new_tensor([[0.132, 0.098, 0.068], [0.33, 0.19, 0.14]]).to(device)
    generator = torch.Generator().manual_seed(543)
    transmission = 0.05 + 0.8 * torch.rand((2, 3, 2, 3), generator=generator, dtype=torch.float64).to(device)
    # Incident spectra vary over views, detector cells, exposures and energies.
    incident = None
    if spatial:
        factors = torch.linspace(0.46, 1.23, 36, dtype=torch.float64).reshape(3, 2, 2, 3)
        incident = (photons * factors).to(device)
    return readout, attenuation, transmission, incident


def _directional_reference(readout, transmission, attenuation, incident):
    def means(value):
        if incident is None:
            return readout.means(value)
        return readout.photon_means(value.unsqueeze(-2) * incident)

    derivatives = []
    for coefficient in attenuation.unbind():
        counts, tangent = torch.func.jvp(means, (transmission,), (-transmission * coefficient,))
        derivatives.append(tangent)
    return counts, torch.stack(derivatives, dim=-1)


@pytest.mark.parametrize(("thresholds", "dead_time", "summing", "probabilities", "spatial"), [
    pytest.param((0, 26, 59, 82, 101), 0.025, 0.014, DENSE, True, id="dense-spatial"),
    pytest.param((14, 55, 95), 0.036, 0.018, SPARSE, False, id="sparse"),
    pytest.param((0, 26, 59, 82), 0.025, 0, DENSE, True, id="no-summing"),
    pytest.param((9, 30, 62, 105), 0, 0, SPARSE, False, id="no-dead-time"),
    pytest.param((0, 2, 5), 0.033, 0.012, DENSE, True, id="all-overflow"),
    pytest.param((0, 11, 15), 0.033, 0.012, DENSE, True, id="all-pairs-overflow"),
])
def test_local_pileup_jacobian_matches_ad_on_window_counts(device, thresholds, dead_time, summing, probabilities, spatial):
    readout, attenuation, transmission, incident = _fixture(
        device, thresholds=thresholds, dead_time=dead_time, summing=summing, probabilities=probabilities, spatial=spatial,
    )
    transmission[0, 0, 0] = 0
    transmission[0, 1, 1] *= 1e-8
    transmission[1, 2, 0, 1] = 0
    expected = _directional_reference(readout, transmission, attenuation, incident)
    with torch.inference_mode():
        # The local Jacobian must still be available during inference.
        actual = readout.path_means_and_jacobian((transmission * 1), attenuation, incident_spectrum=incident)
    assert actual[0].shape == (2, 3, 2, 2, len(thresholds))
    assert actual[1].shape == (2, 3, 2, 2, len(thresholds), 2)
    for observed, target in zip(actual, expected):
        torch.testing.assert_close(observed, target, atol=4e-12, rtol=3e-11)
        torch.testing.assert_close(observed[0, 0, 0], torch.zeros_like(observed[0, 0, 0]), atol=0, rtol=0)


def test_rare_high_window_path_derivative_matches_poisson_tail_without_cancellation(device):
    config = PulsePileup(
        1e-4, 1.0, (0, 160), integration_time_s=5e-5,
        pulse_height_kev=(40,), pulse_height_response=torch.ones((1, 1), dtype=torch.float64),
    )
    readout = _PileupReadout(
        torch.tensor([57.0], dtype=torch.float64), torch.tensor([[20.0]], dtype=torch.float64), config,
    ).to(device)
    attenuation = torch.tensor([[0.08]], dtype=torch.float64, device=device)
    values = [0.0, 1e-9, 1e-4, 0.5, 1.0]
    transmission = attenuation.new_tensor(values)[:, None]
    counts, jacobian = readout.path_means_and_jacobian(transmission, attenuation)

    probability, derivative = [], []
    for value in values:
        rate = 20 * value
        eta = rate * config.integration_time_s
        tail = math.exp(-eta) * math.fsum(eta**count / math.factorial(count) for count in range(3, 16))
        dtail = math.exp(-eta) * eta**2 / 2 * config.integration_time_s
        live = 1 / (1 + config.dead_time_s * rate)
        probability.append(rate * live * tail)
        derivative.append(-0.08 * rate * (live**2 * tail + rate * live * dtail))
    torch.testing.assert_close(counts[:, 0, 1], counts.new_tensor(probability), rtol=4e-11, atol=0)
    torch.testing.assert_close(jacobian[:, 0, 1, 0], counts.new_tensor(derivative), rtol=4e-11, atol=0)


def test_rare_high_window_can_cross_cutoff_before_the_total_order_tail(device):
    config = PulsePileup(
        1e-4, 1.0, (0, 106), integration_time_s=5e-5,
        pulse_height_kev=(7, 65), pulse_height_response=torch.tensor([[0.83, 0.17]], dtype=torch.float64),
    )
    readout = _PileupReadout(
        torch.tensor([57.0], dtype=torch.float64), torch.tensor([[20.0]], dtype=torch.float64), config,
    ).to(device)
    attenuation = torch.tensor([[0.08]], dtype=torch.float64, device=device)
    values = [1e-9, 1e-5, 0.5, 1.0]
    counts, jacobian = readout.path_means_and_jacobian(attenuation.new_tensor(values)[:, None], attenuation)
    # At the second pulse order, 65 + 65 exceeds the cutoff while the
    # other sums remain below it. Enumerate the high-mark count per order.
    window = [math.fsum(
        math.comb(order, high) * 0.17**high * 0.83**(order - high)
        for high in range(order + 1) if 7 * order + 58 * high >= 106
    ) for order in range(1, 21)]
    probability, derivative = [], []
    for value in values:
        rate = 20 * value
        eta = rate * config.integration_time_s
        poisson = [math.exp(-eta) * eta**index / math.factorial(index) for index in range(len(window))]
        poisson_slope = [previous - next_value for previous, next_value in zip([0, *poisson], poisson)]
        tail = math.fsum(mass * weight for mass, weight in zip(poisson, window))
        dtail = config.integration_time_s * math.fsum(slope * weight for slope, weight in zip(poisson_slope, window))
        live = 1 / (1 + config.dead_time_s * rate)
        probability.append(rate * live * tail)
        derivative.append(-0.08 * rate * (live**2 * tail + rate * live * dtail))
    torch.testing.assert_close(counts[:, 0, 1], counts.new_tensor(probability), atol=0, rtol=4e-11)
    torch.testing.assert_close(jacobian[:, 0, 1, 0], counts.new_tensor(derivative), atol=0, rtol=4e-11)


def test_reverse_over_local_jacobian_and_outer_forward_ad_match_independent_finite_difference(device):
    readout, attenuation, transmission, incident = _fixture(
        device, thresholds=(0, 34, 65, 91), dead_time=0.02, summing=0.013, probabilities=DENSE, spatial=True,
    )
    transmission = transmission[:1, :1, :1].requires_grad_()
    incident = incident[:1, :1]
    direction = attenuation.new_tensor([0.16, -0.05, 0.12]).reshape_as(transmission)

    def evaluate(value):
        return readout.path_means_and_jacobian(value, attenuation, incident_spectrum=incident)

    delta = 1e-5
    point = transmission.detach()
    above = _directional_reference(readout, point + delta * direction, attenuation, incident)
    below = _directional_reference(readout, point - delta * direction, attenuation, incident)
    expected = tuple((high - low) / (2 * delta) for high, low in zip(above, below))

    counts, jacobian = evaluate(transmission)
    count_probe = counts.new_tensor([-0.1, 0.6, 0.22, 0.33, 0.04, 0.11, -0.38, 0.45]).reshape_as(counts)
    jacobian_probe = torch.linspace(-0.3, 0.5, jacobian.numel(), dtype=jacobian.dtype, device=device).reshape_as(jacobian)
    objective = (counts * count_probe).sum() + (jacobian * jacobian_probe).sum()
    gradient, = torch.autograd.grad(objective, transmission)
    reference = (expected[0] * count_probe).sum() + (expected[1] * jacobian_probe).sum()
    torch.testing.assert_close((gradient * direction).sum(), reference, atol=5e-8, rtol=2e-8)

    _, outer = torch.func.jvp(evaluate, (point,), (direction,))
    for observed, target in zip(outer, expected):
        torch.testing.assert_close(observed, target, atol=5e-8, rtol=2e-8)
