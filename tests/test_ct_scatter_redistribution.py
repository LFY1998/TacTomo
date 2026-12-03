import io
import itertools
import math

import numpy as np
import pytest
import torch

from tactomo.ct.scatter_redistribution import AdaptiveScatter, RedistributionScatter, ScatterTransition, _RedistributionBlur


def _direct_sum(transmission, incident, transitions, default_width, panel, pitches):
    result = np.zeros((*transmission.shape[:-1], *incident.shape), dtype=np.float64)
    cells = list(np.ndindex(panel))
    for transition in transitions:
        width = default_width if transition.sigma_mm is None else transition.sigma_mm
        widths = width if isinstance(width, tuple) else (width,) * len(panel)
        axis_weights = []
        for size, pitch, sigma in zip(panel, pitches, widths):
            radius = min(size - 1, math.ceil(4 * sigma / pitch))
            values = {0: 1.0} if sigma == 0 else {
                offset: math.exp(-((offset * pitch) / sigma)**2 / 2) for offset in range(-radius, radius + 1)
            }
            total = math.fsum(values.values())
            axis_weights.append({key: value / total for key, value in values.items()})
        for target, source in itertools.product(cells, cells):
            weight = math.prod(weights.get(p - q, 0) for weights, p, q in zip(axis_weights, target, source))
            src, dst = transition.source_bin, transition.destination_bin
            photons = np.maximum(0, 1 - transmission[(slice(None), slice(None), *source, src)])
            result[(slice(None), slice(None), *target, slice(None), dst)] += (
                photons[..., None] * incident[:, src] * (weight * transition.fraction)
            )
    return result


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("panel,pitches,width", [((5,), (0.7,), 0.5), ((4, 3), (1, 0.6), (0.6, 1.2))])
def test_absolute_counts_match_direct_spatial_sum_and_energy_budget(device, panel, pitches, width):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    transitions = (ScatterTransition(2, 0, 0.3), ScatterTransition(2, 1, 0.7, 0.2), ScatterTransition(1, 0, 0.4, 0))
    operation = _RedistributionBlur(RedistributionScatter(transitions, width), panel, pitches, 3).to(device)
    generator = np.random.default_rng(482)
    transmission = generator.uniform(0, 1, size=(2, 3, *panel, 3))
    transmission[0, 1] = 1
    incident = np.array([[0, 40, 12], [0, 0, 120]], dtype=np.float64)
    tx = torch.tensor(transmission, device=device, requires_grad=True)
    spectra = torch.tensor(incident, device=device)
    observed = operation(tx, spectra)
    expected = _direct_sum(transmission, incident, transitions, width, panel, pitches)
    torch.testing.assert_close(observed, torch.as_tensor(expected, device=device), atol=5e-6, rtol=5e-7)
    assert observed[1, ..., 0].min() > 0  # Bin zero has no primary photons in either exposure.
    assert torch.count_nonzero(observed[0, 1]) == 0  # The air view receives no photons from other views.
    axes = tuple(range(2, 2 + len(panel)))
    lost = torch.sum((1 - tx[..., None, :]) * spectra, dim=axes + (-1,))
    assert torch.all(observed.sum(dim=axes + (-1,)) <= lost + 1e-6)
    observed.square().sum().backward()
    assert torch.isfinite(tx.grad).all()


def test_differentiation_replays_transitions_and_supports_functional_transforms():
    operation = _RedistributionBlur(
        RedistributionScatter((ScatterTransition(1, 0, 0.25), ScatterTransition(1, 1, 0.4)), 0.62),
        (3,), (1.0,), 2,
    )
    transmission = torch.tensor([0.15, 0.22, 0.29, 0.36, 0.43, 1.05], dtype=torch.float64)
    transmission = transmission.reshape(1, 1, 3, 2).requires_grad_()
    incident = torch.tensor([[0.0, 60.0], [0.0, 80.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(operation, (transmission, incident), fast_mode=True)
    assert torch.autograd.gradgradcheck(operation, (transmission, incident), fast_mode=True)
    direction = torch.linspace(-1.0, 1.0, 6, dtype=transmission.dtype).reshape_as(transmission)
    value, tangent = torch.func.jvp(lambda tx: operation(tx, incident), (transmission,), (direction,))
    torch.testing.assert_close(value, operation(transmission, incident))
    torch.testing.assert_close(tangent, (operation(transmission + direction * 1e-5, incident) - value) / 1e-5)
    both = torch.stack([transmission, transmission + 0.2])
    torch.testing.assert_close(torch.func.vmap(lambda tx: operation(tx, incident))(both), torch.stack([
        operation(tx, incident) for tx in both
    ]))
    sources = torch.stack([incident, incident + 50])
    torch.testing.assert_close(torch.func.vmap(operation)(both, sources), torch.stack([
        operation(tx, spectrum) for tx, spectrum in zip(both, sources)
    ]))
    forward_jacobian = torch.func.jacfwd(operation, argnums=(0, 1))(transmission, incident)
    reverse_jacobian = torch.func.jacrev(operation, argnums=(0, 1))(transmission, incident)
    for forward, reverse in zip(forward_jacobian, reverse_jacobian):
        torch.testing.assert_close(forward, reverse)


def test_checkpoint_roundtrip_and_exposure_specific_zeros():
    transition = ScatterTransition(2, 0, 0.25)
    scattering = RedistributionScatter((transition,), 0.5)
    original = _RedistributionBlur(scattering, (4,), (1.0,), 3)
    target = _RedistributionBlur(scattering, (4,), (1.0,), 3)
    payload = io.BytesIO()
    torch.save(original.state_dict(), payload)
    payload.seek(0)
    state = torch.load(payload, weights_only=True)
    target.load_state_dict(state)
    transmission = torch.zeros(2, 3, 4, 3)
    incident = torch.tensor([[0.0, 0.0, 50.0], [0.0, 50.0, 0.0]])
    actual = target(transmission, incident)
    torch.testing.assert_close(actual, original(transmission, incident))
    assert torch.count_nonzero(actual[..., 1, :]) == 0
    assert target(transmission[:0], incident).shape == (0, 3, 4, 2, 3)

    mismatched = _RedistributionBlur(RedistributionScatter((ScatterTransition(2, 1, 0.25),), 0.5), (4,), (1.0,), 3)
    with pytest.raises(RuntimeError, match="transition bins"):
        mismatched.load_state_dict(state)


def test_rejects_invalid_transitions_and_geometry():
    with pytest.raises(ValueError, match="indices"):
        ScatterTransition(-1, 0, 0.2)
    with pytest.raises(ValueError, match="below"):
        ScatterTransition(0, 1, 0.2)
    with pytest.raises(ValueError, match="fraction"):
        ScatterTransition(1, 0, 3.0)
    with pytest.raises(ValueError, match="sigma_mm"):
        ScatterTransition(1, 0, 0.3, (0.2, math.nan))
    with pytest.raises(ValueError, match="sum"):
        RedistributionScatter((ScatterTransition(2, 0, 0.6), ScatterTransition(2, 1, 0.41)), 0.7)
    with pytest.raises(ValueError, match="within"):
        _RedistributionBlur(RedistributionScatter((ScatterTransition(3, 0, 0.6),), 0.7), (5,), (1,), 3)
    with pytest.raises(ValueError, match="two-dimensional"):
        _RedistributionBlur(RedistributionScatter((ScatterTransition(2, 0, 0.6),), (0.7, 2)), (5,), (1,), 3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_adaptive_kernel_is_local_to_source_pixel_and_preserves_photon_budget(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    knots = (0.25, 0.5, 0.75)
    kernels = (
        RedistributionScatter((ScatterTransition(1, 0, 1.0),), 0.0),
        RedistributionScatter((ScatterTransition(1, 1, 0.25), ScatterTransition(0, 0, 0.7)), 0.6),
        RedistributionScatter((ScatterTransition(1, 0, 0.4), ScatterTransition(1, 1, 0.6)), 0.9),
    )
    panel, pitch = (7,), (0.7,)
    operation = _RedistributionBlur(AdaptiveScatter(knots, kernels), panel, pitch, 2).to(device)
    loss = np.array([[0.0, 0, 0.44, 0.3, 0.5, 0.52, 0.9], [0.9, 0.25, 0.0, 0.75, 0.58, 0.1, 0.1]]).T
    loss = loss.reshape(1, 1, *panel, 2)
    incident = np.array([[5.0, 10.0], [0.0, 30.0]])
    expected = 0
    for kernel, basis in zip(kernels, np.eye(len(knots))):
        weight = np.interp(loss, knots, basis)
        expected += _direct_sum(1 - loss * weight, incident, kernel.transitions, kernel.sigma_mm, panel, pitch)
    result = operation(torch.tensor(1 - loss, device=device), torch.tensor(incident, device=device))
    torch.testing.assert_close(result, torch.as_tensor(expected, device=device), atol=2e-7, rtol=5e-7)
    removed = (loss[..., None, :] * incident).sum(axis=(2, -1))
    assert np.all(result.sum(dim=(2, -1)).cpu().numpy() <= removed + 1e-6)


def test_adaptive_gradients_and_checkpoint_calibration():
    kernels = tuple(RedistributionScatter((ScatterTransition(0, 0, value),), width) for value, width in (
        (0.2, 0.6), (0.45, 0.3), (0.1, 0.5),
    ))
    model = AdaptiveScatter((0.25, 0.5, 0.75), kernels)
    operation = _RedistributionBlur(model, (6,), (0.5,), 1)
    tx = torch.tensor([0.01, 0.4, 0.6, 0.7, 0.95, 1.03], dtype=torch.float64).reshape(1, 1, 6, 1).requires_grad_()
    incident = torch.tensor([[100.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(operation, (tx, incident))
    assert torch.autograd.gradgradcheck(operation, (tx, incident), fast_mode=True)
    torch.testing.assert_close(
        torch.func.jacfwd(operation, argnums=0)(tx, incident), torch.func.jacrev(operation, argnums=0)(tx, incident),
    )

    state = operation.state_dict()
    _RedistributionBlur(model, (6,), (0.5,), 1).load_state_dict(state)
    changed = _RedistributionBlur(AdaptiveScatter((0.25, 0.6, 0.75), kernels), (6,), (0.5,), 1)
    with pytest.raises(RuntimeError, match="matching detector calibration"):
        changed.load_state_dict(state)
    with pytest.raises(ValueError, match="strictly increasing"):
        AdaptiveScatter((0.5, 0.5 + 1e-12, 0.7), kernels)
