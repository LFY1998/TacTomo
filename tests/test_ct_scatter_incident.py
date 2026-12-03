import math

import numpy as np
import pytest
import torch

from tactomo.ct.scatter import GaussianScatter, _ScatterBlur
from tactomo.ct.scatter_footprint import ScatterFootprint
from tactomo.ct.scatter_redistribution import AdaptiveScatter, RedistributionScatter, ScatterTransition, _RedistributionBlur


def _matrix(panel, kernel):
    grid = np.array(list(np.ndindex(panel)))
    indices = grid[:, None] - grid[None, :] + np.array(kernel.shape) // 2
    inside = ((indices >= 0) & (indices < kernel.shape)).all(-1)
    result = np.zeros(inside.shape)
    result[inside] = kernel[tuple(indices[inside].T)]
    return result


def _gaussian_matrix(panel, pitch, sigma):
    kernel = 1.0
    for size, spacing in zip(panel, pitch):
        radius = min(size - 1, math.ceil(4 * sigma / spacing))
        samples = np.exp(-0.5 * (np.arange(-radius, radius + 1) * spacing / sigma)**2)
        kernel = np.multiply.outer(kernel, samples / samples.sum())
    return _matrix(panel, kernel)


def _absolute_scatter(transmission, incident, transitions, panel):
    losses = (1 - transmission).clamp_min(0)
    scattered = [losses.new_zeros((*losses.shape[:-1], incident.shape[-2])) for _ in range(losses.shape[-1])]
    for source, destination, fraction, kernel, knot in transitions:
        loss = losses[..., source]
        if knot == 0:
            loss = loss * (1 - loss).clamp(0, 1)
        if knot == 1:
            loss = loss * loss.clamp(0, 1)
        photons = loss.unsqueeze(-1) * incident[..., source]
        moved = torch.einsum("pq,bvqs->bvps", kernel, photons.flatten(2, -2))
        scattered[destination] = scattered[destination] + fraction * moved.reshape(*loss.shape[:2], *panel, -1)
    return torch.stack(scattered, dim=-1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["gaussian", "redistribution", "adaptive"])
def test_spatial_scatter_weights_before_blur_and_preserves_autograd(device, kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    sigma = 0.74
    if kind == "gaussian":
        panel, pitch = (5,), (1.1,)
        blur = _gaussian_matrix(panel, pitch, sigma)
        model = _ScatterBlur(GaussianScatter(0.25, sigma), panel, pitch).to(device)
        transitions = [(0, 0, 0.25, blur, None), (1, 1, 0.25, blur, None)]
    elif kind == "redistribution":
        panel, pitch = (4, 3), (0.7, 1.1)
        blur = _gaussian_matrix(panel, pitch, sigma)
        spec = RedistributionScatter((ScatterTransition(1, 0, 0.25), ScatterTransition(1, 1, 0.5)), sigma)
        model = _RedistributionBlur(spec, panel, pitch, 2).to(device)
        transitions = [(1, 0, 0.25, blur, None), (1, 1, 0.5, blur, None)]
    else:
        panel, pitch = (4, 3), (0.7, 1.1)
        low = np.array([[0, 1, 2], [0, 3, 1], [0, 0, 0]], dtype=np.float64)
        high = np.array([[3, 0, 1], [0, 0, 1], [1, 4, 2]], dtype=np.float64)
        low_spec = ScatterTransition(1, 0, 0.25, footprint=ScatterFootprint(low, pitch))
        high_spec = ScatterTransition(1, 0, 0.5, footprint=ScatterFootprint(high, pitch))
        spec = AdaptiveScatter((0.0, 1.0), (
            RedistributionScatter((low_spec,), sigma), RedistributionScatter((high_spec,), sigma),
        ))
        model = _RedistributionBlur(spec, panel, pitch, 2).to(device)
        transitions = [(1, 0, 0.25, _matrix(panel, low / low.sum()), 0),
                       (1, 0, 0.5, _matrix(panel, high / high.sum()), 1)]

    transitions = [(src, dst, fraction, torch.as_tensor(kernel, device=device), knot)
                   for src, dst, fraction, kernel, knot in transitions]

    def reference(transmission, incident):
        return _absolute_scatter(transmission, incident, transitions, panel)

    generator = torch.Generator(device=device).manual_seed(31)
    samples = dict(device=device, dtype=torch.float64, generator=generator)
    transmission = (1.1 * torch.rand((2, 2, *panel, 2), **samples)).requires_grad_()
    field = (40 * torch.rand((*panel, 3, 2), **samples)).requires_grad_()
    observed = model(transmission, field)
    expected = reference(transmission, field)
    probe = torch.rand(expected.shape, **samples)
    directions = torch.randn(transmission.shape, **samples), torch.randn(field.shape, **samples)
    tolerance = dict(rtol=3e-7, atol=1e-6)
    torch.testing.assert_close(observed, expected, **tolerance)
    gradients = torch.autograd.grad(observed, (transmission, field), probe)
    expected_gradients = torch.autograd.grad(expected, (transmission, field), probe)
    for actual, target in zip(gradients, expected_gradients):
        torch.testing.assert_close(actual, target, **tolerance)

    _, tangent = torch.func.jvp(model, (transmission, field), directions)
    _, reference_tangent = torch.func.jvp(reference, (transmission, field), directions)
    torch.testing.assert_close(tangent, reference_tangent, **tolerance)
    torch.testing.assert_close((tangent * probe).sum(), sum((dx * g).sum() for dx, g in zip(directions, gradients)))

    scenes = torch.stack((transmission, transmission * 0.75))
    fields = torch.stack((field, field * 2.0))
    torch.testing.assert_close(torch.func.vmap(model)(scenes, fields), torch.stack((
        model(scenes[0], fields[0]), model(scenes[1], fields[1]),
    )))
    torch.testing.assert_close(torch.func.vmap(model, in_dims=(0, None))(scenes, field), torch.stack((
        model(scenes[0], field), model(scenes[1], field),
    )))


def test_spatial_redistribution_zero_batch_and_second_order_gradients():
    footprint = ScatterFootprint(torch.tensor([0.1, 0.3, 0.6], dtype=torch.float64), 1.0)
    transition = ScatterTransition(0, 0, 0.75, footprint=footprint)
    model = _RedistributionBlur(RedistributionScatter((transition,), 0), (3,), (1.0,), 1)
    transmission = torch.tensor([0.3, 0.4, 0.7], dtype=torch.float64).view(1, 1, 3, 1).requires_grad_()
    field = torch.arange(1, 7, dtype=torch.float64).view(3, 2, 1).requires_grad_()
    assert torch.autograd.gradgradcheck(model, (transmission, field), fast_mode=True)
    result = model(transmission[:0], field)
    assert result.shape == (0, 1, 3, 2, 1)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), field)[0], torch.zeros_like(field))
