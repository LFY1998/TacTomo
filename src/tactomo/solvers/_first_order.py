"""Matrix-free PDHG and FISTA iterations for weighted measurements."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import torch

from ._poisson import PoissonDual
from ._regularization import FISTA, L1, TV, gradient, gradient_adjoint, prox_image


def expand(value, target):
    return value.reshape(value.shape + (1,) * (target.ndim - value.ndim))


def sample_norm(data, rank, extended=False):
    dtype = torch.complex128 if data.is_complex() else torch.float64
    return torch.linalg.vector_norm(data, dim=tuple(range(rank, data.ndim)), dtype=dtype if extended else None)


def _unit(data, rank):
    # Normalize before squaring so e.g. 1e-23 and 1e23 transform gains
    # produce similar conditioning during power iteration.
    axes = tuple(range(rank, data.ndim))
    size = data.abs().amax(dim=axes)
    scaled = data / expand(torch.where(size > 0, size, 1), data)
    length = sample_norm(scaled, rank)
    return scaled / expand(torch.where(length > 0, length, 1), scaled), length * size


@dataclass(frozen=True)
class WeightedSystem:
    forward: Callable
    adjoint: Callable
    root: torch.Tensor | None
    rank: int
    background: torch.Tensor | None = None
    projected: bool = False

    def multiply(self, x):
        return x if self.root is None else self.root * x

    @torch.no_grad()
    def estimate(self, start, steps):
        # A local generator and one probe shared across independent samples
        # make this independent of global RNG state and batch order.
        generator = torch.Generator(device=start.device).manual_seed(193)
        probe = torch.randn(start.shape[self.rank:], device=start.device, dtype=start.dtype, generator=generator)
        direction, _ = _unit(probe.expand_as(start), self.rank)
        for i in range(steps):
            data = self.multiply(self.forward(direction))
            if self.projected:
                # Rayleigh quotient of A* W A gives the squared gain of sqrt(W) A.
                axes = tuple(range(self.rank, direction.ndim))
                gain = (direction.conj() * data).real.sum(axes).clamp_min(0).sqrt()
                if i + 1 < steps:
                    direction, _ = _unit(data, self.rank)
            else:
                data, gain = _unit(data, self.rank)
                if i + 1 < steps:
                    direction, _ = _unit(self.adjoint(self.multiply(data)), self.rank)
        return torch.where(gain > 0, gain * 1.05, 1)


def _momenta(iterations):
    previous = 1.0
    for _ in range(iterations):
        current = 0.5 * (1 + math.sqrt(1 + 4 * previous**2))
        yield (previous - 1) / current
        previous = current


def _iterate(system, y, start, norm, algorithm, penalty, spacing, interval, cold):
    """Solve the objective divided by norm² with unit primal step."""
    image_scale = expand(norm, start)
    data_scale = expand(norm, y)
    accelerated = isinstance(algorithm, FISTA)
    momentum = tuple(_momenta(algorithm.iterations)) if accelerated else None
    tv = isinstance(penalty, TV) and penalty.weight > 0
    lam = None
    valid = torch.isfinite(norm) & (norm > 0)
    if penalty is not None and penalty.weight > 0:
        # A regularizer may have a very different natural scale from the
        # weighted data. Avoid intermediate overflow and reject a lost term.
        coefficient = (float(penalty.weight) / norm.double()) / norm.double()
        coefficient = coefficient.to(norm.dtype)
        valid = valid & torch.isfinite(coefficient) & (coefficient > 0)
        lam = expand(coefficient, start)
    usable, extend = torch.stack((valid.all(), ((norm < 1e-8) | (norm > 1e8)).any())).tolist()
    if not usable:
        raise ValueError("Invalid operator_norm or scaled penalty at the selected precision. Check units.")
    threshold = lam if isinstance(penalty, L1) else None

    # PDHG requires tau * (sigma_A ||sqrt(W) A / norm||² + sigma_D ||D||²) < 1.
    # ||D||² <= 4 sum_i h_i^-2. Reserve 0.2 for the gradient and 0.75
    # for the data block, with modest extra headroom for rounding.
    sigma_data = 0.75
    sigma_grad = 0.05 / sum((1 / h) ** 2 for h in spacing) if tv else None
    radius = lam.unsqueeze(-1) if tv else None
    eps = 64 * torch.finfo(y.real.dtype).eps

    poisson = None
    if system.background is not None:
        poisson = PoissonDual(y, system.root, data_scale, sigma_data)

    def residual(x):
        prediction = system.forward(x)
        value = prediction - y if poisson is None else prediction + system.background
        return system.multiply(value) / data_scale

    def step(x, r, search, extrapolated, p, q, largest, index):
        if accelerated:
            direction = extrapolated
        elif poisson is not None:
            p, direction = poisson(p, extrapolated)
        else:
            p = (p + sigma_data * extrapolated) / (1 + sigma_data)
            direction = p
        update = system.adjoint(system.multiply(direction)) / image_scale
        if tv:
            q = q + sigma_grad * gradient(search, spacing)
            if q.requires_grad:
                # Projection is locally the identity at zero. Avoid the
                # undefined second derivative of the Euclidean norm there,
                # including the padded edge shared by all difference axes.
                zero = (q == 0).all(dim=-1, keepdim=True)
                length = torch.linalg.vector_norm(torch.where(zero, 1, q), dim=-1, keepdim=True)
                length = torch.where(zero, 0, length)
            else:
                length = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
            # Project jointly over all spatial axes, including complex phase.
            denom = torch.maximum(length, radius)
            q = q * (radius / torch.where(denom > 0, denom, 1))
            update = update + gradient_adjoint(q, spacing)
        candidate = (search if accelerated else x) - update
        new = prox_image(candidate, threshold, algorithm.nonnegative)
        new_r = residual(new)
        delta, dr = new - x, new_r - r
        with torch.no_grad():
            # Test actual directions without another forward or a host sync.
            # The floor avoids treating roundoff in nearly equal projections
            # as a violation. Decide whether to retry after the complete solve.
            dx = sample_norm(delta, system.rank, extend)
            dy = sample_norm(dr, system.rank, extend)
            previous = sample_norm(r, system.rank, extend)
            if system.projected:
                # Here dr = A* W A dx / norm. Bound its gain by norm,
                # and convert the squared-norm violation for the retry.
                dy, previous = dy / norm, previous / norm
            margin = dx + eps * (previous + sample_norm(x, system.rank, extend))
            ratio = dy / torch.where(margin > 0, margin, 1)
            if system.projected:
                ratio = ratio.sqrt()
            largest = torch.maximum(largest, ratio.to(largest.dtype))
        beta = momentum[index] if accelerated else 1
        search = new + beta * delta if accelerated or tv else None
        return new, new_r, search, new_r + beta * dr, p, q, largest

    r = system.multiply(-y if poisson is None else system.background) / data_scale if cold else residual(start)
    p = None if accelerated else torch.zeros_like(r)
    q = start.new_zeros((*start.shape, len(spacing))) if tv else None
    state = (start, r, start, r, p, q, torch.zeros_like(norm))
    iterations = algorithm.iterations

    if interval is not None and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint

        def segment(state, first, stop):
            for i in range(first, stop):
                state = step(*state, i)
            return state

        for first in range(0, iterations, interval):
            state = checkpoint(segment, state, first, min(iterations, first + interval),
                               use_reentrant=False, preserve_rng_state=False)
    else:
        for i in range(iterations):
            state = step(*state, i)
    image, residual_scaled, *_, ratio = state
    return image, residual_scaled, ratio


def optimize(system, y, start, algorithm, penalty, spacing, interval, cold):
    automatic = algorithm.operator_norm is None
    if automatic:
        norm = system.estimate(start, algorithm.power_iterations)
    else:
        if algorithm.operator_norm > torch.finfo(y.real.dtype).max:
            raise ValueError("operator_norm is out of range at the selected precision.")
        norm = y.real.new_full(y.shape[:system.rank], float(algorithm.operator_norm))
    for _ in range(4):
        image, r, ratio = _iterate(system, y, start, norm, algorithm, penalty, spacing, interval, cold)
        finite = torch.isfinite(image).all() & torch.isfinite(r).all() & torch.isfinite(ratio).all()
        exceeded = ratio > 1 + 16 * torch.finfo(norm.dtype).eps
        valid, retry = torch.stack((finite, exceeded.any())).tolist()
        if not retry and valid:
            return image, r, norm
        if not automatic:
            raise ValueError("operator_norm may be too small or the problem is nonfinite. Check the weighted norm.")
        if not valid:
            raise RuntimeError("Nonfinite solver iteration. Supply an operator_norm bound and check scaling.")
        norm = torch.where(exceeded, norm * ratio * 1.1, norm)
        del image, r
    raise RuntimeError("Power estimate was too small repeatedly. Supply an upper bound via operator_norm.")
