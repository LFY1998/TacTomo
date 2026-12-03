"""Covariance-weighted material fitting in raw CT detector units."""

import math

import torch
from torch.utils.checkpoint import checkpoint

from ._decomposition import _material_step


def _cholesky(covariance):
    # Normalize the symmetry check so its tolerance scales with raw units.
    peak = covariance.abs().amax(dim=(-2, -1), keepdim=True)
    tolerance = 8 * torch.finfo(covariance.dtype).eps
    if not ((covariance - covariance.mT).abs() <= tolerance * peak).all().item():
        raise ValueError("count_covariance must contain finite symmetric matrices.")
    lower, info = torch.linalg.cholesky_ex(0.5 * covariance + 0.5 * covariance.mT)
    if (info != 0).any().item():
        raise ValueError("count_covariance must be positive definite for every ray.")
    return lower


def _shared_across_rays(field):
    # A broadcast constant may be read without materializing all ray rows.
    return all(stride == 0 for stride in field.stride()[:-2])


def _predict(transmission, attenuation, weights, readout, incident, *, jacobian):
    if readout is not None:
        if jacobian:
            counts, derivative = readout.path_means_and_jacobian(transmission, attenuation, incident_spectrum=incident)
            return counts.flatten(-2), derivative.flatten(-3, -2)
        if incident is None:
            return readout.means(transmission).flatten(-2)
        return readout.photon_means(transmission.unsqueeze(-2) * incident).flatten(-2)

    counts = (weights @ transmission.unsqueeze(-1)).squeeze(-1)
    if not jacobian:
        return counts
    derivative = -((transmission.unsqueeze(-2) * weights) @ attenuation.mT)
    return counts, derivative


def _raw_fit(signal, scale, lower, attenuation, weights, readout, incident, identity, iterations):
    def whiten(values):
        return torch.linalg.solve_triangular(lower, values, upper=False)

    if readout is None:
        weights = whiten(scale.unsqueeze(-1) * weights)
        signal = whiten(signal.unsqueeze(-1)).squeeze(-1)
    path = signal.new_zeros((*signal.shape[:-1], attenuation.shape[0]))
    for _ in range(iterations):
        log_transmission = -(path @ attenuation)
        transmission = log_transmission.exp()
        mean, derivative = _predict(transmission, attenuation, weights, readout, incident, jacobian=True)
        if readout is None:
            difference, jacobian = signal - mean, derivative
        else:
            difference = whiten((signal - scale * mean).unsqueeze(-1)).squeeze(-1)
            jacobian = whiten(scale.unsqueeze(-1) * derivative)
        gradient = (jacobian.mT @ difference.unsqueeze(-1)).squeeze(-1)
        free = (path > 0) | (gradient > 0)
        free_jacobian = jacobian * free.unsqueeze(-2)
        update = _material_step(free_jacobian, difference, identity).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        # Project to nonnegative paths and use a step with actual descent.
        with torch.no_grad():
            best_gain = torch.zeros_like(path[..., 0])
            best_step = torch.zeros_like(best_gain)
            for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = (path + step * update).clamp_min(0)
                if readout is None:
                    # Evaluate the small count difference without subtracting
                    # nearly equal large means on either side of a step.
                    increase = -((candidate - path) @ attenuation)
                    peak = (log_transmission + increase.clamp_min(0)).clamp_max(0).exp()
                    delta = -peak * (-increase.abs()).expm1() * increase.sign()
                    change = (weights @ delta.unsqueeze(-1)).squeeze(-1)
                else:
                    changed = (-(candidate @ attenuation)).exp()
                    shift = _predict(changed, attenuation, weights, readout, incident, jacobian=False) - mean
                    change = whiten((scale * shift).unsqueeze(-1)).squeeze(-1)
                gain = (change * (2 * difference - change)).sum(-1)
                better = gain > best_gain
                best_step = torch.where(better, step, best_step)
                best_gain = torch.where(better, gain, best_gain)
        path = (path + best_step.unsqueeze(-1) * update).clamp_min(0)
    return path


def _check_response(attenuation, weights, readout, incident):
    air, derivative = _predict(
        torch.ones_like(attenuation[0]), attenuation, weights, readout, incident, jacobian=True,
    )
    channels, materials = derivative.shape[-2:]
    scale = torch.where(air > 0, air, 1.0)
    if channels < materials or (torch.linalg.matrix_rank(derivative / scale.unsqueeze(-1)) < materials).any().item():
        raise ValueError("The calibrated readouts must distinguish all materials near the open beam at every ray.")


def fit_count_covariance(
    signal, scale, covariance, attenuation, weights, readout, panel_incident, panel_response, chunk_size, iterations,
):
    """Minimize count-domain Mahalanobis residuals in bounded ray blocks."""
    n_batch, *projection, channels = signal.shape
    n_materials = attenuation.shape[0]
    n_rays = math.prod(projection)
    identity = torch.eye(n_materials, dtype=attenuation.dtype, device=signal.device)
    covariance = covariance.expand(n_batch, *projection, channels, channels)
    scale = scale.expand_as(signal)
    if panel_incident is None:
        _check_response(attenuation, weights, readout, None)
    if not n_batch:
        empty = signal.new_empty((0, n_materials, *projection))
        return empty + signal.sum()

    lower = _cholesky(covariance[(0,) * (len(projection) + 1)]) if _shared_across_rays(covariance) else None
    paths = []
    for start in range(0, n_rays, chunk_size):
        rays = torch.arange(start, min(start + chunk_size, n_rays), device=signal.device)
        coordinates = torch.unravel_index(rays, projection)
        index = (slice(None), *coordinates)
        incident = None if panel_incident is None else panel_incident[coordinates[1:]]
        response = weights
        if incident is not None:
            if readout is None:
                response = (incident.unsqueeze(-2) * panel_response).flatten(1, 2)
                incident = None
            _check_response(attenuation, response, readout, incident)
        factor = _cholesky(covariance[index]) if lower is None else lower
        arguments = (signal[index], scale[index], factor, attenuation, response, readout, incident, identity, iterations)
        if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in arguments[:2]):
            path = checkpoint(_raw_fit, *arguments, use_reentrant=False, preserve_rng_state=False)
        else:
            path = _raw_fit(*arguments)
        paths.append(path.movedim(-1, 1))
    return torch.cat(paths, dim=-1).reshape(n_batch, n_materials, *projection)
