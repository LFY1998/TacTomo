"""Projection-domain nonnegative material fitting for calibrated spectra."""

import torch
from torch.utils.checkpoint import checkpoint


def _material_step(jacobian, residual, identity):
    normal = jacobian.mT @ jacobian
    diagonal = normal.diagonal(dim1=-2, dim2=-1).mean(-1)
    ridge = (diagonal * 1e-5).clamp_min(torch.finfo(normal.dtype).tiny)
    rhs = jacobian.mT @ residual.unsqueeze(-1)
    return torch.linalg.solve_ex(normal + ridge[..., None, None] * identity, rhs).result.squeeze(-1)


def _fit(log_signal, attenuation, log_weights, log_flat, identity, iterations, *, valid=None):
    path = log_signal.new_zeros((*log_signal.shape[:-1], attenuation.shape[0]))
    for _ in range(iterations):
        log_transmission = -(path @ attenuation)
        log_detected = log_transmission.unsqueeze(-2) + log_weights
        log_total = torch.logsumexp(log_detected, dim=-1)
        prediction = log_flat - log_total
        jacobian = (log_detected - log_total.unsqueeze(-1)).exp() @ attenuation.T
        residual = log_signal - prediction
        if valid is not None:
            jacobian = jacobian * valid.unsqueeze(-1)
            residual = residual * valid
        update = _material_step(jacobian, residual, identity)
        path = (path + update).clamp_min(0)
    return path


def fit_material_paths(signal, attenuation, weights, chunk_size, iterations):
    """Fit log-domain signal independently on every ray, in bounded-size batches."""
    flat = weights.sum(-1)
    valid = flat > 0
    weights, flat = weights[valid], flat[valid]
    at_air = (weights / flat[:, None]) @ attenuation.T
    if weights.shape[0] < attenuation.shape[0] or torch.linalg.matrix_rank(at_air) < attenuation.shape[0]:
        raise ValueError("The spectra and detector bins must distinguish all materials near the open beam.")

    log_weights = weights.log()
    log_flat = flat.log()
    identity = torch.eye(attenuation.shape[0], dtype=attenuation.dtype, device=attenuation.device)
    paths = []
    for block in signal.split(chunk_size, dim=-1):
        transmission = block[:, valid].mT / flat
        measured = -transmission.clamp_min(1e-6).log()
        paths.append(_fit(measured, attenuation, log_weights, log_flat, identity, iterations))
    return torch.cat(paths, dim=1).transpose(1, 2)


def fit_panel_material_paths(signal, attenuation, weights, views_per_chunk, iterations):
    """Fit a detector slab, reusing its weights in each view block."""
    flat = weights.sum(-1)
    valid = flat > 0
    safe_flat = torch.where(valid, flat, 1)
    at_air = (weights / safe_flat.unsqueeze(-1)) @ attenuation.T
    n_materials = attenuation.shape[0]
    if weights.shape[-2] < n_materials or (torch.linalg.matrix_rank(at_air) < n_materials).any():
        raise ValueError("The spectra and detector bins must distinguish all materials at every detector cell.")
    log_weights = torch.where(valid.unsqueeze(-1), weights, 1).log()
    identity = torch.eye(n_materials, dtype=attenuation.dtype, device=attenuation.device)
    args = (attenuation, log_weights, safe_flat.log(), identity, iterations)
    paths = []
    for block in signal.split(views_per_chunk, dim=-2):
        measured = -(block.movedim(1, -1) / safe_flat).clamp_min(1e-6).log()
        if torch.is_grad_enabled() and measured.requires_grad:
            path = checkpoint(_fit, measured, *args, use_reentrant=False, preserve_rng_state=False, valid=valid)
        else:
            path = _fit(measured, *args, valid=valid)
        paths.append(path.movedim(-1, 1))
    return torch.cat(paths, dim=-2)


def fit_nonlinear_material_paths(signal, attenuation, readout, chunk_size, iterations, *, incident_spectrum=None):
    """Fit a calibrated nonlinear counting response with projected damped steps."""
    air, air_jacobian = readout.path_means_and_jacobian(
        torch.ones_like(attenuation[0]), attenuation, incident_spectrum=incident_spectrum,
    )
    flat = air.flatten(-2)
    valid = flat > 0
    safe_flat = torch.where(valid, flat, 1)
    n_materials = attenuation.shape[0]
    at_air = air_jacobian.flatten(-3, -2) * (valid / safe_flat).unsqueeze(-1)
    if flat.shape[-1] < n_materials or (torch.linalg.matrix_rank(at_air) < n_materials).any():
        raise ValueError("The calibrated counting response must distinguish all materials near the open beam at each ray.")
    identity = torch.eye(n_materials, dtype=attenuation.dtype, device=attenuation.device)
    floor = (safe_flat * 1e-6).clamp_min(torch.finfo(flat.dtype).tiny)

    def means(transmission):
        if incident_spectrum is None:
            return readout.means(transmission)
        return readout.photon_means(transmission.unsqueeze(-2) * incident_spectrum)

    def observation(counts):
        return torch.where(valid, counts.clamp_min(floor).log(), 0)

    def choose_step(path, update, goal, residual):
        # Check the actual residual after the projected update and retain
        # the current path when none of the candidate steps improves it.
        with torch.no_grad():
            best = residual.square().sum(-1)
            step = torch.zeros_like(best)
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = (path + scale * update).clamp_min(0)
                predicted = observation(means((-(candidate @ attenuation)).exp()).flatten(-2))
                score = (predicted - goal).square().sum(-1)
                better = score < best
                best = torch.where(better, score, best)
                step = torch.where(better, scale, step)
        return step

    def fit_block(block):
        goal = observation(block.movedim(1, -1))
        path = block.new_zeros((*goal.shape[:-1], n_materials))
        for _ in range(iterations):
            count, native_jacobian = readout.path_means_and_jacobian(
                (-(path @ attenuation)).exp(), attenuation, incident_spectrum=incident_spectrum,
            )
            count = count.flatten(-2)
            safe = count.clamp_min(floor)
            residual = goal - observation(count)
            jacobian = native_jacobian.flatten(-3, -2) / safe.unsqueeze(-1)
            jacobian = jacobian * (valid & (count >= floor)).unsqueeze(-1)
            update = _material_step(jacobian, residual, identity).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            step = choose_step(path, update, goal, residual)
            path = (path + step.unsqueeze(-1) * update).clamp_min(0)
        return path.movedim(-1, 1)

    paths = []
    chunk_axis = -1 if incident_spectrum is None else -2
    for block in signal.split(chunk_size, dim=chunk_axis):
        if torch.is_grad_enabled() and block.requires_grad:
            paths.append(checkpoint(fit_block, block, use_reentrant=False, preserve_rng_state=False))
        else:
            paths.append(fit_block(block))
    return torch.cat(paths, dim=chunk_axis)
