"""Rate-conditioned energy-window response for photon counting CT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import torch
from torch import nn
from torch.nn.functional import linear

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from .pileup import _efficiency, _finite_real, _sample_marked_triggers


@dataclass(frozen=True)
class RateDependentResponse:
    """Detector response measured at effective absorbed trigger rates.

    `response` has shape `(R, K, E)` for R rate knots, K output windows,
    and E incident energy bins. A column gives the exclusive probabilities
    conditional on an accepted trigger. Missing probability describes a
    trigger that yields no recorded window. The table interpolates linearly
    in absorbed photons/s, clamping at either endpoint. Exposure times are
    seconds and may be shared or given separately for each source exposure.
    `efficiency` is the absorption probability for each incident energy.

    Set `dead_time_s` to the fixed nonparalyzable dead time when the table
    was calibrated conditional on survival through that stage. A table
    calibrated relative to all incident photons may include losses directly,
    in which case set `dead_time_s=0` to avoid accounting for losses twice.
    """

    rate_knots_hz: TensorType | tuple[float, ...]
    response: TensorType
    exposure_time_s: float | tuple[float, ...]
    dead_time_s: float = 0.0
    efficiency: TensorType | None = None

    def __post_init__(self):
        try:
            knots = self.rate_knots_hz
            if isinstance(knots, torch.Tensor):
                if knots.layout != torch.strided or knots.is_nested or knots.is_quantized:
                    raise ValueError("rate_knots_hz must be a dense one-dimensional array.")
                knots = knots.tolist()
            rates = tuple(_finite_real("rate_knots_hz", rate) for rate in knots)
            exposure = self.exposure_time_s
            if isinstance(exposure, Real):
                exposure = _finite_real("exposure_time_s", exposure)
                exposure_values = (exposure,)
            else:
                exposure = tuple(_finite_real("exposure_time_s", time) for time in exposure)
                exposure_values = exposure
        except (TypeError, ValueError) as error:
            raise ValueError("Use finite real rate knots and exposure times.") from error
        if len(rates) < 2 or rates[0] < 0 or any(right <= left for left, right in zip(rates, rates[1:])):
            raise ValueError("Use at least two nonnegative, strictly increasing rate_knots_hz.")
        if not exposure_values or min(exposure_values) <= 0:
            raise ValueError("Exposure times must be positive.")
        dead_time = _finite_real("dead_time_s", self.dead_time_s)
        if dead_time < 0:
            raise ValueError("dead_time_s must be nonnegative.")

        response = as_tensor(self.response)
        if (
            response.is_complex() or response.layout != torch.strided or response.ndim != 3
            or response.is_nested or response.is_quantized
            or response.shape[0] != len(rates) or not response.numel()
        ):
            raise ValueError("response must have shape (rate knots, output windows, incident energies).")
        _check_probabilities(response)
        object.__setattr__(self, "rate_knots_hz", rates)
        object.__setattr__(self, "exposure_time_s", exposure)
        object.__setattr__(self, "dead_time_s", dead_time)


def _check_probabilities(response):
    if not (torch.isfinite(response) & (response >= 0)).all() or (response.sum(dim=-2) > 1 + 1e-6).any():
        raise ValueError("response must contain nonnegative probabilities, with each energy column summing to at most one.")


def _window_coefficients(window, left, blend):
    indices = left.flatten()
    lower = window.index_select(0, indices).unflatten(0, left.shape)
    upper = window.index_select(0, indices + 1).unflatten(0, left.shape)
    difference = upper - lower
    return lower + blend.unsqueeze(-1) * difference, difference


def _blend_windows(photons, blend, left, response):
    channels = []
    for window in response.unbind(dim=1):
        coefficients, _ = _window_coefficients(window, left, blend)
        channels.append((photons * coefficients).sum(dim=-1))
    return torch.stack(channels, dim=-1)


def _project_knots(photons, blend, left, response):
    knots, windows = response.shape[:2]
    projected = linear(photons, response.flatten(0, 1)).unflatten(-1, (knots, windows))
    indices = torch.stack((left, left + 1), dim=-1)[..., None].expand(*left.shape, 2, windows)
    lower, upper = projected.gather(-2, indices).unbind(-2)
    return lower + blend.unsqueeze(-1) * (upper - lower)


class _ReplayRateResponse(torch.autograd.Function):
    """Recreate one window at a time for a detector-sized backward workspace."""

    generate_vmap_rule = True

    @staticmethod
    def forward(photons, blend, left, response):
        return _blend_windows(photons, blend, left, response)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, gradient):
        photons, blend, left, response = ctx.saved_tensors
        grad_photons = torch.zeros_like(photons) if ctx.needs_input_grad[0] else None
        grad_blend = torch.zeros_like(blend) if ctx.needs_input_grad[1] else None
        for window, cotangent in zip(response.unbind(dim=1), gradient.unbind(dim=-1)):
            coefficients, difference = _window_coefficients(window, left, blend)
            if grad_photons is not None:
                grad_photons = grad_photons + cotangent.unsqueeze(-1) * coefficients
            if grad_blend is not None:
                grad_blend = grad_blend + cotangent * (photons * difference).sum(dim=-1)
        return grad_photons, grad_blend, None, None

    @staticmethod
    def jvp(ctx, tangent_photons, tangent_blend, _left, _response):
        photons, blend, left, response = ctx.saved_tensors
        channels = []
        for window in response.unbind(dim=1):
            coefficients, difference = _window_coefficients(window, left, blend)
            tangent = 0 if tangent_photons is None else (tangent_photons * coefficients).sum(dim=-1)
            if tangent_blend is not None:
                tangent = tangent + tangent_blend * (photons * difference).sum(dim=-1)
            channels.append(tangent)
        return torch.stack(channels, dim=-1)


class _RateDependentReadout(nn.Module):
    """Evaluate a calibrated mark distribution and sample its count process."""

    def __init__(self, energy, spectra, config):
        super().__init__()
        exposures = config.exposure_time_s
        if isinstance(exposures, float):
            exposures = (exposures,) * len(spectra)
        if len(exposures) != len(spectra):
            raise ValueError("Use one exposure time per source spectrum.")
        response = as_tensor(config.response).detach().to(device=energy.device, dtype=torch.float64, copy=True)
        if response.ndim != 3 or response.shape[0] != len(config.rate_knots_hz) or not response.numel():
            raise ValueError("response must have shape (rate knots, output windows, incident energies).")
        if response.shape[-1] != energy.numel():
            raise ValueError("response must have one column per incident energy.")
        _check_probabilities(response)
        response = response / response.sum(dim=-2, keepdim=True).clamp_min(1)
        efficiency = _efficiency(energy, config)
        absorbed = spectra * efficiency
        if not torch.isfinite(absorbed.sum(dim=-1)).all():
            raise ValueError("The absorbed open-beam photon count exceeds the working precision range.")
        self._dead_fractions = tuple(config.dead_time_s / time for time in exposures)
        if not all(math.isfinite(fraction) for fraction in self._dead_fractions):
            raise ValueError("Dead time divided by exposure time must be finite.")
        self.register_buffer("_spectra", absorbed)
        self.register_buffer("_absorption_efficiency", efficiency)
        self.register_buffer("_response", response.to(energy.dtype).contiguous())
        self.register_buffer("_knots", energy.new_tensor(config.rate_knots_hz, dtype=torch.float64))
        self.register_buffer("_exposures", energy.new_tensor(exposures, dtype=torch.float64))
        self.register_buffer("_dead_fraction", energy.new_tensor(self._dead_fractions, dtype=torch.float64))

    @property
    def _single_photon_response(self):
        return self._response[0] * self._absorption_efficiency

    def _interval(self, photons):
        incident = photons.sum(dim=-1)
        rate = incident.to(torch.float64) / self._exposures
        limited = rate.clamp(self._knots[0], self._knots[-1])
        left = torch.searchsorted(self._knots, limited.contiguous(), right=True).clamp(1, len(self._knots) - 1) - 1
        lower = self._knots[left]
        span = self._knots[left + 1] - lower
        blend = ((limited - lower) / span).to(photons.dtype)
        return incident, rate, left, blend, span

    def _counts(self, photons):
        incident, _, left, blend, _ = self._interval(photons)
        response = self._response.to(photons.dtype)
        # Project all rate knots with one matrix multiplication when the
        # result needs no more storage than the incident spectra.
        if response.shape[0] * response.shape[1] <= photons.shape[-1]:
            with torch.autocast(device_type=photons.device.type, enabled=False):
                channels = _project_knots(photons, blend, left, response)
        elif torch.is_grad_enabled() and not torch.compiler.is_compiling():
            channels = _ReplayRateResponse.apply(photons, blend, left, response)
        else:
            channels = _blend_windows(photons, blend, left, response)
        live = 1 / (1 + incident.to(torch.float64) * self._dead_fraction)
        return channels * live.to(channels.dtype).unsqueeze(-1), incident, live

    def means(self, fraction):
        return self._counts(fraction.unsqueeze(-2) * self._spectra)[0]

    def sample(self, fraction, generator=None):
        return self._sample_absorbed(fraction.unsqueeze(-2) * self._spectra, generator)

    def photon_means(self, photons):
        return self._counts(photons * self._absorption_efficiency)[0]

    def photon_sample(self, photons, generator=None):
        return self._sample_absorbed(photons * self._absorption_efficiency, generator)

    def _sample_absorbed(self, photons, generator):
        mean, incident, live = self._counts(photons)
        return _sample_marked_triggers(mean, incident, live, self._dead_fraction, self._dead_fractions, generator)

    def path_means_and_jacobian(self, transmission, attenuation, *, incident_spectrum=None):
        """Evaluate the mean and its Jacobian with respect to material path lengths."""
        spectrum = self._spectra if incident_spectrum is None else incident_spectrum * self._absorption_efficiency
        photons = transmission.unsqueeze(-2) * spectrum
        incident, rate, left, blend, span = self._interval(photons)
        in_range = (rate >= self._knots[0]) & (rate <= self._knots[-1])
        with torch.autocast(device_type=photons.device.type, enabled=False):
            attenuation = attenuation.to(photons.dtype)
            incident_jac = -(photons @ attenuation.T)
            slope = torch.where(in_range, 1 / (span * self._exposures), 0).to(photons.dtype)
            blend_jac = slope.unsqueeze(-1) * incident_jac
            mean, jacobian = [], []
            for window in self._response.to(photons.dtype).unbind(dim=1):
                coefficients, difference = _window_coefficients(window, left, blend)
                assigned = photons * coefficients
                mean.append(assigned.sum(dim=-1))
                jacobian.append(-(assigned @ attenuation.T) + (photons * difference).sum(-1, keepdim=True) * blend_jac)
        mean = torch.stack(mean, dim=-1)
        jacobian = torch.stack(jacobian, dim=-2)
        live = 1 / (1 + incident.to(torch.float64) * self._dead_fraction)
        derivative = -(self._dead_fraction * live.square()).to(photons.dtype).unsqueeze(-1) * incident_jac
        return (
            mean * live.to(mean.dtype).unsqueeze(-1),
            jacobian * live.to(mean.dtype)[..., None, None] + mean.unsqueeze(-1) * derivative.unsqueeze(-2),
        )
