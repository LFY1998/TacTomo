"""Photon counting with dead time and calibrated, summed pulse heights."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real

import torch
from torch import nn

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from ._paralyzable import sample_paralyzable


def _finite_real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


def _validate_dead_time_model(model):
    if not isinstance(model, str) or model not in ("nonparalyzable", "paralyzable"):
        raise ValueError("dead_time_model must be 'nonparalyzable' or 'paralyzable'.")


@dataclass(frozen=True)
class PulsePileup:
    """Nonextending or extending dead time and a shorter pulse-summing window.

    Exposure times in seconds are scalar or one per source exposure. Each
    pulse is assigned to a bin by its summed height. Thresholds are inclusive
    lower limits in keV, and the highest bin includes all higher energies.
    `pulse_height_response` can describe a conditional probability table
    `(E, H)` on the `pulse_height_kev` axis for each absorbed energy. With no
    table each absorbed photon deposits its source energy. `efficiency`
    specifies the separate absorption probability on the source energy axis.
    With `dead_time_model="paralyzable"`, each absorbed photon restarts dead
    time. The integration window always starts at a recorded trigger.
    """

    dead_time_s: float
    exposure_time_s: float | tuple[float, ...]
    energy_thresholds_kev: tuple[float, ...]
    integration_time_s: float | None = None
    energy_step_kev: float = 1.0
    efficiency: TensorType | None = None
    pulse_height_kev: TensorType | tuple[float, ...] | None = field(default=None, kw_only=True)
    pulse_height_response: TensorType | None = field(default=None, kw_only=True)
    dead_time_model: str = field(default="nonparalyzable", kw_only=True)

    def __post_init__(self):
        _validate_dead_time_model(self.dead_time_model)
        dead_time = _finite_real("dead_time_s", self.dead_time_s)
        integration_time = dead_time if self.integration_time_s is None else _finite_real(
            "integration_time_s", self.integration_time_s,
        )
        if not 0 <= integration_time <= dead_time:
            raise ValueError("Times must satisfy 0 <= integration_time_s <= dead_time_s.")
        try:
            exposures = self.exposure_time_s
            if isinstance(exposures, Real):
                exposures = _finite_real("exposure_time_s", exposures)
                all_exposures = (exposures,)
            else:
                exposures = tuple(_finite_real("exposure_time_s", value) for value in exposures)
                all_exposures = exposures
            edges = tuple(_finite_real("energy_thresholds_kev", edge) for edge in self.energy_thresholds_kev)
        except TypeError as error:
            raise ValueError("Use one or more exposure times and at least one energy threshold.") from error
        if not all_exposures or min(all_exposures) <= 0:
            raise ValueError("Exposure times must be positive.")
        if not edges or edges[0] < 0 or any(right <= left for left, right in zip(edges, edges[1:])):
            raise ValueError("Energy thresholds must be nonnegative and strictly increasing.")
        step = _finite_real("energy_step_kev", self.energy_step_kev)
        if step <= 0:
            raise ValueError("energy_step_kev must be positive.")
        if (self.pulse_height_kev is None) != (self.pulse_height_response is None):
            raise ValueError("Provide pulse_height_kev and pulse_height_response together.")
        object.__setattr__(self, "dead_time_s", dead_time)
        object.__setattr__(self, "integration_time_s", integration_time)
        object.__setattr__(self, "exposure_time_s", exposures)
        object.__setattr__(self, "energy_thresholds_kev", edges)
        object.__setattr__(self, "energy_step_kev", step)


def _energy_indices(energy, config):
    scaled_energy = energy.double() / config.energy_step_kev
    scaled_edges = [edge / config.energy_step_kev for edge in config.energy_thresholds_kev]
    if not all(math.isfinite(edge) and edge < 2**53 for edge in scaled_edges) or (
        scaled_energy >= 2**53
    ).any():
        raise ValueError("The energy grid exceeds its integer precision. Increase energy_step_kev.")
    indices = scaled_energy.round().to(torch.int64)
    if (indices < 1).any():
        raise ValueError("Every pulse height must round to a positive grid point. Reduce energy_step_kev.")
    thresholds = [math.ceil(math.nextafter(edge, -math.inf)) for edge in scaled_edges]
    return indices, torch.tensor(thresholds, dtype=torch.int64, device=energy.device)


def _efficiency(energy, config):
    if config.efficiency is None:
        return torch.ones_like(energy)
    efficiency = as_tensor(config.efficiency)
    if (
        efficiency.is_complex() or efficiency.layout != torch.strided or efficiency.shape != energy.shape
        or not bool((torch.isfinite(efficiency) & (efficiency >= 0) & (efficiency <= 1)).all())
    ):
        raise ValueError("Absorption efficiency must have one probability in [0,1] per energy bin.")
    return efficiency.detach().to(energy, copy=True)


def _pulse_heights(energy, config):
    if config.pulse_height_response is None:
        return energy, None
    heights = (
        as_tensor(config.pulse_height_kev) if isinstance(config.pulse_height_kev, TensorType)
        else torch.as_tensor(config.pulse_height_kev, dtype=torch.float64, device="cpu")
    )
    response = as_tensor(config.pulse_height_response)
    if (
        heights.layout != torch.strided or heights.is_nested or heights.is_quantized or heights.is_meta
        or heights.ndim != 1 or not heights.numel() or heights.is_complex() or heights.dtype == torch.bool
    ):
        raise ValueError("pulse_height_kev must be a nonempty real vector.")
    if (
        response.layout != torch.strided or response.is_nested or response.is_quantized or response.is_meta
        or response.shape != (energy.numel(), heights.numel()) or response.is_complex()
    ):
        raise ValueError("pulse_height_response must have shape (source energies, pulse heights).")
    heights = heights.detach().to(device=energy.device, dtype=torch.float64)
    if not torch.isfinite(heights).all() or heights[0] <= 0 or (heights.diff() <= 0).any():
        raise ValueError("pulse_height_kev must be finite, positive and strictly increasing.")
    response = response.detach().to(device=energy.device, dtype=torch.float64)
    if not (torch.isfinite(response) & (response >= 0)).all():
        raise ValueError("pulse_height_response must contain finite, nonnegative probabilities.")
    total = response.sum(-1, keepdim=True)
    if ((total - 1).abs() > 1e-6).any():
        raise ValueError("Each row of pulse_height_response must sum to one.")
    response = (response / total).to(energy.dtype)
    used = (response > 0).any(0)
    return heights[used], response[:, used]


def _poisson_tail_slope(mean, count):
    normalizer = math.lgamma(count)
    small = mean.clamp_max(1).pow(count - 1) * (-mean - normalizer).exp()
    large = ((count - 1) * mean.clamp_min(1).log() - mean - normalizer).exp()
    return torch.where(mean < 1, small, large)


class _PoissonTail(torch.autograd.Function):
    """Poisson survival with its analytic derivative at zero and a JVP."""

    generate_vmap_rule = True

    @staticmethod
    def forward(mean, count):
        return torch.special.gammainc(torch.full_like(mean, count), mean)

    @staticmethod
    def setup_context(ctx, inputs, output):
        mean, ctx.count = inputs
        ctx.save_for_backward(mean)
        ctx.save_for_forward(mean)

    @staticmethod
    def backward(ctx, gradient):
        mean, = ctx.saved_tensors
        return gradient * _poisson_tail_slope(mean, ctx.count), None

    @staticmethod
    def jvp(ctx, tangent, _):
        mean, = ctx.saved_tensors
        return tangent * _poisson_tail_slope(mean, ctx.count)


def _stationary_trigger_count(incident, dead_fraction, live, max_pulses, generator):
    """Invert gamma survival for the stationary fixed-dead-time renewal process."""
    dtype = torch.float64
    incident = incident.to(dtype)
    dead_fraction = dead_fraction.to(dtype)
    # Equilibrium at the exposure boundary: live with probability 1/(1+rho*tau).
    # If busy, the residual dead interval is uniform, followed by the next live wait.
    busy = torch.rand(incident.shape, device=incident.device, dtype=dtype, generator=generator) >= live
    phase = torch.rand(incident.shape, device=incident.device, dtype=dtype, generator=generator)
    remaining = 1 - (phase * busy) * dead_fraction
    uniform = torch.rand(incident.shape, device=incident.device, dtype=dtype, generator=generator)
    lower = torch.zeros_like(incident)
    upper = torch.full_like(incident, max_pulses + 1)
    for _ in range(max_pulses.bit_length()):
        count = lower + ((upper - lower) * 0.5).floor()
        live_time = (remaining - (count - 1) * dead_fraction).clamp_min(0)
        survival = torch.special.gammainc(count.clamp_min(1), incident * live_time)
        accepted = (count == 0) | (survival > uniform)
        lower = torch.where(accepted, count, lower)
        upper = torch.where(accepted, upper, count)
    return lower


def _allocate_trigger_marks(window_intensity, total_intensity, remaining, generator):
    # Successive conditional binomials preserve the unreported mark category.
    rate_left = total_intensity.double()
    channels = []
    for rate in window_intensity.double().unbind(-1):
        probability = (rate / torch.where(rate_left > 0, rate_left, 1)).clamp(0, 1)
        count = torch.binomial(remaining, probability, generator=generator)
        channels.append(count)
        remaining = remaining - count
        rate_left = (rate_left - rate).clamp_min(0)
    return torch.stack(channels, dim=-1).to(window_intensity.dtype)


def _sample_marked_triggers(mean, incident, live, dead_fraction, dead_fractions, generator):
    if not any(dead_fractions):
        return torch.poisson(mean, generator=generator)
    smallest_dead_fraction = min(dead_fractions)
    if smallest_dead_fraction == 0 or 1 / smallest_dead_fraction >= 2**53:
        raise ValueError("Exposure/dead-time ratio exceeds the exact renewal sampler's integer range.")
    max_pulses = math.ceil(1 / smallest_dead_fraction)
    remaining = _stationary_trigger_count(incident, dead_fraction, live, max_pulses, generator)
    # In nonparalyzable mode, marks inside a completed pulse are independent
    # of the following live interval and therefore of the trigger count.
    return _allocate_trigger_marks(mean, incident * live, remaining, generator)


class _PileupReadout(nn.Module):
    """Stationary count and pulse-height model for one detector pixel."""

    def __init__(self, energy, spectra, config):
        super().__init__()
        exposures = config.exposure_time_s
        if isinstance(exposures, float):
            exposures = (exposures,) * len(spectra)
        if len(exposures) != len(spectra):
            raise ValueError("Use one exposure time per source spectrum.")
        dead_fractions = tuple(config.dead_time_s / value for value in exposures)
        sum_fractions = tuple(config.integration_time_s / value for value in exposures)
        if not all(math.isfinite(fraction) and fraction <= torch.finfo(torch.float32).max for fraction in dead_fractions):
            raise ValueError("Dead time divided by exposure time must be representable in float32.")
        self._paralyzable = config.dead_time_model == "paralyzable"
        self._integration_relative_to_dead_time = config.integration_time_s / config.dead_time_s if config.dead_time_s else 0.0
        self._dead_fractions = dead_fractions
        self._has_integration = any(sum_fractions)
        efficiency = _efficiency(energy, config)
        heights, response = _pulse_heights(energy, config)
        indices, thresholds = _energy_indices(heights, config)
        cutoff = int(thresholds[-1])
        self._cutoff = cutoff
        self._energy_min = int(indices.min())
        self._energy_max = int(indices.max())
        self._orders_below_cutoff = (cutoff - 1) // self._energy_min
        self._fft_size = 1 << max(0, (2 * cutoff - 2).bit_length())
        self._thresholds = thresholds.tolist()
        absorbed = spectra * efficiency
        if not torch.isfinite(absorbed.sum(-1)).all():
            raise ValueError("The absorbed open-beam photon count exceeds the float32 range.")
        self.register_buffer("_spectra", absorbed)
        self.register_buffer("_absorption_efficiency", efficiency)
        self.register_buffer("_dead_fraction", energy.new_tensor(dead_fractions, dtype=torch.float64))
        self.register_buffer("_sum_fraction", energy.new_tensor(sum_fractions))
        bins = torch.bucketize(indices, thresholds, right=True) - 1
        windows = torch.arange(thresholds.numel(), device=energy.device)[:, None]
        selector = (bins == windows).to(energy.dtype)
        probabilities = selector if response is None else selector @ response.T
        self.register_buffer("_single_photon_response", probabilities * efficiency)
        self.register_buffer("_window_probabilities", probabilities.T.contiguous())

        indices = indices.clamp_max(cutoff)
        if response is not None:
            # Coalesce grid collisions and high pulses that are counted in
            # the same overflow bin before multiplying by the incident spectra.
            indices, destinations = indices.unique(sorted=True, return_inverse=True)
            combined = response.new_zeros((energy.numel(), indices.numel()))
            response = combined.scatter_add(-1, destinations.expand_as(response), response)
        self.register_buffer("_indices", indices)
        self.register_buffer("_pulse_response", response)
        self.register_buffer("_window_edges", thresholds, persistent=False)

    def _mark_intensity(self, photons):
        return photons if self._pulse_response is None else photons @ self._pulse_response

    def _mark_histogram(self, photons):
        marks = self._mark_intensity(photons)
        indices = self._indices.expand_as(marks)
        histogram = photons.new_zeros((*photons.shape[:-1], self._cutoff + 1))
        return histogram.scatter_add(-1, indices, marks)

    def _windows(self, distribution, highest):
        lower = [distribution[..., left:right].sum(-1) for left, right in zip(self._thresholds, self._thresholds[1:])]
        return torch.stack((*lower, highest), dim=-1)

    def _live_fraction(self, occupancy):
        return torch.exp(-occupancy) if self._paralyzable else 1 / (1 + occupancy)

    def _pulse_sums(self, histogram, incident, *, with_extra=False):
        """Return the intensity of completed pulses and, optionally, the extra-sum PMF."""
        first = histogram[..., :-1]
        overflow = histogram[..., -1]
        eta = (incident * self._sum_fraction).clamp_max(torch.finfo(incident.dtype).max)
        zero_extra = torch.exp(-eta)
        distribution = first * zero_extra[..., None]
        highest = overflow * zero_extra
        orders = self._orders_below_cutoff
        if orders == 1:
            # Every summed pair reaches the highest window.
            return distribution, highest - incident * torch.expm1(-eta), None

        # Count the tail directly to retain rare pileup events at low flux.
        highest = highest + incident * _PoissonTail.apply(eta, orders)
        normalization = torch.where(incident > 0, incident, 1)
        mark = torch.fft.rfft(first / normalization[..., None], n=self._fft_size)
        crosses_cutoff = histogram[..., 1:].flip(-1).cumsum(-1) / normalization[..., None]
        order = first
        log_eta = torch.where(eta > 0, eta, 1).log()
        if with_extra:
            extra_low = torch.nn.functional.pad(zero_extra[..., None], (0, self._cutoff - 1))
            extra_high = _PoissonTail.apply(eta, orders + 1)

        for extra in range(1, orders):
            probability = zero_extra * eta if extra == 1 else torch.where(
                eta > 0, (extra * log_eta - eta - math.lgamma(extra + 1)).exp(), 0,
            )
            if with_extra:
                extra_low = extra_low + (order / normalization[..., None]) * probability[..., None]
                extra_high = extra_high + (overflow / normalization) * probability
            if (extra + 1) * self._energy_max >= self._cutoff:
                overflow = overflow + (order * crosses_cutoff).sum(-1)
            # Positive heights keep sums that overflowed out of subsequent low bins.
            order = torch.fft.irfft(torch.fft.rfft(order, n=self._fft_size) * mark, n=self._fft_size)
            start = (extra + 1) * self._energy_min
            stop = min((extra + 1) * self._energy_max + 1, self._cutoff)
            order = torch.nn.functional.pad(order[..., start:stop].clamp_min(0), (start, self._cutoff - stop))
            distribution = distribution + order * probability[..., None]
            highest = highest + overflow * probability

        if with_extra:
            probability = torch.where(eta > 0, (orders * log_eta - eta - math.lgamma(orders + 1)).exp(), 0)
            extra_low = extra_low + (order / normalization[..., None]) * probability[..., None]
            extra_high = extra_high + (overflow / normalization) * probability
            return distribution, highest, (extra_low, extra_high)
        return distribution, highest, None

    def _counts(self, photons):
        incident = photons.sum(dim=-1)
        occupancy = incident * self._dead_fraction.to(incident.dtype)
        live = self._live_fraction(occupancy)
        if self._orders_below_cutoff < 1:
            counts = torch.nn.functional.pad(incident[..., None], (len(self._thresholds) - 1, 0))
        elif not self._has_integration:
            counts = photons @ self._window_probabilities
        else:
            distribution, highest, _ = self._pulse_sums(self._mark_histogram(photons), incident)
            counts = self._windows(distribution, highest)
        return counts * live[..., None], incident, live

    def means(self, fraction):
        return self._counts(fraction.unsqueeze(-2) * self._spectra)[0]

    def sample(self, fraction, generator=None):
        return self._sample_absorbed(fraction.unsqueeze(-2) * self._spectra, generator)

    def photon_means(self, photons):
        return self._counts(photons * self._absorption_efficiency)[0]

    def photon_sample(self, photons, generator=None):
        return self._sample_absorbed(photons * self._absorption_efficiency, generator)

    def validate_material_inverse(self, incident_spectrum):
        if not self._paralyzable:
            return
        spectrum = self._spectra if incident_spectrum is None else incident_spectrum * self._absorption_efficiency
        if (spectrum.sum(-1).double() * self._dead_fraction >= 1).any():
            raise ValueError(
                "The open-beam rate reaches the paralyzable detector's turnover. "
                "Lower the incident flux to use the material solver on the ascending count-rate branch."
            )

    def path_means_and_jacobian(self, transmission, attenuation, *, incident_spectrum=None):
        """Return counts and the analytic Jacobian with respect to material paths."""
        spectrum = self._spectra if incident_spectrum is None else incident_spectrum * self._absorption_efficiency
        photons = transmission.unsqueeze(-2) * spectrum
        photon_derivative = -photons.unsqueeze(-2) * attenuation
        incident = photons.sum(-1)
        incident_derivative = photon_derivative.sum(-1)
        dead_fraction = self._dead_fraction.to(incident.dtype)
        occupancy = incident * dead_fraction
        live = self._live_fraction(occupancy)
        if self._orders_below_cutoff < 1:
            padding = (len(self._thresholds) - 1, 0)
            counts = torch.nn.functional.pad((incident * live)[..., None], padding)
            slope = live * (1 - occupancy.clamp_max(torch.finfo(incident.dtype).max)) if self._paralyzable else live.square()
            jacobian = torch.nn.functional.pad((incident_derivative * slope[..., None])[..., None], padding)
            return counts, jacobian.transpose(-1, -2)
        if not self._has_integration:
            raw = photons @ self._window_probabilities
            raw_derivative = photon_derivative @ self._window_probabilities
        else:
            histogram = self._mark_histogram(photons)
            histogram_derivative = self._mark_histogram(photon_derivative)
            low, high, extra = self._pulse_sums(histogram, incident, with_extra=True)
            low_derivative, high_derivative = self._pulse_sum_derivative(
                histogram_derivative, incident, incident_derivative, low, extra,
            )
            raw = self._windows(low, high)
            raw_derivative = self._windows(low_derivative, high_derivative)
        counts = raw * live[..., None]
        jacobian = live[..., None, None] * raw_derivative.transpose(-1, -2)
        if self._paralyzable:
            jacobian = jacobian - (counts[..., :, None] * dead_fraction[..., None, None]) * incident_derivative[..., None, :]
        else:
            live_slope = dead_fraction * live
            jacobian = jacobian - counts[..., :, None] * (live_slope[..., None] * incident_derivative)[..., None, :]
        return counts, jacobian

    def _pulse_sum_derivative(self, histogram_derivative, incident, incident_derivative, low, extra):
        integration = self._sum_fraction
        eta_derivative = integration[..., None] * incident_derivative
        derivative_low = histogram_derivative[..., :-1]
        derivative_high = histogram_derivative[..., -1]
        if extra is None:
            eta = (incident * integration).clamp_max(torch.finfo(incident.dtype).max)
            zero_extra = torch.exp(-eta)[..., None]
            high = derivative_high * zero_extra - incident_derivative * torch.expm1(-eta)[..., None]
            high = high + eta_derivative * low.sum(-1)[..., None]
            return derivative_low * zero_extra[..., None] - eta_derivative[..., None] * low[..., None, :], high

        # Completed-pulse intensity F=M*C, where M is the single-photon
        # histogram and C is the compound Poisson PMF of the extra pulses.
        # dF = dM*(C + integration*F) - d(eta)*F (where * denotes convolution).
        extra_low, extra_high = extra
        kernel = extra_low + integration[..., None] * low
        kernel_fft = torch.fft.rfft(kernel, n=self._fft_size)
        derivative_fft = torch.fft.rfft(derivative_low, n=self._fft_size)
        convolved = torch.fft.irfft(derivative_fft * kernel_fft[..., None, :], n=self._fft_size)
        lower = convolved[..., self._energy_min:self._cutoff]
        lower = torch.nn.functional.pad(lower, (self._energy_min, 0))
        lower = lower - eta_derivative[..., None] * low[..., None, :]

        # Accumulate overflow from suffix sums to preserve tiny derivatives.
        extra_tail = torch.cat((extra_low[..., 1:], extra_high[..., None]), dim=-1).flip(-1).cumsum(-1)
        derivative_tail = histogram_derivative[..., 1:].flip(-1).cumsum(-1)
        upper = derivative_high + (derivative_low * extra_tail[..., None, :]).sum(-1)
        upper = upper + integration[..., None] * (derivative_tail * low[..., None, :]).sum(-1)
        return lower, upper

    def _sample_absorbed(self, photons, generator):
        if self._paralyzable and any(self._dead_fractions):
            incident = photons.sum(-1)
            if self._has_integration and self._orders_below_cutoff >= 1:
                return sample_paralyzable(
                    incident, self._dead_fraction, self._integration_relative_to_dead_time, generator,
                    mark_intensity=self._mark_intensity(photons), indices=self._indices, edges=self._window_edges,
                )
            totals = sample_paralyzable(incident, self._dead_fraction, 0.0, generator)
            if self._orders_below_cutoff < 1:
                return torch.nn.functional.pad(totals.to(photons.dtype)[..., None], (len(self._thresholds) - 1, 0))
            return _allocate_trigger_marks(photons @ self._window_probabilities, incident, totals, generator)
        mean, incident, live = self._counts(photons)
        return _sample_marked_triggers(mean, incident, live, self._dead_fraction, self._dead_fractions, generator)
