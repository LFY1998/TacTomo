"""Calibrate a photon-counting detector from controlled exposures."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from .calibration import _project_simplex
from .pileup import _validate_dead_time_model
from .rate_response import RateDependentResponse


def _array(data, name, *, device=None, ndim=None):
    array = as_tensor(data)
    if array.is_complex() or array.layout != torch.strided or array.is_nested or array.is_quantized:
        raise TypeError(f"{name} must be a dense, real array.")
    if array.numel() == 0 or (ndim is not None and array.ndim != ndim):
        raise ValueError(f"{name} must be nonempty and match its documented shape.")
    array = array.to(device=device, dtype=torch.float64)
    if not torch.isfinite(array).all():
        raise ValueError(f"{name} must be finite.")
    return array


def _scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


def _exposures(value, rates):
    if isinstance(value, Real):
        time = rates.new_tensor(_scalar(value, "exposure_time_s"))
    else:
        time = _array(value, "exposure_time_s", device=rates.device)
    if time.ndim != 0 and time.shape != rates.shape:
        raise ValueError("exposure_time_s must be scalar or match absorbed_rate_hz.")
    if not (time > 0).all():
        raise ValueError("exposure_time_s must be positive.")
    return time.expand_as(rates)


def _weights(value, points):
    if value is None:
        return torch.full_like(points, 1 / points.numel())
    weights = _array(value, "sample_weights", device=points.device, ndim=1)
    if weights.shape != points.shape or (weights < 0).any() or not (weights > 0).any():
        raise ValueError("Use one nonnegative weight per point, with at least one positive weight.")
    weights = weights / weights.max()
    return weights / weights.sum()


def _dark_statistics(frames, device):
    frames = _array(frames, "dark_frames", device=device, ndim=1)
    if frames.numel() < 2:
        raise ValueError("Use at least two repeated dark frames.")
    mean = frames.mean()
    variance = frames.var(correction=1)
    if not torch.isfinite(mean) or not torch.isfinite(variance):
        raise ValueError("Dark calibration moments must be finite.")
    return float(mean), float(variance)


@dataclass(frozen=True)
class PhotonCountingRateCalibration:
    """Fixed-dead-time mean response and scalar detector settings."""

    dead_time_s: float
    gain: float
    dark_offset: float
    read_noise_std: float | None
    weighted_rmse: float
    jacobian_condition: float
    dead_time_model: str = field(default="nonparalyzable", kw_only=True)

    def __post_init__(self):
        _validate_dead_time_model(self.dead_time_model)

    def predict_mean(
        self,
        absorbed_rate_hz: TensorType,
        exposure_time_s: TensorType | float,
    ) -> torch.Tensor:
        """Predict the mean total-trigger readout as float64 on the rate device."""
        rates = _array(absorbed_rate_hz, "absorbed_rate_hz")
        times = _exposures(exposure_time_s, rates)
        if (rates < 0).any():
            raise ValueError("absorbed_rate_hz must be nonnegative.")
        if self.dead_time_model == "paralyzable":
            throughput = rates * torch.exp(-self.dead_time_s * rates)
            return self.dark_offset + self.gain * (times * throughput)
        return self.dark_offset + self.gain * (times * (rates / (1 + self.dead_time_s * rates)))


@dataclass(frozen=True)
class PhotonCountingGainCalibration:
    """Readout settings inferred from temporal dark and shot-noise moments."""

    gain: float
    dark_offset: float
    read_noise_std: float
    weighted_variance_rmse: float


@dataclass(frozen=True)
class PhotonCountingResponseCalibration:
    """Calibrated conditional window response and diagnostics for the fit."""

    configuration: RateDependentResponse
    weighted_rmse_hz: float
    design_condition: float


def _minimize_profile(evaluate, grid):
    index = int(evaluate(grid)[0].argmin())
    low = grid[max(index - 1, 0)]
    high = grid[min(index + 1, grid.numel() - 1)]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(64):
        width = high - low
        left = high - ratio * width
        right = low + ratio * width
        scores, _ = evaluate(torch.stack((left, right)))
        keep_left = scores[0] <= scores[1]
        low = torch.where(keep_left, low, left)
        high = torch.where(keep_left, right, high)
    candidates = torch.stack((grid[0], grid[index], (low + high) / 2, grid[-1]))
    scores, gains = evaluate(candidates)
    choice = int(scores.argmin())
    return candidates[choice], scores[choice], gains[choice]


def _minimize_dead_fraction(evaluate, like):
    # Search in loss fraction at the maximum rate. The finite upper endpoint
    # gives a near-saturation limit without an unbounded trial dead time.
    upper = 1 - math.sqrt(torch.finfo(like.dtype).eps)
    fractions = torch.linspace(0, upper, 65, dtype=like.dtype, device=like.device)
    fraction, error, amplitude = _minimize_profile(evaluate, fractions)
    if fraction == fractions[-1]:
        raise ValueError("The flux sweep fit is saturated and has no identifiable finite dead time.")
    return fraction, error, amplitude


def _condition(gain_derivative, dead_time_derivative):
    jacobian = torch.stack((gain_derivative, dead_time_derivative), dim=-1)
    columns = torch.linalg.vector_norm(jacobian, dim=0)
    if (columns <= 0).any():
        raise ValueError("The flux sweep cannot identify gain and dead time separately.")
    singular_values = torch.linalg.svdvals(jacobian / columns)
    condition = float(singular_values[0] / singular_values[-1])
    if not math.isfinite(condition) or condition > 1 / math.sqrt(torch.finfo(jacobian.dtype).eps):
        raise ValueError("The flux sweep cannot identify gain and dead time separately.")
    return condition


def _row_norm(values):
    scale = values.abs().amax(dim=-1, keepdim=True)
    safe_scale = torch.where(scale > 0, scale, 1)
    return scale.squeeze(-1) * torch.linalg.vector_norm(values / safe_scale, dim=-1)


def _fit_paralyzable(rates, basis, target, fixed_gain, response_scale, count_scale):
    precision = torch.finfo(rates.dtype)
    suppression_limit = -math.log(math.sqrt(precision.eps))
    informative = basis > 0
    minimum = rates[informative].min()
    maximum = float(rates.max())
    crossings = rates.new_empty(0)
    if fixed_gain is None:
        # Profile out the gain with a rescaled exponential design. The shift
        # leaves all relative signals unchanged for this trial dead time.
        offsets = torch.where(informative, rates - minimum, 0)
        higher = offsets > 0
        if not higher.any():
            raise ValueError("The flux sweep cannot identify gain and dead time separately.")
        log_basis = basis.log()
        anchor = log_basis[rates == minimum].max()
        upper = float(((2 * suppression_limit + log_basis[higher] - anchor) / offsets[higher]).max())
    else:
        positive_targets = informative & (target > 0)
        if not positive_targets.any() or fixed_gain <= 0:
            raise ValueError("The flux sweep does not identify dead time with the known gain.")
        positive_target = target[positive_targets]
        log_ratio = fixed_gain.log() + basis[positive_targets].log() - positive_target.log()
        all_crossings = (log_ratio / rates[positive_targets]).clamp_min(0)
        # After the largest crossing, every positive observation is above
        # its prediction. Nonpositive observations add a monotone tail to
        # the objective, so include a range for that tail to approach zero.
        margin = 1 / maximum
        if (informative & (target <= 0)).any():
            margin = 2 * suppression_limit / float(minimum)
        upper = float(all_crossings.max()) + margin
        # Keep the profile search linear in the number of observations.
        # Seed it near the crossing of the largest weighted signal as well.
        crossings = torch.stack((all_crossings.min(), all_crossings[positive_target.argmax()], all_crossings.max()))

    def profiled_design(trials):
        design = log_basis - trials[:, None] * offsets
        shift = design.amax(dim=-1, keepdim=True)
        return (design - shift).exp(), shift.squeeze(-1)

    def evaluate(trials):
        if fixed_gain is None:
            design, _ = profiled_design(trials)
            amplitude = ((design * target).sum(-1) / design.square().sum(-1)).clamp_min(0)
        else:
            design = basis * torch.exp(-trials[:, None] * rates)
            amplitude = fixed_gain.expand_as(trials)
        return _row_norm(amplitude[:, None] * design - target), amplitude

    # Cover rate scales from near-linear response to strong suppression.
    lower = max(math.ulp(0.0), math.sqrt(precision.eps) / maximum)
    upper = min(max(upper, suppression_limit / maximum), precision.max / 2)
    grid = torch.linspace(math.log(lower), math.log(upper), 257, device=rates.device, dtype=rates.dtype).exp()
    grid = torch.cat((rates.new_zeros(1), grid[:-1], crossings.clamp_max(upper), rates.new_tensor((upper,))))
    grid = grid.sort().values.unique_consecutive()
    tau, error, amplitude = _minimize_profile(evaluate, grid)
    if tau == grid[-1] or (fixed_gain is not None and error >= _row_norm(target)):
        raise ValueError("The flux sweep fit is saturated and has no identifiable finite dead time.")
    if fixed_gain is not None:
        return float(tau), error, None, 1.0
    level, shift = profiled_design(tau[None])
    condition = _condition(level[0], level[0] * (rates / maximum))
    log_gain = amplitude.log() + response_scale.log() - count_scale.log() - shift[0] + tau * minimum
    return float(tau), error, float(log_gain.exp()), condition


@torch.no_grad()
def fit_photon_counting_rate(
    absorbed_rate_hz: TensorType,
    mean_readout: TensorType,
    exposure_time_s: TensorType | float,
    *,
    dark_frames: TensorType | None = None,
    dark_offset: float | None = None,
    gain: float | None = None,
    sample_weights: TensorType | None = None,
    dead_time_model: str = "nonparalyzable",
) -> PhotonCountingRateCalibration:
    """Fit dead time and gain to a total-trigger rate sweep.

    With `dead_time_model="nonparalyzable"`, the live fraction is
    `1 / (1 + rate * tau)`. With `"paralyzable"`, it is `exp(-rate * tau)`.
    The mean is the dark offset plus gain times exposure time times the
    absorbed rate and live fraction. The paralyzable model supports rates
    on both sides of the turnover.

    Rates and mean readouts are matching one-dimensional arrays for one
    pixel or uniform group. Supply absolute absorbed trigger rates in
    photons/s before dead time, and mean readouts per exposure in native
    readout units. The measured counter needs to include every trigger.
    Known `gain` is in readout units per trigger. Fitting gain and dead time
    together requires at least two distinct positive rates at positive weight.

    Dark frames supply the mean offset and the unbiased sample variance of
    readout noise. If omitted, use a known dark offset or the default of zero.
    Weights are relative inverse variances of the supplied means. The
    condition diagnostic is the weighted mean Jacobian's condition number
    after normalizing columns. Integration time and spectral efficiency
    require additional measurements.
    """
    _validate_dead_time_model(dead_time_model)
    rates = _array(absorbed_rate_hz, "absorbed_rate_hz", ndim=1)
    times = _exposures(exposure_time_s, rates)
    means = _array(mean_readout, "mean_readout", device=rates.device, ndim=1)
    if means.shape != rates.shape or (rates < 0).any():
        raise ValueError("Use matching readout means and nonnegative absorbed rates.")
    read_noise_std = None
    if dark_frames is not None:
        if dark_offset is not None:
            raise ValueError("Specify dark_frames or dark_offset.")
        dark, noise_variance = _dark_statistics(dark_frames, rates.device)
        read_noise_std = math.sqrt(noise_variance)
    else:
        dark = 0.0 if dark_offset is None else _scalar(dark_offset, "dark_offset")
    if gain is not None:
        gain = _scalar(gain, "gain")
        if gain <= 0:
            raise ValueError("gain must be positive.")

    weights = _weights(sample_weights, rates)
    used = weights > 0
    rates = rates[used]
    times = times[used]
    net = means[used] - dark
    weights = weights[used].sqrt()
    positive = rates > 0
    positive_rates = rates[positive]
    if positive_rates.numel() == 0 or not (net[positive] > 0).any():
        raise ValueError("Use a positive absorbed rate and a positive dark-corrected mean at that rate.")
    if gain is None and positive_rates.max() == positive_rates.min():
        raise ValueError("Fitting gain requires at least two distinct positive absorbed rates.")
    if not torch.isfinite(net).all():
        raise ValueError("The dark-corrected mean readouts must be finite.")

    rate_scale = rates.max()
    relative_rate = rates / rate_scale
    counts = times * rates
    count_scale = counts.max()
    if not torch.isfinite(count_scale) or count_scale <= 0:
        raise ValueError("The incident counts per exposure must be finite and positive at a nonzero rate.")
    response_scale = net[positive].abs().max()
    if gain is not None:
        maximum_signal = count_scale * gain
        if not torch.isfinite(maximum_signal) or maximum_signal <= 0:
            raise ValueError("The zero-dead-time readout must be finite and positive at a nonzero rate.")
        response_scale = torch.maximum(response_scale, maximum_signal)
    basis = (counts[positive] / count_scale) * weights[positive]
    target = (net[positive] / response_scale) * weights[positive]
    relative_rate = relative_rate[positive]
    fixed_gain = None if gain is None else maximum_signal / response_scale

    def evaluate(fractions):
        remaining = (1 - fractions)[:, None]
        live = remaining / (remaining + fractions[:, None] * relative_rate)
        design = basis * live
        if fixed_gain is None:
            amplitudes = (design * target).sum(dim=-1) / design.square().sum(dim=-1)
            amplitudes = amplitudes.clamp_min(0)
        else:
            amplitudes = fixed_gain.expand_as(fractions)
        residuals = amplitudes[:, None] * design - target
        return residuals.square().sum(dim=-1), amplitudes

    if dead_time_model == "paralyzable":
        tau, positive_error, fitted_gain, condition = _fit_paralyzable(
            positive_rates, basis, target, fixed_gain, response_scale, count_scale,
        )
        if gain is None:
            gain = fitted_gain
    else:
        fraction, error, amplitude = _minimize_dead_fraction(evaluate, rates)
        positive_error = error.sqrt()
        occupancy = fraction / (1 - fraction)
        tau = float(occupancy / rate_scale)
        condition = 1.0
        if gain is None:
            gain = float(amplitude * (response_scale / count_scale))
            live = 1 / (1 + occupancy * relative_rate)
            level = basis * live
            condition = _condition(level, level * live * relative_rate)
    if not math.isfinite(gain) or gain <= 0 or not math.isfinite(tau):
        raise ValueError("The fitted gain and dead time must be physically and numerically valid.")
    positive_rmse = float(positive_error * response_scale)
    dark_rmse = float(torch.linalg.vector_norm(net[~positive] * weights[~positive]))
    return PhotonCountingRateCalibration(
        tau, gain, dark, read_noise_std, math.hypot(positive_rmse, dark_rmse), condition,
        dead_time_model=dead_time_model,
    )


@torch.no_grad()
def fit_photon_counting_gain(
    dark_frames: TensorType,
    illuminated_mean: TensorType,
    illuminated_variance: TensorType,
    *,
    sample_weights: TensorType | None = None,
) -> PhotonCountingGainCalibration:
    """Estimate gain from the temporal photon-transfer line at low flux.

    Use repeated measurements for the same pixel or uniform group with
    negligible dead-time losses, stable illumination, and matched exposure
    and readout settings for the frames within each point. Supply one mean
    and temporal variance in readout units per illumination level. This
    fit assumes independent Poisson counts and additive read noise, so
    `variance = dark_variance + gain * (mean - dark_mean)`.
    """
    means = _array(illuminated_mean, "illuminated_mean", ndim=1)
    variances = _array(illuminated_variance, "illuminated_variance", device=means.device, ndim=1)
    if variances.shape != means.shape or (variances < 0).any():
        raise ValueError("Use one nonnegative variance per illuminated mean.")
    dark, noise_variance = _dark_statistics(dark_frames, means.device)
    weights = _weights(sample_weights, means)
    used = weights > 0
    net = means[used] - dark
    if not torch.isfinite(net).all() or not (net > 0).all():
        raise ValueError("Positive-weight illuminated means must exceed the dark offset.")
    scale = net.max()
    predictor = net / scale
    variance = variances[used] - noise_variance
    weights = weights[used]
    gain = float((weights * predictor * variance).sum() / (weights * predictor.square()).sum() / scale)
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("The observations do not identify a positive gain.")
    residual = variance - gain * net
    variance_rmse = float((weights * residual.square()).sum().sqrt())
    return PhotonCountingGainCalibration(gain, dark, math.sqrt(noise_variance), variance_rmse)


@torch.no_grad()
def fit_rate_dependent_response(
    rate_knots_hz: TensorType,
    absorbed_spectra_hz: TensorType,
    detected_window_rates_hz: TensorType,
    exposure_time_s: float | tuple[float, ...],
    *,
    dead_time_s: float = 0.0,
    efficiency: TensorType | None = None,
    sample_weights: TensorType | None = None,
    iterations: int = 500,
) -> PhotonCountingResponseCalibration:
    """Fit a rate-dependent response to known absorbed calibration spectra.

    Use `(observations, input energies)` absorbed rates before dead time and
    `(observations, windows)` measured mean rates after dead time, in photon
    or pulse counts/s per pixel. Remove electronic gain and offset first.
    `efficiency`, when supplied, records the absorption probability to apply
    at simulation time. The fit inputs already account for absorption.
    Use fixed, independently calibrated dead time when its losses should be
    modeled separately. Each observation needs positive total absorbed rate.

    Interpolation is linear between the supplied knots, with constant endpoint
    responses outside them. The weighted design must distinguish all energy
    columns across the knots. A single fixed spectral composition at several
    rates can only calibrate a single effective input column. The fitted
    objective is squared error after dividing by accepted trigger rates.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    tau = _scalar(dead_time_s, "dead_time_s")
    if tau < 0:
        raise ValueError("dead_time_s must be nonnegative.")
    absorbed = _array(absorbed_spectra_hz, "absorbed_spectra_hz", ndim=2)
    observed = _array(detected_window_rates_hz, "detected_window_rates_hz", device=absorbed.device, ndim=2)
    knots = _array(rate_knots_hz, "rate_knots_hz", device=absorbed.device, ndim=1)
    if knots.numel() < 2 or knots[0] < 0 or (knots.diff() <= 0).any():
        raise ValueError("Use at least two strictly increasing, nonnegative rate knots.")
    if absorbed.shape[0] != observed.shape[0] or (absorbed < 0).any() or (observed < 0).any():
        raise ValueError("Use matched spectra and window rates with nonnegative values.")
    if efficiency is not None:
        efficiency = _array(efficiency, "efficiency", device=absorbed.device, ndim=1)
        if efficiency.shape[0] != absorbed.shape[-1] or ((efficiency < 0) | (efficiency > 1)).any():
            raise ValueError("Use one absorption probability in [0, 1] for each incident energy.")
    rate = absorbed.sum(dim=-1)
    if not (torch.isfinite(rate) & (rate > 0)).all():
        raise ValueError("Every calibration spectrum must have a finite positive rate.")
    accepted = rate / (1 + tau * rate)
    targets = observed / accepted[:, None]
    if not torch.isfinite(targets).all():
        raise ValueError("Window rates divided by accepted trigger rates must be finite.")

    upper = torch.searchsorted(knots, rate).clamp(1, knots.numel() - 1)
    lower = upper - 1
    alpha = ((rate - knots[lower]) / (knots[upper] - knots[lower])).clamp(0, 1)
    basis = rate.new_zeros((rate.numel(), knots.numel()))
    basis.scatter_(1, lower[:, None], (1 - alpha)[:, None])
    basis.scatter_(1, upper[:, None], alpha[:, None])
    design = (basis[:, :, None] * (absorbed / rate[:, None])[:, None, :]).flatten(1)
    weights = _weights(sample_weights, rate)
    scale = weights.sqrt()[:, None]
    weighted_design = design * scale
    weighted_targets = targets * scale
    if weighted_design.shape[0] < weighted_design.shape[1]:
        raise ValueError("Calibration spectra must distinguish all energies across the rate knots.")
    singular_values = torch.linalg.svdvals(weighted_design)
    tolerance = max(weighted_design.shape) * torch.finfo(absorbed.dtype).eps * singular_values[0]
    if singular_values[-1] <= tolerance:
        raise ValueError("Calibration spectra must distinguish all energies across the rate knots.")

    def project(values):
        positive = values.clamp_min(0)
        return torch.where(positive.sum(-1, keepdim=True) > 1, _project_simplex(values), positive)

    gram = weighted_design.T @ weighted_design
    rhs = weighted_design.T @ weighted_targets
    response = project(torch.linalg.lstsq(weighted_design, weighted_targets).solution)
    extrapolated = response
    momentum = 1.0
    lipschitz = singular_values[0].square()
    for _ in range(iterations):
        estimate = project(extrapolated - (gram @ extrapolated - rhs) / lipschitz)
        next_momentum = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
        extrapolated = estimate + ((momentum - 1) / next_momentum) * (estimate - response)
        response, momentum = estimate, next_momentum

    residual = (design @ response - targets) * accepted[:, None]
    rmse = torch.linalg.vector_norm(residual * scale) / math.sqrt(observed.shape[-1])
    table = response.reshape(knots.numel(), absorbed.shape[-1], observed.shape[-1]).transpose(-1, -2).contiguous()
    configuration = RateDependentResponse(tuple(knots.tolist()), table, exposure_time_s, dead_time_s=tau, efficiency=efficiency)
    return PhotonCountingResponseCalibration(configuration, float(rmse), float(singular_values[0] / singular_values[-1]))
