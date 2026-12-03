"""Calibrated energy and spatial redistribution of removed primary photons."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn.functional import conv1d

from .scatter import _gaussian
from .scatter_footprint import ScatterFootprint, _footprint_blur, _prepare_footprint


def _width(name, value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        widths = tuple(value)
    else:
        widths = (value,)
    if any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or w < 0 for w in widths):
        raise ValueError(f"{name} must give a finite nonnegative width or a pair of widths (U, V).")
    return tuple(map(float, widths)) if len(widths) == 2 else float(widths[0])


@dataclass(frozen=True)
class ScatterTransition:
    """Redistribute a fraction of one source energy bin to one detector energy bin."""

    source_bin: int
    destination_bin: int
    fraction: float
    sigma_mm: float | tuple[float, float] | None = None
    footprint: ScatterFootprint | None = None

    def __post_init__(self):
        indices = (self.source_bin, self.destination_bin)
        if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in indices):
            raise ValueError("Scatter bin indices must be zero-based nonnegative integers.")
        if self.destination_bin > self.source_bin:
            raise ValueError("Scatter destination energy must be at or below the source energy.")
        if isinstance(self.fraction, bool) or not isinstance(self.fraction, Real) or not 0 <= self.fraction <= 1:
            raise ValueError("Scatter fraction must be in [0, 1].")
        object.__setattr__(self, "source_bin", int(self.source_bin))
        object.__setattr__(self, "destination_bin", int(self.destination_bin))
        object.__setattr__(self, "fraction", float(self.fraction))
        if self.footprint is not None:
            if not isinstance(self.footprint, ScatterFootprint):
                raise TypeError("footprint must be a ScatterFootprint.")
            if self.sigma_mm is not None:
                raise ValueError("Specify a tabulated footprint or a Gaussian sigma_mm per transition.")
        if self.sigma_mm is not None:
            object.__setattr__(self, "sigma_mm", _width("Transition sigma_mm", self.sigma_mm))


@dataclass(frozen=True)
class RedistributionScatter:
    """Detector-plane scatter approximation with sparse energy transitions.

    Bin indices refer to the ascending energies of the X-ray spectrum. Each
    transition convolves the removed primary fluence of its source bin with
    a normalized Gaussian or tabulated footprint and sends the calibrated fraction to its destination
    bin. The detector boundary is zero-padded. Multiple transitions may share
    a source or destination. Fractions from one source must sum to at most one.

    `sigma_mm` is shared unless overridden by a transition. A pair gives the
    widths in `(U, V)` order on a two-dimensional detector. Zero means no blur
    on that axis. Widths and fractions are fixed calibration parameters.
    """

    transitions: tuple[ScatterTransition, ...]
    sigma_mm: float | tuple[float, float]

    def __post_init__(self):
        try:
            transitions = tuple(self.transitions)
        except TypeError as error:
            raise ValueError("Scatter transitions must be a sequence of ScatterTransition values.") from error
        if not transitions or any(not isinstance(value, ScatterTransition) for value in transitions):
            raise ValueError("Provide one or more ScatterTransition values.")
        budgets = defaultdict(list)
        for transition in transitions:
            budgets[transition.source_bin].append(transition.fraction)
        if any(math.fsum(fractions) > 1 for fractions in budgets.values()):
            raise ValueError("Scatter fractions for each source bin must sum to at most one.")
        object.__setattr__(self, "transitions", transitions)
        object.__setattr__(self, "sigma_mm", _width("Scatter sigma_mm", self.sigma_mm))


@dataclass(frozen=True)
class AdaptiveScatter:
    """Blend calibrated scatter kernels using the local loss of primary photons.

    Each `primary_loss` knot is a fraction in [0, 1]. For a ray and source
    energy, use the fraction of primary photons removed along that ray to
    linearly blend the neighboring kernels before convolution. Values outside
    the calibrated interval use the nearest kernel. Kernels are calibrated
    for the scanner geometry and may have different widths and transitions.
    """

    primary_loss: tuple[float, ...]
    kernels: tuple[RedistributionScatter, ...]

    def __post_init__(self):
        try:
            knots, kernels = tuple(self.primary_loss), tuple(self.kernels)
        except TypeError as error:
            raise ValueError("Provide sequences of primary loss knots and kernels.") from error
        if len(knots) < 2 or len(knots) != len(kernels) or any(
            not isinstance(kernel, RedistributionScatter) for kernel in kernels
        ):
            raise ValueError("Provide one redistribution kernel per primary loss knot, with at least two knots.")
        if any(isinstance(loss, bool) or not isinstance(loss, Real) or not 0 <= loss <= 1 for loss in knots):
            raise ValueError("Primary loss knots must be finite fractions in [0, 1].")
        # The native spectral calculation uses float32 transmission.
        quantized = torch.tensor(knots, dtype=torch.float32, device="cpu")
        if (quantized.diff() < torch.finfo(torch.float32).tiny).any():
            raise ValueError("Primary loss knots must be strictly increasing at float32 precision.")
        object.__setattr__(self, "primary_loss", tuple(map(float, knots)))
        object.__setattr__(self, "kernels", kernels)


def _blur(values, kernels, *, adjoint=False):
    if kernels[0].ndim < 3:
        return _footprint_blur(values, kernels[0], adjoint=adjoint)
    for axis, kernel in zip(range(-len(kernels), 0), kernels):
        if kernel.numel() == 1:
            continue
        rows = values.movedim(axis, -1)
        filtered = conv1d(rows.reshape(-1, 1, rows.shape[-1]), kernel.to(rows.dtype), padding=kernel.numel() // 2)
        values = filtered.reshape(rows.shape).movedim(-1, axis)
    return values


def _blur_exposures(values, kernels, *, adjoint=False):
    exposure_axis = -len(kernels) - 1
    return _blur(values.movedim(-1, exposure_axis), kernels, adjoint=adjoint).movedim(exposure_axis, -1)


def _adaptive_loss(primary, support, *, derivative=False):
    loss = (1 - primary).clamp_min(0)
    left, center, right = support
    increasing = 1.0 if left is None else torch.where(loss >= left, (loss - left) / (center - left), 0)
    decreasing = 1.0 if right is None else torch.where(loss < right, (right - loss) / (right - center), 0)
    weight = torch.where(loss < center, increasing, decreasing)
    if not derivative:
        return loss * weight
    ascent = 0.0 if left is None else (loss >= left).to(loss.dtype) / (center - left)
    descent = 0.0 if right is None else (loss < right).to(loss.dtype) / (center - right)
    slope = torch.where(loss < center, ascent, descent)
    return torch.where(primary <= 1, -(weight + loss * slope), 0)


def _redistribute(transmission, incident, topology, fractions, kernels, axes, direction=None):
    shape = (*transmission.shape[:-1], *incident.shape[-2:])
    if not transmission.numel() or not incident.numel():
        return transmission.new_zeros(shape)
    # A functional transform can map either argument. Carry both batch rules
    # into the scratch tensor before accumulating disjoint energy channels.
    reference = transmission if direction is None else direction
    prototype = reference[(0,) * reference.ndim] + incident[(0,) * incident.ndim]
    output = prototype.new_zeros(shape, dtype=transmission.dtype)
    spatial = incident.ndim > 2
    for index, (src, dst, support) in enumerate(topology):
        source = transmission[..., src]
        if support is not None:
            loss = _adaptive_loss(source, support, derivative=direction is not None)
            if direction is not None:
                loss = loss * direction[..., src]
        else:
            loss = (1 - source).clamp_min(0) if direction is None else torch.where(source <= 1, -direction[..., src], 0)
        weights = kernels[index * axes:(index + 1) * axes]
        if spatial:
            photons = loss.unsqueeze(-1) * incident[..., src]
            output[..., dst].add_(_blur_exposures(photons, weights) * fractions[index])
        else:
            panel = _blur(loss, weights)
            output[..., dst].add_(panel[..., None] * (fractions[index] * incident[:, src]))
    return output


class _Redistribute(torch.autograd.Function):
    """Replay one transition at a time, without retaining its filtered panel."""

    @staticmethod
    def forward(transmission, incident, topology, axes, fractions, *kernels):
        return _redistribute(transmission, incident, topology, fractions, kernels, axes)

    @staticmethod
    def setup_context(ctx, inputs, output):
        transmission, incident, ctx.topology, ctx.axes, fractions, *kernels = inputs
        ctx.save_for_backward(transmission, incident, fractions, *kernels)
        ctx.save_for_forward(transmission, incident, fractions, *kernels)

    @staticmethod
    def backward(ctx, gradient):
        transmission, incident, fractions, *kernels = ctx.saved_tensors
        grad_transmission = gradient.new_zeros(transmission.shape) if ctx.needs_input_grad[0] else None
        grad_incident = gradient.new_zeros(incident.shape, dtype=incident.dtype) if ctx.needs_input_grad[1] else None
        if gradient.numel():
            spatial = incident.ndim > 2
            shared_axes = tuple(range(transmission.ndim - ctx.axes - 1))
            with torch.autocast(device_type=transmission.device.type, enabled=False):
                for index, (src, dst, support) in enumerate(ctx.topology):
                    weights = kernels[index * ctx.axes:(index + 1) * ctx.axes]
                    grad = gradient[..., dst]
                    source = transmission[..., src]
                    if spatial:
                        blurred_exposures = _blur_exposures(grad, weights, adjoint=True) * fractions[index]
                    if grad_transmission is not None:
                        if spatial:
                            blurred = (blurred_exposures * incident[..., src]).sum(-1)
                        else:
                            rays = (grad * (fractions[index] * incident[:, src])).sum(-1)
                            blurred = _blur(rays, weights, adjoint=True)
                        if support is None:
                            grad_transmission[..., src].sub_(torch.where(source <= 1, blurred, 0))
                        else:
                            grad_transmission[..., src].add_(blurred * _adaptive_loss(source, support, derivative=True))
                    if grad_incident is not None:
                        loss = (1 - source).clamp_min(0) if support is None else _adaptive_loss(source, support)
                        if spatial:
                            grad_incident[..., src].add_((blurred_exposures * loss.unsqueeze(-1)).sum(shared_axes))
                        else:
                            rays = _blur(loss, weights) * fractions[index]
                            grad_incident[:, src].add_(torch.einsum("...s,...->s", grad, rays))
        return grad_transmission, grad_incident, None, None, None, *(None for _ in kernels)

    @staticmethod
    def jvp(ctx, grad_transmission, grad_incident, _topology, _axes, _fractions, *_kernels):
        transmission, incident, fractions, *kernels = ctx.saved_tensors
        args = (ctx.topology, fractions, kernels, ctx.axes)
        tangent = None if grad_transmission is None else _redistribute(transmission, incident, *args, grad_transmission)
        if grad_incident is not None:
            contribution = _redistribute(transmission, grad_incident, *args)
            tangent = contribution if tangent is None else tangent + contribution
        return tangent

    @staticmethod
    def vmap(info, in_dims, transmission, incident, topology, axes, fractions, *kernels):
        transmission_dim, incident_dim, _topology_dims, *calibration_dims = in_dims
        if any(dim is not None for dim in calibration_dims):
            raise ValueError("Scatter calibration is fixed across mapped inputs.")
        args = (topology, axes, fractions, *kernels)
        if incident_dim is None:
            if transmission_dim is None:
                return _Redistribute.apply(transmission, incident, *args), None
            return _Redistribute.apply(transmission.movedim(transmission_dim, 0), incident, *args), 0
        incident = incident.movedim(incident_dim, 0)
        if transmission_dim is None:
            transmission = transmission.expand(info.batch_size, *transmission.shape)
        else:
            transmission = transmission.movedim(transmission_dim, 0)
        if not info.batch_size:
            return _Redistribute.apply(transmission, incident.sum(0), *args), 0
        return torch.stack([_Redistribute.apply(x, y, *args) for x, y in zip(transmission, incident)]), 0


class _RedistributionBlur(nn.Module):
    def __init__(self, model, detector_shape, pitch_mm, energy_bins):
        super().__init__()
        self._panel = tuple(detector_shape)
        self._pitch = tuple(pitch_mm)
        self._energy_bins = int(energy_bins)
        topology = []
        fractions = []
        kernel_names = []
        self.has_footprints = False
        calibrated = [(model, None)]
        if isinstance(model, AdaptiveScatter):
            knots = model.primary_loss
            supports = zip((None, *knots[:-1]), knots, (*knots[1:], None))
            calibrated = list(zip(model.kernels, supports))
        transitions = (
            (transition, calibration.sigma_mm, support)
            for calibration, support in calibrated
            for transition in calibration.transitions
        )
        for transition, default_width, support in transitions:
            if transition.source_bin >= energy_bins:
                raise ValueError("Scatter bin indices must be within the X-ray spectrum.")
            if transition.fraction == 0:
                continue
            if transition.footprint is None:
                width = default_width if transition.sigma_mm is None else transition.sigma_mm
                widths = width if isinstance(width, tuple) else (width,) * len(self._panel)
                if len(widths) != len(self._panel):
                    raise ValueError("Anisotropic scatter widths require a two-dimensional detector.")
                kernels = (_gaussian(size, pitch, sigma) for size, pitch, sigma in zip(self._panel, self._pitch, widths))
            else:
                self.has_footprints = True
                footprint = _prepare_footprint(transition.footprint, self._panel, self._pitch)
                # Keep the same flat buffer layout for every transition.
                kernels = (footprint, *(footprint.new_ones(1) for _ in self._panel[1:]))
            topology.append((transition.source_bin, transition.destination_bin, support))
            fractions.append(transition.fraction)
            for kernel in kernels:
                name = f"_kernel_{len(kernel_names)}"
                self.register_buffer(name, kernel)
                kernel_names.append(name)
        self._topology = tuple(topology)
        self._kernel_names = tuple(kernel_names)
        self.register_buffer("_fractions", torch.tensor(fractions, dtype=torch.float32))

    def get_extra_state(self):
        topology = tuple((src, dst) if support is None else (src, dst, support) for src, dst, support in self._topology)
        return self._panel, self._pitch, self._energy_bins, topology

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise RuntimeError("Scatter state requires matching detector calibration and transition bins.")

    def forward(self, transmission, incident):
        """Return `(B, view, U[, V], S, E)` photons from a uniform or cell-wise spectrum."""
        expected = (*self._panel, self._energy_bins)
        if (
            transmission.shape[2:] != expected or incident.ndim < 2 or incident.shape[-1] != self._energy_bins
            or incident.shape[:-2] not in ((), self._panel)
        ):
            raise ValueError("Scatter inputs require (B, view, U[, V], E) and (S, E) or (U[, V], S, E).")
        kernels = tuple(getattr(self, name) for name in self._kernel_names)
        with torch.autocast(device_type=transmission.device.type, enabled=False):
            args = (self._topology, len(self._panel), self._fractions, *kernels)
            if torch.compiler.is_compiling():
                return _redistribute(transmission, incident, self._topology, self._fractions, kernels, len(self._panel))
            return _Redistribute.apply(transmission, incident, *args)
