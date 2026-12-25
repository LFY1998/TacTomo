"""Projection-domain photon statistics for reduced-exposure CT."""

from __future__ import annotations

from numbers import Real
from typing import Literal

import numpy as np
import torch

from tactomo.core import ExecutionConfig, TensorType
from tactomo.core.tensors import as_tensor, restore_tensor

from ._count_rng import independent_count_generator


_BINOMIAL_EXACT_INTEGER_MAX = 2**53
# CUDA's Poisson kernel returns a uint32 sample. Leave room above the Poisson
# mean for its random variation within that common CPU/CUDA range.
_POISSON_MAX_MEAN = 2**31


def _real_array(values: TensorType, name: str) -> torch.Tensor:
    array = as_tensor(values)
    if (
        array.layout != torch.strided or array.is_nested or array.is_quantized
        or array.is_complex() or array.dtype == torch.bool
    ):
        raise TypeError(f"{name} must be a dense real-valued array.")
    return array.detach()


def _field(value: TensorType | float, counts: torch.Tensor, dtype: torch.dtype, name: str) -> torch.Tensor:
    if isinstance(value, Real) and not isinstance(value, bool):
        field = torch.as_tensor(value, device=counts.device, dtype=dtype)
    else:
        field = _real_array(value, name).to(device=counts.device, dtype=dtype)
    try:
        shape = torch.broadcast_shapes(field.shape, counts.shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} must broadcast to the count array shape.") from exc
    if shape != counts.shape:
        raise ValueError(f"{name} must broadcast to the count array shape without adding axes.")
    return field


def _observe_thinned(counts: torch.Tensor, dose: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    if counts.is_floating_point():
        trials = counts.double()
        format_limits = torch.finfo(counts.dtype)
        max_count = min(2 / format_limits.eps, format_limits.max, _BINOMIAL_EXACT_INTEGER_MAX)
        valid = torch.isfinite(trials) & (trials >= 0) & (trials <= max_count) & (trials == trials.trunc())
    else:
        # Check the integer range before conversion so values just beyond 2**53
        # and high uint64 values cannot pass through rounding or wraparound.
        integer = counts.to(torch.int64)
        valid = (integer >= 0) & (integer <= _BINOMIAL_EXACT_INTEGER_MAX)
        trials = integer.double()
    if not bool(valid.all()):
        raise ValueError("observed_counts must be nonnegative integers in the exact sampling and output range.")
    probability = dose.expand_as(trials)
    count_generator = independent_count_generator(trials, generator)
    return torch.binomial(trials, probability, generator=count_generator).to(dtype=counts.dtype)


@torch.no_grad()
def simulate_low_dose(
    counts: TensorType,
    dose_fraction: TensorType | float,
    *,
    input_kind: Literal["expected_photons", "observed_counts"],
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    gain: TensorType | float = 1.0,
    dark_offset: TensorType | float = 0.0,
    read_noise_std: TensorType | float = 0.0,
) -> TensorType:
    """Simulate a lower-exposure photon-counting acquisition in projection space.

    ``dose_fraction`` in ``(0, 1]`` is the relative exposure at fixed spectrum
    and linear detector response. A scalar or array broadcastable to the
    projection shape may be supplied. Select the input kind explicitly:

    - ``expected_photons`` samples Poisson counts with mean
      ``dose_fraction * counts``. The input is a mean photon count before
      electronic gain, dark offset and read noise. The optional scalar or
      broadcastable electronics fields yield ``gain * photons + dark_offset +
      noise``, with independent zero-mean Gaussian noise in readout units.
    - ``observed_counts`` samples a binomial number of retained photons from
      each observed integer count. Supply raw counts from a linear
      photon-counting detector. Multichannel data require mutually exclusive
      energy windows. This draws a subset of the original counts, so the
      paired observations share fluctuations. No electronics model is applied
      in this mode.

    Torch inputs default to their own device. NumPy inputs default to CPU and
    return NumPy arrays even when the computation is explicitly placed on
    CUDA. Observed counts keep the input dtype. Expected counts return
    float64 for float64 or 64-bit integer input and float32 otherwise. A
    generator must be on the compute device. Sampling is not differentiable.
    """
    if not isinstance(input_kind, str) or input_kind not in ("expected_photons", "observed_counts"):
        raise ValueError("input_kind must be 'expected_photons' or 'observed_counts'.")
    observations = _real_array(counts, "counts")
    config = ExecutionConfig(
        device=observations.device if device is None else device,
        output="numpy" if isinstance(counts, np.ndarray) else "torch",
    )
    observations = observations.to(config.resolve_device())
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("generator must be a torch.Generator.")
        generator_device = generator.device
        if generator_device.type != observations.device.type or (
            generator_device.index is not None and generator_device.index != observations.device.index
        ):
            raise ValueError("generator must be on the compute device.")

    dose = _field(dose_fraction, observations, torch.float64, "dose_fraction")
    if not bool((torch.isfinite(dose) & (dose > 0) & (dose <= 1)).all()):
        raise ValueError("dose_fraction must be finite and in (0, 1].")

    if input_kind == "observed_counts":
        if not all(isinstance(value, Real) and not isinstance(value, bool) and value == default for value, default in (
            (gain, 1.0), (dark_offset, 0.0), (read_noise_std, 0.0),
        )):
            raise ValueError("Electronic readout parameters require input_kind='expected_photons'.")
        result = _observe_thinned(observations, dose, generator)
    else:
        dtype = torch.float64 if observations.dtype in (torch.float64, torch.int64, torch.uint64) else torch.float32
        high_dose = observations.to(dtype=dtype)
        mean = torch.empty_like(high_dose)
        torch.mul(high_dose, dose, out=mean)
        if not bool(((high_dose >= 0) & torch.isfinite(mean) & (mean <= _POISSON_MAX_MEAN)).all()):
            raise ValueError(f"Expected photon counts must be finite, nonnegative, and at most {_POISSON_MAX_MEAN} after dose scaling.")
        scale = _field(gain, observations, dtype, "gain")
        offset = _field(dark_offset, observations, dtype, "dark_offset")
        std = _field(read_noise_std, observations, dtype, "read_noise_std")
        if not bool((torch.isfinite(scale) & (scale > 0)).all()):
            raise ValueError("gain must be finite and positive.")
        if not bool(torch.isfinite(offset).all()):
            raise ValueError("dark_offset must be finite.")
        if not bool((torch.isfinite(std) & (std >= 0)).all()):
            raise ValueError("read_noise_std must be finite and nonnegative.")

        count_generator = independent_count_generator(mean, generator)
        result = torch.poisson(mean, generator=count_generator).mul_(scale).add_(offset)
        if bool((std > 0).any()):
            noise = torch.empty_like(result).normal_(generator=generator)
            result.addcmul_(noise, std)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("The simulated detector readout exceeds the output dtype range.")

    return restore_tensor(result, config, device=observations.device)
