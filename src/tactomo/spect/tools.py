"""Count-domain preprocessing for SPECT energy windows."""

from __future__ import annotations

import math
from numbers import Real

import torch

from ..core import TensorType
from ..core._mlem import real_tensor, require_nonnegative

__all__ = ["triple_energy_window_scatter"]


def triple_energy_window_scatter(
    lower_counts: TensorType,
    upper_counts: TensorType,
    *,
    lower_width_kev: float,
    photopeak_width_kev: float,
    upper_width_kev: float,
    return_variance: bool = False,
) -> TensorType | tuple[TensorType, TensorType]:
    """Estimate scatter counts in a photopeak window from two side windows.

    The three windows are disjoint. The side counts must be aligned per
    view and detector bin and acquired at the same exposure as the photopeak.
    TEW estimates scatter by multiplying the average side-window count
    density by the photopeak width. The values can be passed as the additive
    ``background`` for reconstruction of the original photopeak counts.

    With ``return_variance=True``, also return the propagated count variance
    assuming independent Poisson side windows. The arrays have the original
    shape. Torch inputs keep their device and autograd, and two NumPy inputs
    return NumPy arrays. Computation uses at least float32.
    """
    for name, width in (
        ("lower_width_kev", lower_width_kev), ("photopeak_width_kev", photopeak_width_kev),
        ("upper_width_kev", upper_width_kev),
    ):
        if isinstance(width, bool) or not isinstance(width, Real) or not math.isfinite(width) or width <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if not isinstance(return_variance, bool):
        raise TypeError("return_variance must be a bool.")

    lower, upper = real_tensor(lower_counts, "lower_counts"), real_tensor(upper_counts, "upper_counts")
    if lower.shape != upper.shape:
        raise ValueError("Lower and upper window counts must have equal shapes.")
    lower_is_tensor = isinstance(lower_counts, torch.Tensor)
    upper_is_tensor = isinstance(upper_counts, torch.Tensor)
    if lower_is_tensor and upper_is_tensor and lower.device != upper.device:
        raise ValueError("Move both side-window count tensors to the same device.")
    device = lower.device if lower_is_tensor else upper.device
    dtype = torch.float64 if torch.float64 in (lower.dtype, upper.dtype) else torch.float32
    lower = lower.to(device=device, dtype=dtype)
    upper = upper.to(device=device, dtype=dtype)
    require_nonnegative(lower, "lower_counts")
    require_nonnegative(upper, "upper_counts")

    half_peak = 0.5 * float(photopeak_width_kev)
    weight_lower = half_peak / float(lower_width_kev)
    weight_upper = half_peak / float(upper_width_kev)
    scatter = weight_lower * lower + weight_upper * upper
    require_nonnegative(scatter, "Estimated scatter")
    torch_output = lower_is_tensor or upper_is_tensor
    if return_variance:
        variance = (weight_lower * weight_lower) * lower + (weight_upper * weight_upper) * upper
        require_nonnegative(variance, "Estimated scatter variance")
        return (scatter, variance) if torch_output else (scatter.numpy(), variance.numpy())
    return scatter if torch_output else scatter.numpy()
