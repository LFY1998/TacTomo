"""Display transforms shared by imaging modalities."""

import math
from numbers import Real

import torch

from ..core import TensorType
from ..core.tensors import as_tensor


def amplitude_to_db(
    amplitude: TensorType, *, dynamic_range_db: float = 60.0, reference: float | None = None,
) -> TensorType:
    """Scale nonnegative amplitudes to [-dynamic_range_db, 0] using 20 log10.

    The default reference is the peak over the entire array. A fixed positive
    reference allows multiple arrays to share a display scale. Zeros map to
    the display floor, including when the entire array is zero. Float64 input
    stays in float64, and other real inputs produce float32. Tensors stay on
    their device and keep their autograd graph.
    """
    data = as_tensor(amplitude)
    if data.layout != torch.strided or data.is_nested or data.is_quantized or data.is_complex():
        raise TypeError("amplitude must be a dense, real, unquantized array.")
    data = data.to(dtype=torch.float64 if data.dtype == torch.float64 else torch.float32)
    if (
        isinstance(dynamic_range_db, bool) or not isinstance(dynamic_range_db, Real)
        or not 0 < dynamic_range_db <= torch.finfo(data.dtype).max
    ):
        raise ValueError("dynamic_range_db must be positive and finite in the output dtype.")
    if reference is not None and (
        isinstance(reference, bool) or not isinstance(reference, Real) or reference <= 0 or not math.isfinite(reference)
    ):
        raise ValueError("reference must be a positive finite amplitude.")
    if not bool((torch.isfinite(data) & (data >= 0)).all()):
        raise ValueError("amplitude values must be finite and nonnegative.")
    if data.numel():
        positive = data > 0
        if reference is None:
            peak = data.amax()
            log_reference = torch.where(peak > 0, peak, 1.0).log10()
        else:
            log_reference = math.log10(reference)
        level = 20 * (torch.where(positive, data, 1.0).log10() - log_reference)
        data = torch.where(positive, level.clamp(-dynamic_range_db, 0.0), -float(dynamic_range_db))
    return data if isinstance(amplitude, torch.Tensor) else data.numpy()
