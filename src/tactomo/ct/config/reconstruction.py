"""Configuration objects for analytical and iterative CT reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

from ..types import FilterType


DEFAULT_FDK_WORKSPACE_BYTES = 128 * 1024**2


@dataclass
class ReconstructionConfig:
    """Base configuration for reconstruction algorithms."""


def _filter_type(value: FilterType | str) -> FilterType:
    if isinstance(value, FilterType):
        return value
    if isinstance(value, str):
        try:
            return FilterType(value.strip().lower().replace("_", "-"))
        except ValueError:
            pass
    choices = ", ".join(item.value for item in FilterType)
    raise ValueError(f"Unknown filter type {value!r}. Choose from {choices}.")


@dataclass
class FBPConfig(ReconstructionConfig):
    """Filter selection for parallel- and fan-beam backprojection."""

    filter_type: FilterType | str = FilterType.RAMP

    def __post_init__(self) -> None:
        self.filter_type = _filter_type(self.filter_type)


@dataclass
class FDKConfig(ReconstructionConfig):
    """Filtering, memory mode, and workspace target for cone-beam FDK.

    Auto selects between full and streamed reconstruction based on CUDA
    memory and projection placement. Stream bounds the temporary working set
    independently of the input and final output size. The result follows
    the input by default. Use output_device="compute" to keep a Torch result
    on the compute device, or offload_output=True to keep it on CPU.
    """

    filter_type: FilterType | str = FilterType.RAMP
    workspace_bytes: int = DEFAULT_FDK_WORKSPACE_BYTES
    memory_mode: Literal["auto", "full", "stream"] = "auto"
    offload_output: bool = False
    output_device: Literal["input", "compute"] = "input"

    def __post_init__(self) -> None:
        self.filter_type = _filter_type(self.filter_type)
        self.workspace_bytes = validate_fdk_workspace(self.workspace_bytes)
        validate_fdk_memory_mode(self.memory_mode, self.offload_output)
        if not isinstance(self.output_device, str) or self.output_device not in ("input", "compute"):
            raise ValueError("FDK output_device must be 'input' or 'compute'.")
        if self.offload_output and self.output_device == "compute":
            raise ValueError("FDK cannot combine offload_output=True and output_device='compute'.")


def validate_fdk_workspace(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 < value < (1 << 63):
        raise ValueError("workspace_bytes must be a positive 64-bit integer.")
    return int(value)


def validate_fdk_memory_mode(mode: str, offload_output: bool) -> None:
    if not isinstance(mode, str) or mode not in ("auto", "full", "stream"):
        raise ValueError("memory_mode must be 'auto', 'full', or 'stream'.")
    if not isinstance(offload_output, bool):
        raise TypeError("offload_output must be a bool.")
    if offload_output and mode == "full":
        raise ValueError("offload_output=True requires memory_mode='auto' or 'stream'.")


@dataclass
class CGLSConfig(ReconstructionConfig):
    """Weighted conjugate-gradient least squares with a zero initial image.

    ``regularization`` multiplies the squared image norm. ``tolerance``
    is relative to the initial normal residual and freezes converged images
    independently. The minimum effective tolerance is eight float32 machine
    epsilons to limit updates driven by roundoff. During eager backward,
    ``checkpoint_interval`` controls how many iterations to recompute per block.
    """

    max_iterations: int = 20
    tolerance: float = 1e-5
    regularization: float = 0.0
    checkpoint_interval: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_iterations", "checkpoint_interval"):
            value = getattr(self, name)
            if name == "checkpoint_interval" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
            setattr(self, name, int(value))
        for name in ("tolerance", "regularization"):
            value = getattr(self, name)
            if not _is_finite_real(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative, got {value!r}.")
            setattr(self, name, float(value))


@dataclass
class OSSARTConfig(ReconstructionConfig):
    """Iteration, relaxation, subset, and memory settings for OS-SART.

    A tolerance of zero runs all iterations. A shuffle seed of None varies
    the subset order between calls. The sensitivity cache budget limits how
    much per-subset column normalization is retained within a reconstruction
    call. OS-SART recomputes weights when they exceed this budget. Set
    nonnegative=True to project each subset update onto nonnegative values.
    activity_cache_bytes limits the CUDA storage for clamp decisions.
    Packed masks beyond this budget are stored on CPU.
    """

    max_iterations: int = 75
    tolerance: float = 1e-7
    relaxation: float = 1.0

    n_subsets: int = 15
    subset_mode: Literal["interleaved", "contiguous"] = "interleaved"

    adaptive_subset_size: bool = False
    target_subset_size: int = 36

    relaxation_decay: float = 0.999
    relaxation_min: float = 0.5

    shuffle_subsets: bool = True
    shuffle_seed: int | None = 1
    sensitivity_cache_bytes: int = 128 * 1024**2
    nonnegative: bool = False
    activity_cache_bytes: int = 32 * 1024**2

    def __post_init__(self) -> None:
        for name in ("max_iterations", "n_subsets", "target_subset_size"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
            setattr(self, name, int(value))
        for name in ("tolerance", "relaxation", "relaxation_min"):
            value = getattr(self, name)
            if not _is_finite_real(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {value!r}.")
            setattr(self, name, float(value))
        if not isinstance(self.subset_mode, str) or self.subset_mode not in ("interleaved", "contiguous"):
            raise ValueError(f"subset_mode must be 'interleaved' or 'contiguous', got {self.subset_mode!r}.")
        if not _is_finite_real(self.relaxation_decay) or self.relaxation_decay <= 0:
            raise ValueError(
                f"relaxation_decay must be finite and positive, got {self.relaxation_decay!r}."
            )
        self.relaxation_decay = float(self.relaxation_decay)
        for name in ("adaptive_subset_size", "shuffle_subsets", "nonnegative"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")
        if self.shuffle_seed is not None:
            if not isinstance(self.shuffle_seed, Integral) or isinstance(self.shuffle_seed, bool):
                raise ValueError(f"shuffle_seed must be an integer or None, got {self.shuffle_seed!r}.")
            self.shuffle_seed = int(self.shuffle_seed)
        for name in ("sensitivity_cache_bytes", "activity_cache_bytes"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
            setattr(self, name, int(value))


def _is_finite_real(value: object) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


__all__ = [
    "ReconstructionConfig",
    "FBPConfig",
    "FDKConfig",
    "CGLSConfig",
    "OSSARTConfig",
]
