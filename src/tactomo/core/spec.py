"""Explicit layouts for tensors consisting of independent samples."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

from .types import TensorType


def _sizes(values, name, minimum):
    try:
        shape = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a sequence of integers.") from exc
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < minimum for n in shape):
        raise ValueError(f"{name} requires integer sizes >= {minimum}.")
    return tuple(map(int, shape))


def validate_layout(data, layout, shape, name):
    """Check declared dimensions without constructing objects in compiled paths."""
    if data.ndim != len(layout) or tuple(data.shape[-len(shape):]) != shape:
        raise ValueError(
            f"{name} in {layout} layout requires trailing shape {shape}, got {tuple(data.shape)}."
        )
    return tuple(data.shape[:-len(shape)])


@dataclass(frozen=True)
class TensorSpec:
    """A named layout, fixed dimensions per sample, and real or complex scalar field.

    For example, TensorSpec("BCKN", (8, 512), is_complex=True) describes
    independent (B,C) samples with eight coils and 512 measurements per coil.
    """

    layout: str
    shape: tuple[int, ...]
    is_complex: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.layout, str) or not self.layout.isascii() or not self.layout.isalpha():
            raise ValueError("layout must name each axis with an ASCII letter.")
        if len(set(self.layout)) != len(self.layout):
            raise ValueError("layout must use distinct axis names.")
        shape = _sizes(self.shape, "shape", 1)
        if not 1 <= len(shape) <= len(self.layout):
            raise ValueError("shape must describe one or more trailing layout axes.")
        if not isinstance(self.is_complex, bool):
            raise TypeError("is_complex must be a bool.")
        # Slicing also canonicalizes str-backed enums used by modality APIs.
        object.__setattr__(self, "layout", self.layout[:])
        object.__setattr__(self, "shape", shape)

    @property
    def batch_axes(self) -> str:
        """Leading axes over which the same operator acts independently."""
        return self.layout[:-len(self.shape)]

    @property
    def sample_axes(self) -> str:
        """Axes of one input or output of the operator."""
        return self.layout[-len(self.shape):]

    def full_shape(self, batch_shape: tuple[int, ...] = ()) -> tuple[int, ...]:
        """Expand a declared batch shape to a complete tensor shape."""
        batch_shape = _sizes(batch_shape, "batch_shape", 0)
        if len(batch_shape) != len(self.batch_axes):
            raise ValueError(f"batch_shape must specify {len(self.batch_axes)} sizes for {self.layout} layout.")
        return batch_shape + self.shape

    def validate_shape(self, tensor: TensorType, *, name: str = "Tensor") -> tuple[int, ...]:
        """Check rank and fixed sizes and return the actual leading sizes."""
        return validate_layout(tensor, self.layout, self.shape, name)
