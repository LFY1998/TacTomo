"""Modality-independent plots of explicitly selected image arrays."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from ..core.types import TensorType

if TYPE_CHECKING:
    from matplotlib.figure import Figure


DisplayComponent = Literal["magnitude", "phase", "log_magnitude", "real", "imag"]
Origin = Literal["upper", "lower"]


def _validate_array(image: TensorType, *, name: str) -> None:
    if not isinstance(image, (np.ndarray, torch.Tensor)):
        raise TypeError(f"{name} must be a NumPy array or PyTorch tensor.")
    if isinstance(image, torch.Tensor) and (
        image.layout != torch.strided or image.is_nested or image.is_quantized
    ):
        raise TypeError(f"{name} must be a dense, unquantized array.")


def _image_array(image: TensorType) -> np.ndarray:
    _validate_array(image, name="Image")
    if image.ndim != 2 or any(size == 0 for size in image.shape):
        raise ValueError(f"Expected a nonempty 2D image, got {tuple(image.shape)}. Select batch and channel explicitly.")
    if isinstance(image, torch.Tensor):
        image = image.detach().resolve_conj().resolve_neg()
        if image.is_floating_point() and image.dtype not in (torch.float16, torch.float32, torch.float64):
            image = image.float()
        if image.is_complex() and image.dtype not in (torch.complex64, torch.complex128):
            image = image.to(torch.complex64)
        image = image.cpu().numpy()
    if image.dtype.kind in "bui" or (image.dtype.kind == "f" and image.dtype.itemsize > 8):
        return image.astype(np.float64)
    if image.dtype.kind not in "fc":
        raise TypeError("Images must contain real or complex numeric values.")
    return image


def _display_array(image: np.ndarray, component: DisplayComponent | None) -> np.ndarray:
    if component is None:
        if np.iscomplexobj(image):
            raise ValueError("Complex images require an explicit display component.")
        return image
    if component == "magnitude":
        return np.abs(image)
    if component == "phase":
        return np.angle(image)
    if component == "log_magnitude":
        return np.log1p(np.abs(image))
    if component == "real":
        return image.real
    if component == "imag":
        return image.imag
    raise ValueError(f"Unknown display component {component!r}.")


def _limits(images: Sequence[np.ndarray]) -> tuple[float, float]:
    minimum, maximum = math.inf, -math.inf
    for image in images:
        finite = np.isfinite(image)
        minimum = min(minimum, float(np.min(image, where=finite, initial=math.inf)))
        maximum = max(maximum, float(np.max(image, where=finite, initial=-math.inf)))
    if not math.isfinite(minimum):
        raise ValueError("Provide value_range to display images with no finite values.")
    return minimum, maximum


def _display_limits(images, component, value_range):
    if value_range is not None:
        try:
            minimum, maximum = map(float, value_range)
        except (TypeError, ValueError) as exc:
            raise ValueError("value_range must contain two finite, increasing limits.") from exc
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum >= maximum:
            raise ValueError("value_range must contain two finite, increasing limits.")
        return minimum, maximum
    if component == "phase":
        return -math.pi, math.pi
    minimum, maximum = _limits(images)
    if minimum == maximum:
        pad = max(1.0, abs(minimum)) * 1e-6
        bound = float(np.finfo(np.float64).max)
        return max(-bound, minimum - pad), min(bound, maximum + pad)
    return minimum, maximum


def _draw(
    images, titles, limits, cmap, *, colorbar, figsize, origin, error=None
) -> Figure:
    try:
        from matplotlib import pyplot as plt
        from matplotlib.colors import Normalize
    except ImportError as exc:
        raise ImportError("Plotting requires Matplotlib. Install it with pip install 'tactomo[viz]'.") from exc

    columns = len(images) + int(error is not None)
    if figsize is None:
        figsize = (4 * columns, 4)
    figure, grid = plt.subplots(1, columns, figsize=figsize, squeeze=False, layout="constrained")
    axes = grid[0]
    common = Normalize(*limits)
    for axis, image, title in zip(axes, images, titles):
        axis.imshow(image, cmap=cmap, norm=common, origin=origin, interpolation="nearest")
        if title is not None:
            axis.set_title(title)
        axis.set_axis_off()
    if colorbar:
        figure.colorbar(axes[0].images[0], ax=axes[:len(images)].tolist(), shrink=0.8)
    if error is not None:
        values, upper = error
        artist = axes[-1].imshow(
            values, cmap="magma", vmin=0.0, vmax=upper, origin=origin, interpolation="nearest"
        )
        axes[-1].set_title("Absolute error")
        axes[-1].set_axis_off()
        if colorbar:
            figure.colorbar(artist, ax=axes[-1], shrink=0.8)
    return figure


def plot_images(
    images: TensorType | Sequence[TensorType],
    *,
    titles: Sequence[str] | None = None,
    component: DisplayComponent | None = None,
    value_range: tuple[float, float] | None = None,
    cmap: str | None = None,
    colorbar: bool = True,
    figsize: tuple[float, float] | None = None,
    origin: Origin = "upper",
) -> Figure:
    """Show 2D images side by side with one value scale and return the figure.

    Complex images require a component. Phase is in radians and
    `log_magnitude` displays `log1p(abs(image))`.
    """
    source = (images,) if isinstance(images, (np.ndarray, torch.Tensor)) else tuple(images)
    if not source:
        raise ValueError("Provide at least one image.")
    displayed = [_display_array(_image_array(image), component) for image in source]
    labels = tuple(titles) if titles is not None else (None,) * len(displayed)
    if len(labels) != len(displayed):
        raise ValueError("Provide one title per image.")
    return _draw(
        displayed, labels, _display_limits(displayed, component, value_range),
        cmap or ("twilight" if component == "phase" else "gray"),
        colorbar=colorbar, figsize=figsize, origin=origin,
    )


def plot_slices(
    volume: TensorType,
    *,
    axes: Sequence[int] = (0, 1, 2),
    indices: Sequence[int] | None = None,
    component: DisplayComponent | None = None,
    value_range: tuple[float, float] | None = None,
    cmap: str | None = None,
    colorbar: bool = True,
    figsize: tuple[float, float] | None = None,
    origin: Origin = "upper",
) -> Figure:
    """Show explicitly selected slices of a 3D volume with one value scale."""
    _validate_array(volume, name="Volume")
    if isinstance(volume, torch.Tensor) and (volume.layout != torch.strided or volume.is_nested):
        raise TypeError("Volumes must be dense strided tensors.")
    if volume.ndim != 3 or any(size == 0 for size in volume.shape):
        raise ValueError(f"Expected a nonempty 3D volume, got {tuple(volume.shape)}.")
    axes = tuple(map(operator.index, axes))
    if not axes or any(axis not in (0, 1, 2) for axis in axes):
        raise ValueError("Select one or more axes from 0, 1, and 2.")
    indices = (
        tuple(volume.shape[axis] // 2 for axis in axes)
        if indices is None else tuple(map(operator.index, indices))
    )
    if len(indices) != len(axes):
        raise ValueError("Provide one slice index per axis.")

    images, titles = [], []
    for axis, index in zip(axes, indices):
        size = volume.shape[axis]
        if not -size <= index < size:
            raise IndexError(f"Slice index {index} is outside axis {axis} of size {size}.")
        index %= size
        selection = [slice(None)] * 3
        selection[axis] = index
        images.append(volume[tuple(selection)])
        titles.append(f"Axis {axis}, index {index}")
    return plot_images(
        images, titles=titles, component=component, value_range=value_range, cmap=cmap,
        colorbar=colorbar, figsize=figsize, origin=origin,
    )


def plot_comparison(
    reference: TensorType,
    estimate: TensorType,
    *,
    component: DisplayComponent | None = None,
    value_range: tuple[float, float] | None = None,
    cmap: str | None = None,
    colorbar: bool = True,
    figsize: tuple[float, float] | None = None,
    origin: Origin = "upper",
) -> Figure:
    """Plot two images on a shared scale and their original-value absolute error."""
    reference_array, estimate_array = _image_array(reference), _image_array(estimate)
    if reference_array.shape != estimate_array.shape:
        raise ValueError("Reference and estimate must have the same shape.")
    displayed = [_display_array(image, component) for image in (reference_array, estimate_array)]
    error_dtype = np.result_type(reference_array.dtype, estimate_array.dtype, np.float64)
    error = np.abs(np.subtract(estimate_array, reference_array, dtype=error_dtype))
    _, upper = _limits((error,))
    return _draw(
        displayed, ("Reference", "Estimate"), _display_limits(displayed, component, value_range),
        cmap or ("twilight" if component == "phase" else "gray"),
        colorbar=colorbar, figsize=figsize, origin=origin, error=(error, upper if upper > 0 else 1.0),
    )
