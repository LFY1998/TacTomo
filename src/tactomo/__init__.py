"""PyTorch imaging simulation framework with independent modality packages."""

from importlib.metadata import PackageNotFoundError, version

from .core import (
    BlockSource, ExecutionConfig, ImagingSystem, LinearImagingSystem, OutputFormat, TensorLinearSystem, TensorSpec, TensorType,
)

try:
    __version__ = version("tactomo")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "BlockSource",
    "__version__", "ExecutionConfig", "ImagingSystem", "LinearImagingSystem", "TensorLinearSystem",
    "OutputFormat", "TensorSpec", "TensorType",
]
