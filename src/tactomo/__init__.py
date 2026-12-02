"""PyTorch imaging simulation framework with independent modality packages."""

from importlib.metadata import PackageNotFoundError, version

from .core import ExecutionConfig, ImagingSystem, LinearImagingSystem, OutputFormat, TensorType

try:
    __version__ = version("tactomo")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = ["__version__", "ExecutionConfig", "ImagingSystem", "LinearImagingSystem", "OutputFormat", "TensorType"]
