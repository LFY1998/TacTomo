"""Device selection and array handling policy shared by imaging systems."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .types import OutputFormat


@dataclass(frozen=True)
class ExecutionConfig:
    """Select a compute device, output format, and gradient policy.

    An unspecified device prefers available CUDA, then CPU, among the
    device types supported by the imaging system.
    """

    device: torch.device | str | None = None
    output: OutputFormat = "torch"
    differentiable: bool = False
    copy_input: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.output, str) or self.output not in ("torch", "numpy"):
            raise ValueError(f"output must be 'torch' or 'numpy', got {self.output!r}.")
        for name in ("differentiable", "copy_input"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")
        if self.differentiable and self.output == "numpy":
            raise ValueError("differentiable=True requires output='torch'.")
        if self.device is not None:
            object.__setattr__(self, "device", _normalize_device(self.device))

    def resolve_device(self, *, supported: tuple[str, ...] = ("cpu", "cuda")) -> torch.device:
        """Resolve the desired device against an implementation's device types."""
        if self.device is not None:
            device = torch.device(self.device)
            if device.type in supported:
                return device
            raise ValueError(f"{device} is unsupported by this imaging system. Choose from {', '.join(supported)}.")
        if "cuda" in supported and torch.cuda.is_available():
            return torch.device("cuda")
        if "cpu" in supported:
            return torch.device("cpu")
        raise ValueError(f"Choose an explicit device from the supported types: {', '.join(supported)}.")


def _normalize_device(value: torch.device | str) -> torch.device:
    if not isinstance(value, (str, torch.device)):
        raise TypeError("device must be a torch.device, a device string, or None.")
    try:
        device = torch.device(value)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid PyTorch device {value!r}.") from exc
    if isinstance(value, str) and ":" in value and int(value.rsplit(":", 1)[1]) != device.index:
        raise ValueError(f"Device index is out of range in {value!r}.")
    if device.index is not None and device.index < 0:
        raise ValueError(f"Device index is out of range in {value!r}.")
    return device
