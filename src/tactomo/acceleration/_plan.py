"""Prepare a fixed acquisition without modifying the caller's module."""

from __future__ import annotations

from copy import deepcopy
from typing import Literal

import torch

from ..core import TensorLinearSystem, TensorType
from ..core._linear import MatchedLinearTransform
from ._graph import CaptureUnavailable, GraphPair


def _fallback_reason(system):
    if system.device.type != "cuda":
        return "CUDA graphs require a CUDA system."
    if torch.are_deterministic_algorithms_enabled():
        return "Use eager execution to enforce deterministic algorithms on each call."
    for module in system.modules():
        if isinstance(module, TensorLinearSystem) and not type(module).__dict__.get("supports_cuda_graph", False):
            return f"{type(module).__name__} has not opted into CUDA graph capture."
    return None


def _check_system(system):
    if not isinstance(system, TensorLinearSystem) or isinstance(system, PreparedSystem):
        raise TypeError("prepare requires an unprepared TensorLinearSystem.")
    if system.execution.output != "torch":
        raise ValueError("Prepared systems require output='torch'.")
    if any(t.requires_grad for t in system.parameters()) or any(t.requires_grad for t in system.buffers()):
        raise ValueError("Only fixed operators can be prepared. Keep trainable parameters outside the plan.")
    for module in system.modules():
        if isinstance(module, PreparedSystem):
            raise TypeError("Compose the original systems before preparing them.")
        if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
            raise ValueError("Attach module hooks to the prepared system after preparation.")


class _Runtime:
    """Keep device-specific resources out of nn.Module state dictionaries."""

    def __init__(self, snapshot, graphs):
        self.model = snapshot
        self.graphs = graphs

    def close(self):
        if self.graphs is not None:
            self.graphs.close()
        self.model = None


class PreparedSystem(TensorLinearSystem):
    """A device-bound snapshot returned by prepare. Use close() or a with block."""

    def __init__(self, snapshot, batch_shape, dtype, graphs, reason):
        super().__init__()
        self._runtime = _Runtime(snapshot, graphs)
        self.layout = snapshot.layout
        self.measurement_layout = snapshot.measurement_layout
        self.image_shape = snapshot.image_shape
        self.measurement_shape = snapshot.measurement_shape
        self.is_complex = snapshot.is_complex
        self.device = snapshot.device if graphs is None else graphs.device
        self.execution = snapshot.execution
        self._fixed_dtype = dtype
        self._batch_shape = batch_shape
        self.backend = "cuda_graph" if graphs is not None else "eager"
        self.reason = reason

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self._batch_shape

    @property
    def dtype(self) -> torch.dtype:
        return self._fixed_dtype

    @property
    def closed(self) -> bool:
        return self._runtime.model is None

    def extra_repr(self) -> str:
        return (
            f"backend={self.backend}, device={self.device}, dtype={self.dtype}, "
            f"batch_shape={self.batch_shape}, closed={self.closed}"
        )

    def _run(self, data, transpose):
        model = self._runtime.model
        if model is None:
            raise RuntimeError("The execution plan is closed.")
        tensor, target = self.prepare_input(data, measurement=transpose)
        if tensor.shape[:len(self.batch_shape)] != self.batch_shape:
            raise ValueError(f"Plan requires batch_shape={self.batch_shape}, got shape {tuple(tensor.shape)}.")
        graphs = self._runtime.graphs
        if graphs is None:
            with torch.autocast(self.device.type, enabled=False):
                result = model.adjoint(tensor) if transpose else model(tensor)
        elif torch.compiler.is_compiling():
            raise RuntimeError("Use the source system inside torch.compile or call this plan from eager code.")
        elif not torch.is_inference_mode_enabled():
            result = MatchedLinearTransform.apply(tensor, graphs, transpose)
        else:
            result = graphs.evaluate(tensor, transpose)
        return result.to(target)

    def simulate(self, image: TensorType) -> torch.Tensor:
        return self._run(image, False)

    def adjoint(self, measurements: TensorType) -> torch.Tensor:
        return self._run(measurements, True)

    def close(self):
        """Release the snapshot and captured buffers after finishing backward."""
        self._runtime.close()

    def __enter__(self):
        if self.closed:
            raise RuntimeError("The execution plan is closed.")
        return self

    def __exit__(self, *exc):
        self.close()

    def _apply(self, fn, recurse=True):
        raise RuntimeError("Move the source system and prepare a new device-bound execution plan.")

    def __getstate__(self):
        raise TypeError("Execution plans are process-local. Save the source system and prepare it again.")


@torch.inference_mode(False)
@torch.no_grad()
def prepare(
    system: TensorLinearSystem,
    *,
    batch_shape: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    backend: Literal["auto", "cuda_graph", "eager"] = "auto",
) -> PreparedSystem:
    """Snapshot a fixed linear system and prepare its forward and adjoint.

    One sample per independent batch axis is the default. The system chooses
    its native precision for float32 inputs unless dtype is specified.
    Auto uses CUDA graphs for supported systems and eager execution otherwise.
    Inspect plan.backend and plan.reason. A plan owns its resources until
    close() and should outlive all backward passes that use it.
    """
    return PreparedSystem(*_prepare_runtime(system, batch_shape, dtype, backend, GraphPair))


def _prepare_runtime(system, batch_shape, dtype, backend, capture, *, initialize=None):
    _check_system(system)
    if not isinstance(backend, str) or backend not in ("auto", "cuda_graph", "eager"):
        raise ValueError("backend must be 'auto', 'cuda_graph' or 'eager'.")
    if batch_shape is None:
        batch_shape = (1,) * len(system.image_spec.batch_axes)
    image = system.image_spec.full_shape(batch_shape)
    batch_shape = image[:len(system.image_spec.batch_axes)]
    measurement = system.measurement_spec.full_shape(batch_shape)
    if any(size == 0 for size in batch_shape):
        raise ValueError("Prepared batch dimensions must be positive.")
    allowed = (torch.float32, torch.float64, torch.complex64, torch.complex128)
    if dtype is not None and (not isinstance(dtype, torch.dtype) or dtype not in allowed):
        raise ValueError("dtype must be float32, float64, complex64 or complex128.")
    dtype = system.compute_dtype(torch.float32 if dtype is None else dtype)
    reason = _fallback_reason(system) if backend != "eager" else "Eager execution requested."
    if backend == "cuda_graph" and reason:
        raise ValueError(reason)
    if system.device.type == "cuda":
        with torch.cuda.device(system.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare outside CUDA graph capture.")
    snapshot = deepcopy(system)
    if initialize is not None:
        initialize(snapshot, measurement)
    graphs = None
    if reason is None:
        try:
            graphs = capture(snapshot, image, measurement, dtype)
        except torch.cuda.OutOfMemoryError:
            if backend == "cuda_graph":
                raise
            reason = "Insufficient memory for CUDA graph buffers."
        except CaptureUnavailable as exc:
            if backend == "cuda_graph":
                raise
            reason = f"CUDA graph capture unavailable: {exc}"
    return snapshot, batch_shape, dtype, graphs, reason
