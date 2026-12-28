"""Sequential linear maps in acquisition order."""

from __future__ import annotations

import torch
from torch import nn

from ..core import ExecutionConfig, TensorLinearSystem, TensorType


def _require_system(system: TensorLinearSystem) -> None:
    if not isinstance(system, TensorLinearSystem):
        raise TypeError("Expected a TensorLinearSystem with a matched adjoint.")
    if system.execution.output != "torch":
        raise ValueError("Composition requires ExecutionConfig(output='torch').")


def _device(system: TensorLinearSystem) -> torch.device:
    # A custom system may declare 'cuda' while its buffers are on 'cuda:0'.
    # Resolve the current index on every call because users may switch GPUs.
    device = system.device
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


class _Composition(TensorLinearSystem):
    supports_cuda_graph = True

    def __init__(self, stages):
        super().__init__()
        self.stages = nn.ModuleList(stages)
        self.layout = stages[0].layout
        self.image_shape = stages[0].image_shape
        self.measurement_layout = stages[-1].measurement_layout
        self.measurement_shape = stages[-1].measurement_shape
        self.is_complex = stages[0].is_complex

    @property
    def source(self) -> TensorLinearSystem:
        """The first system whose untransformed measurements are accepted."""
        first = self.stages[0]
        return first.source if isinstance(first, _Composition) else first

    def _components(self):
        # Keep nested modules intact for forward hooks. Only flatten the
        # metadata traversal, without registering any module a second time.
        components = []
        for stage in self.stages:
            components.extend(stage._components() if isinstance(stage, _Composition) else (stage,))
        return components

    @property
    def device(self) -> torch.device:
        return _device(self.source)

    @property
    def execution(self) -> ExecutionConfig:
        return self.source.execution

    def compute_dtype(self, input_dtype: torch.dtype) -> torch.dtype:
        # A double-precision calibration at a later stage must also affect
        # the input to the earlier stages, in both application directions.
        dtype = input_dtype
        components = self._components()
        for stage in components:
            dtype = stage.compute_dtype(dtype)
        if any(stage.compute_dtype(dtype) != dtype for stage in components):
            raise ValueError("The stages cannot share a common compute dtype.")
        return dtype

    def _prepare(self, data, *, measurement=False, acquired=False):
        device = self.device
        if any(_device(stage) != device for stage in self._components()):
            raise ValueError("All stages must be on the same device. Move the entire composition together.")
        # Transfer at the outer boundary only, including when the caller
        # passes a host tensor to a sequence of CUDA operators.
        if acquired:
            values, target = self.source.prepare_input(data, measurement=True)
            return values.to(dtype=self.compute_dtype(values.dtype)), target
        return self.prepare_input(data, measurement=measurement)

    def _apply_pair(self, values, *, transpose):
        first, second = self.stages[0], self.stages[1]
        selected = getattr(second, "_apply_to_source", None)
        # A source may be able to evaluate the requested measurements only.
        # Preserve registered module hooks by retaining the usual call path.
        if selected is not None and not isinstance(first, _Composition) and not any(
            stage._forward_hooks or stage._forward_pre_hooks or stage._backward_hooks or stage._backward_pre_hooks
            for parent in (first, second) for stage in parent.modules()
        ):
            result = selected(first, values, transpose=transpose)
            if result is not None:
                return result
        return first.adjoint(second.adjoint(values)) if transpose else second(first(values))

    def simulate(self, image: TensorType) -> torch.Tensor:
        values, device = self._prepare(image)
        values = self._apply_pair(values, transpose=False)
        for index in range(2, len(self.stages)):
            values = self.stages[index](values)
        return values.to(device)

    def adjoint(self, measurements: TensorType) -> torch.Tensor:
        values, device = self._prepare(measurements, measurement=True)
        for index in range(len(self.stages) - 1, 1, -1):
            values = self.stages[index].adjoint(values)
        return self._apply_pair(values, transpose=True).to(device)

    def transform_measurements(self, measurements: TensorType) -> torch.Tensor:
        """Apply every stage after the first to a measured acquisition.

        Takes the original measurements of ``source``, even for nested
        compositions. This pairs observations with the composed prediction.
        """
        values, device = self._prepare(measurements, acquired=True)
        return self._after_source(values).to(device)

    def _after_source(self, values):
        first = self.stages[0]
        if isinstance(first, _Composition):
            values = first._after_source(values)
        for index in range(1, len(self.stages)):
            values = self.stages[index](values)
        return values


def compose(
    first: TensorLinearSystem, second: TensorLinearSystem, *others: TensorLinearSystem,
) -> _Composition:
    """Apply systems in call order, with their adjoints in reverse order.

    For example, ``compose(a, b)(x)`` computes ``b(a(x))``. The complete
    measurement specification of each stage must match the next image
    specification. All stages must use Torch output, one device and one
    gradient policy. Nested chains are registered as children by reference
    so their forward hooks still run. Use the result's
    ``transform_measurements`` to apply everything after the original source
    to measured data.
    """
    stages = (first, second, *others)
    for stage in stages:
        _require_system(stage)
        if _device(stage) != _device(first):
            raise ValueError("All stages must be on the same device.")
        if stage.execution.differentiable != first.execution.differentiable:
            raise ValueError("All stages must use the same differentiable setting.")
    for index, (left, right) in enumerate(zip(stages, stages[1:])):
        if left.measurement_spec != right.image_spec:
            raise ValueError(
                f"Incompatible stages {index} and {index + 1}. "
                f"Measurements {left.measurement_spec} do not match input {right.image_spec}."
            )
    return _Composition(stages)
