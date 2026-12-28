"""Stream independent samples or directly selectable measurement rows."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

import torch

from ..core import BlockSource, TensorLinearSystem
from ..core._linear import MatchedLinearTransform
from ..core._partition import PartitionPlan, budget_bytes, plan_blocks, positive_size, resolve_devices, waves
from ..core.tensors import as_tensor
from ._data_loss import data_loss, prepare_terms
from ._reader import block_reader, region
from ._plan import _check_system


class PartitionedSystem(TensorLinearSystem):
    """Fixed device replicas, evaluated in acquisition order by partition()."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, system, axis, devices, chunk_size, workspace_bytes, prefetch=False):
        super().__init__()
        _check_system(system)
        if isinstance(system, PartitionedSystem):
            raise ValueError("Partition the original system only once.")
        spec = system.measurement_spec
        if not isinstance(axis, str) or len(axis) != 1 or axis not in spec.layout:
            raise ValueError(f"axis must be a letter from {spec.layout!r}.")
        self._batch = axis in spec.batch_axes
        if not self._batch and axis not in type(system).__dict__.get("partition_axes", ()):
            raise ValueError(f"{type(system).__name__} cannot directly partition axis {axis!r}.")
        if not isinstance(prefetch, bool):
            raise TypeError("prefetch must be a bool.")
        self.prefetch = prefetch
        self.axis = axis
        self._dim = spec.layout.index(axis)
        self.devices = resolve_devices(devices, system.device)
        self.chunk_size = None if chunk_size is None else positive_size(chunk_size, "chunk_size")
        self.workspace_bytes = None if workspace_bytes is None else positive_size(workspace_bytes, "workspace_bytes")
        self.layout, self.measurement_layout = system.layout, spec.layout
        self.image_shape, self.measurement_shape = system.image_shape, spec.shape
        self.is_complex = system.is_complex
        self.device = system.device
        self.execution = replace(system.execution, device=self.device)
        replicas = {}
        for device in self.devices:
            replica = deepcopy(system).to(device)
            if replica.device != device:
                raise ValueError("The system did not move to the requested partition device.")
            replicas[device] = replica
        # Device-bound snapshots are independent of subsequent calibration changes.
        self._replicas = replicas

    def compute_dtype(self, input_dtype):
        return self._replicas[self.devices[0]].compute_dtype(input_dtype)

    def plan(self, batch_shape=(), *, dtype=torch.float32) -> PartitionPlan:
        """Estimate per-device input and output transport for this call."""
        return self._plan(batch_shape, dtype, image_buffers=1, measurement_buffers=1)

    def _plan(self, batch_shape, dtype, *, image_buffers, measurement_buffers):
        image = self.image_spec.full_shape(batch_shape)
        measurement = self.measurement_spec.full_shape(batch_shape)
        size = measurement[self._dim]
        element = self.compute_dtype(dtype).itemsize
        per_item = measurement_buffers * element * math.prod(measurement[:self._dim] + measurement[self._dim + 1:])
        if self._batch:
            fixed = 0
            per_item += image_buffers * element * math.prod(image[:self._dim] + image[self._dim + 1:])
        else:
            fixed = image_buffers * element * math.prod(image)
        return plan_blocks(self.axis, size, self.devices, self.chunk_size,
                           budget_bytes(self.devices, self.workspace_bytes), fixed=fixed, per_item=max(1, per_item))

    def _input(self, data, transpose):
        value = as_tensor(data)
        spec = self.measurement_spec if transpose else self.image_spec
        spec.validate_shape(value)
        if value.layout != torch.strided or value.is_nested or value.is_quantized:
            raise TypeError("A partitioned system expects a dense strided tensor.")
        target = value.device if isinstance(data, torch.Tensor) else self.device
        if not self.execution.differentiable:
            value = value.detach()
        return value.to(dtype=self.compute_dtype(value.dtype)), target

    def _apply_block(self, model, source, part, transpose):
        if self._batch:
            return model.adjoint(source) if transpose else model(source)
        indices = torch.arange(part.start, part.stop, device=source.device)
        result = model._apply_selection(source, self.axis, indices, transpose=transpose)
        if result is None:
            raise RuntimeError("The system did not implement its declared direct partition axis.")
        return result

    def _blocks(self, value, transpose, *, plan=None, consume=None):
        batch = value.shape[:len(self.image_spec.batch_axes)]
        if plan is None:
            plan = self.plan(batch, dtype=value.dtype)
        images = {}

        def run(device, part):
            model = self._replicas[device]
            with torch.autocast(device.type, enabled=False):
                if self._batch or transpose:
                    source = region(value, self._dim, part).to(device=device, dtype=self.compute_dtype(value.dtype))
                else:
                    if device not in images:
                        images[device] = value.to(device)
                    source = images[device]
                block = self._apply_block(model, source, part, transpose)
                return block if consume is None else consume(model, part, block)

        if not isinstance(value, BlockSource):
            return waves(plan, run)

        def from_source():
            with block_reader(plan, ((value, self._dim),), prefetch=self.prefetch) as read:
                def apply(device, part):
                    data, = read(device, part)
                    source = data.to(device=device, dtype=self.compute_dtype(value.dtype))
                    with torch.autocast(device.type, enabled=False):
                        return self._apply_block(self._replicas[device], source, part, transpose)
                yield from waves(plan, apply)

        return from_source()

    def evaluate(self, value, transpose):
        source, spec = self.measurement_spec, self.image_spec
        if not transpose:
            source, spec = spec, source
        # MatchedLinearTransform.vmap prepends dimensions outside the
        # declared layout. Keep them independent of acquisition partitions.
        extra = value.ndim - len(source.layout)
        batch = value.shape[:extra + len(spec.batch_axes)]
        if extra:
            shape = (*batch, *spec.shape)
            if not value.numel():
                return value.new_empty(shape)
            blocks = [self.evaluate(item, transpose) for item in value.flatten(0, extra - 1)]
            return torch.stack(blocks).reshape(shape)
        reduce = transpose and not self._batch
        shape = spec.full_shape(batch)
        if isinstance(value, BlockSource):
            result = torch.zeros(shape, dtype=self.compute_dtype(value.dtype), device=self.device)
        else:
            result = value.new_zeros(shape) if reduce else value.new_empty(shape)
        if not value.numel():
            return result
        for part, block in self._blocks(value, transpose):
            if reduce:
                result.add_(block.to(result.device))
            else:
                result.narrow(self._dim, part.start, part.stop - part.start).copy_(block)
            del block
        return result

    def _apply_system(self, data, transpose):
        value, target = self._input(data, transpose)
        if torch.is_inference_mode_enabled():
            output = self.evaluate(value, transpose)
        else:
            output = MatchedLinearTransform.apply(value, self, transpose)
        return output.to(target)

    def simulate(self, image):
        return self._apply_system(image, False)

    def adjoint(self, measurements):
        if isinstance(measurements, BlockSource):
            self.measurement_spec.validate_shape(measurements, name="Measurements")
            with torch.no_grad():
                return self.evaluate(measurements, True)
        return self._apply_system(measurements, True)

    def _least_squares_terms(self, image, measurements, weights):
        normal, observed = prepare_terms(self, image, measurements, weights)
        with torch.no_grad():
            cache = normal.weight_cache(image)
            rhs = normal.run(image, observed, gradient=True, rhs=True, cache=cache)[1]
            if cache is not None:
                normal = replace(normal, weights=cache)

        def fidelity(x):
            return normal.run(x, observed, gradient=False, per_sample=True)[0]

        return normal, rhs, fidelity

    def data_loss(self, image, measurements, *, weights=None):
        """Return 0.5 * sum(weights * abs(A(image) - measurements)**2).

        Data and weights are fixed, optionally file-backed BlockSources. A
        zero weight excludes missing measurements. Autograd stores an image
        gradient instead of retaining predictions for every measurement.
        """
        value, target = self._input(image, False)
        return data_loss(self, value, measurements, weights).to(target)

    def iter_forward(self, image):
        """Yield (axis slice, measurements) without allocating an assembled output."""
        value, target = self._input(image, False)
        for part, block in self._blocks(value, False):
            yield part, block.to(target)
            del block

    def _apply(self, fn, recurse=True):
        raise RuntimeError("Recreate the partition to change its devices.")

    def __getstate__(self):
        raise TypeError("Save the original system and recreate its partition.")


def partition(system: TensorLinearSystem, *, axis: str, devices=None, chunk_size=None,
              workspace_bytes=None, prefetch: bool = False) -> PartitionedSystem:
    """Snapshot a fixed linear system for streamed or multi-GPU execution.

    Partition independent leading axes on any tensor system, or directly
    selectable acquisition axes (CT A, non-Cartesian MRI N). The optional
    workspace target covers block inputs and outputs, not internal kernels,
    calibration, caller storage or a final assembled tensor. With prefetch=True
    fixed BlockSource callbacks run one block ahead on a single reader thread.
    Use thread-safe readers and keep the data fixed throughout the operation.
    """
    return PartitionedSystem(system, axis, devices, chunk_size, workspace_bytes, prefetch)
