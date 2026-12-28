"""Reusable whole-solve execution for repeated fixed-geometry CGLS."""

from __future__ import annotations

from typing import Literal

import torch

from ..core import TensorLinearSystem, TensorType
from ..core._cgls import align_weights, check_measurements, check_options, check_result, checked_operator, solve_cgls
from ..core.tensors import as_tensor, prepare_tensor
from ._graph import GraphSet
from ._plan import _prepare_runtime, _Runtime


class _SolveGraph(GraphSet):
    """Read the device status while still owning the replay lock."""

    def __init__(self, model, image, measurement, dtype, options):
        self._checks = []
        self._options = options

        def solve(data):
            self._checks.clear()
            return _solve(model, data, image, options, self._checks)

        super().__init__(model, ((solve, measurement, image),), dtype)

    def _run(self, graph, data):
        result = graph.run(data)
        valid, rebalance, finite = self._checks[0].tolist()
        check_measurements(valid)
        if rebalance:
            return _solve(self._model, data, graph.result.shape, self._options)
        check_result(finite)
        return result

    def close(self):
        super().close()
        self._options = None
        self._checks.clear()


def _solve(model, data, shape, options, checks=None):
    return solve_cgls(
        checked_operator(model, "simulate", data.shape),
        checked_operator(model.adjoint, "adjoint", shape),
        data, batch_ndim=len(model.measurement_spec.batch_axes), image_shape=model.image_shape,
        replay_checks=checks, **options,
    )


class PreparedCGLS:
    """A fixed CGLS solve. Differentiable calls use the eager recurrence."""

    def __init__(self, snapshot, batch_shape, dtype, graphs, reason, options):
        self._runtime = _Runtime(snapshot, graphs)
        self.batch_shape, self.dtype = batch_shape, dtype
        self.backend = "cuda_graph" if graphs is not None else "eager"
        self.reason = reason
        self.device = snapshot.device if graphs is None else graphs.device
        self._options = options
        self._shape = snapshot.image_spec.full_shape(batch_shape)

    @property
    def closed(self):
        return self._runtime.model is None

    def __call__(self, measurements: TensorType) -> torch.Tensor:
        model = self._runtime.model
        if model is None:
            raise RuntimeError("The execution plan is closed.")
        data = as_tensor(measurements)
        if data.layout != torch.strided or data.is_nested or data.is_quantized:
            raise TypeError("Measurements must be a dense, unquantized array.")
        if not model.is_complex and data.is_complex():
            raise TypeError("Measurements must be real-valued.")
        if model.measurement_spec.validate_shape(data, name="Measurements") != self.batch_shape:
            raise ValueError(f"Plan requires batch_shape={self.batch_shape}, got shape {tuple(data.shape)}.")
        target = data.device if isinstance(measurements, torch.Tensor) else self.device
        data = prepare_tensor(data, model.execution, device=self.device, dtype=self.dtype)
        graphs = self._runtime.graphs
        with torch.autocast(self.device.type, enabled=False):
            if (graphs is None or (torch.is_grad_enabled() and data.requires_grad)
                    or torch.autograd.forward_ad.unpack_dual(data).tangent is not None):
                result = _solve(model, data, self._shape, self._options)
            else:
                if torch.compiler.is_compiling():
                    raise RuntimeError("Call the prepared CGLS plan from eager code.")
                result = graphs.evaluate(data, False)
        return result.to(target)

    def close(self):
        self._runtime.close()
        self._options = None

    def __enter__(self):
        if self.closed:
            raise RuntimeError("The execution plan is closed.")
        return self

    def __exit__(self, *exc):
        self.close()

    def __getstate__(self):
        raise TypeError("Save the original system and recreate the solve plan.")


@torch.inference_mode(False)
@torch.no_grad()
def prepare_cgls(
    system: TensorLinearSystem, *,
    weights: TensorType | None = None,
    max_iterations: int = 20,
    tolerance: float = 1e-5,
    regularization: float = 0.0,
    checkpoint_interval: int | None = None,
    batch_shape: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    backend: Literal["auto", "cuda_graph", "eager"] = "auto",
) -> PreparedCGLS:
    """Snapshot a fixed acquisition, weights and iteration count for CGLS.

    CUDA graph inference replays all iterations, synchronizing once to check
    numerical validity. Extreme operator gains and gradient-enabled inputs
    take the ordinary solver path. For variable weights or diagnostics use
    tactomo.solvers.cgls directly.
    """
    check_options(max_iterations, tolerance, regularization, checkpoint_interval, False)
    options = dict(weight=None, max_iterations=int(max_iterations), tolerance=float(tolerance),
                   regularization=float(regularization), checkpoint_interval=checkpoint_interval)

    def initialize(model, measurement):
        if weights is None:
            return
        weight = align_weights(weights, measurement).to(device=model.device, copy=True)
        check = weight if weight.is_floating_point() else weight.to(torch.float64)
        if not bool((torch.isfinite(check) & (check >= 0)).all()):
            raise ValueError("weights must be finite and nonnegative.")
        options["weight"] = weight

    def capture(model, image, measurement, precision):
        return _SolveGraph(model, image, measurement, precision, options)

    runtime = _prepare_runtime(system, batch_shape, dtype, backend, capture, initialize=initialize)
    return PreparedCGLS(*runtime, options)
