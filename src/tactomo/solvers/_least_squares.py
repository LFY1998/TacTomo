"""Public tensor-system adapter for weighted least squares."""

from __future__ import annotations

import torch

from ..core import BlockSource, TensorLinearSystem, TensorType
from ..core._cgls import CGLSInfo, align_weights, check_options, checked_operator, solve_cgls


def cgls(
    system: TensorLinearSystem,
    measurements: TensorType | BlockSource,
    *,
    weights: TensorType | BlockSource | None = None,
    max_iterations: int = 20,
    tolerance: float = 1e-5,
    regularization: float = 0.0,
    checkpoint_interval: int | None = None,
    return_info: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, CGLSInfo]:
    """Minimize ``sum(weights * |A x - y|²) + regularization * sum(|x|²)``.

    Use a real or complex linear system with Torch output. Fixed nonnegative
    weights broadcast to the measurement layout. Zero weights exclude missing
    values, including NaNs. The system's leading axes are solved independently
    from zero. Converged images are frozen when the relative normal residual
    reaches the tolerance, with a floor of eight machine epsilons.

    For fixed BlockSource measurements on a partitioned system, conjugate
    gradients run in image space with a fresh final normal residual check.

    The result follows the device of tensor measurements or the system device
    for NumPy inputs. Enable differentiable execution for gradients through the
    realized iterations. During eager training, checkpoint_interval recomputes
    blocks of iterations in backward. Set return_info to get (image, CGLSInfo).
    """
    if not isinstance(system, TensorLinearSystem):
        raise TypeError("cgls requires a TensorLinearSystem with a matched adjoint.")
    if system.execution.output != "torch":
        raise ValueError("cgls requires a system configured with output='torch'.")
    check_options(max_iterations, tolerance, regularization, checkpoint_interval, return_info)

    batch_ndim = len(system.measurement_spec.batch_axes)
    if isinstance(measurements, BlockSource):
        from ._normal_cg import normal_cg, streamed_terms

        normal, rhs, _ = streamed_terms(system, measurements, weights)
        image, info = normal_cg(normal, rhs, regularization, batch_ndim, max_iterations,
                                tolerance, strict=False)
        return (image, info) if return_info else image
    if isinstance(weights, BlockSource):
        raise TypeError("BlockSource weights require BlockSource measurements.")
    measured, output_device = system.prepare_input(measurements, measurement=True)
    shape = system.image_spec.full_shape(measured.shape[:batch_ndim])
    weight = align_weights(weights, measured.shape) if weights is not None else None
    # Keep Krylov arithmetic at the operator's calibration precision, including
    # when a larger network has enabled automatic mixed precision.
    with torch.autocast(device_type=measured.device.type, enabled=False), torch.set_grad_enabled(
        torch.is_grad_enabled() and system.execution.differentiable
    ):
        result = solve_cgls(
            checked_operator(system, "simulate", measured.shape),
            checked_operator(system.adjoint, "adjoint", shape),
            measured, batch_ndim=batch_ndim, image_shape=system.image_shape,
            weight=weight, max_iterations=int(max_iterations), tolerance=float(tolerance),
            regularization=float(regularization), checkpoint_interval=checkpoint_interval, return_info=return_info,
        )
    if not return_info:
        return result.to(output_device)
    image, info = result
    return image.to(output_device), CGLSInfo(*(field.to(output_device) for field in info))
