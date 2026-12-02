"""Ordered subsets algebraic reconstruction with the matched Joseph operators."""

from __future__ import annotations

import math
import random

import torch

from tactomo.core import TensorType

from ..components.projectors import ProjectionOperator
from ..config import OSSARTConfig
from ..geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from ..types import ReconstructionMethod
from .base import ReconstructionAlgorithm


class IterativeReconstruction(ReconstructionAlgorithm):
    """Common interface for iterative reconstruction."""

    def __init__(
        self, projector: ProjectionOperator, max_iterations: int = 50, tolerance: float = 1e-7
    ):
        super().__init__(projector)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.convergence_history: list[float] = []


class SARTReconstructor(IterativeReconstruction):
    """OS-SART with row normalization A(1) and column normalization Aᵀ(1)."""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(projector, config.max_iterations, config.tolerance)
        self.validate_compatibility(ReconstructionMethod.SART)
        self.config = config

    def _build_subset_indices(self, device: torch.device, n_angles: int) -> list[torch.Tensor]:
        n_subsets = min(self.config.n_subsets, n_angles)
        if self.config.adaptive_subset_size:
            n_subsets = min(n_subsets, math.ceil(n_angles / self.config.target_subset_size))
        if self.config.subset_mode == "interleaved":
            return [torch.arange(start, n_angles, n_subsets, device=device) for start in range(n_subsets)]
        return list(torch.arange(n_angles, device=device).tensor_split(n_subsets))

    @staticmethod
    def _inverse_weights(weights: torch.Tensor) -> torch.Tensor:
        # Pixels and rays with zero sensitivity must contribute zero.
        return weights.reciprocal_().nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """Reconstruct all batch items with the same subset sequence."""
        measured, layout = self.projector._prepare_sinogram_input(sinogram)
        if not measured.numel():
            self.convergence_history = []
            return self.projector._restore_output(self.projector._adjoint_norm(measured), layout)
        indices = self._build_subset_indices(measured.device, self.geometry.n_angles)
        reconstruction = measured.new_zeros((*measured.shape[:2], *self.projector.image_shape))

        # Keep preconditioners local to this call. Recompute column weights when
        # retaining a full sensitivity image per subset would exceed the budget.
        sensitivity_bytes = math.prod(self.projector.image_shape) * reconstruction.element_size()
        keep_sensitivities = sensitivity_bytes * len(indices) <= self.config.sensitivity_cache_bytes

        cos_angles, sin_angles = self.projector._angle_tensors()
        subset_angles = [
            (cos_angles.index_select(0, index), sin_angles.index_select(0, index))
            for index in indices
        ]
        with torch.no_grad():
            ones_image = measured.new_ones((1, 1, *self.projector.image_shape))
            row_weights = []
            column_weights = []
            for angles in subset_angles:
                ray_lengths = self.projector._project_norm(ones_image, angles)
                if keep_sensitivities:
                    sensitivity = self.projector._adjoint_norm(torch.ones_like(ray_lengths), angles)
                    column_weights.append(self._inverse_weights(sensitivity))
                row_weights.append(self._inverse_weights(ray_lengths))

        rng = random.Random(self.config.shuffle_seed)
        history: list[float] = []
        deferred_fidelity = []
        for iteration in range(self.max_iterations):
            relaxation = max(
                self.config.relaxation_min,
                self.config.relaxation * self.config.relaxation_decay**iteration,
            )
            order = list(range(len(indices)))
            if self.config.shuffle_subsets:
                rng.shuffle(order)

            for subset in order:
                angles = subset_angles[subset]
                inverse_rows = row_weights[subset]
                if keep_sensitivities:
                    inverse_columns = column_weights[subset]
                else:
                    with torch.no_grad():
                        sensitivity = self.projector._adjoint_norm(torch.ones_like(inverse_rows), angles)
                        inverse_columns = self._inverse_weights(sensitivity)

                predicted = self.projector._project_norm(reconstruction, angles)
                residual = measured.index_select(2, indices[subset]) - predicted
                correction = self.projector._adjoint_norm(residual * inverse_rows, angles)
                if reconstruction.requires_grad or correction.requires_grad:
                    reconstruction = reconstruction.add(correction * inverse_columns, alpha=relaxation)
                else:
                    reconstruction.add_(correction.mul_(inverse_columns), alpha=relaxation)
                if self.config.nonnegative:
                    reconstruction.clamp_min_(0.0)

            with torch.no_grad():
                difference = self.projector._project_norm(reconstruction) - measured
                fidelity = difference.square_().mean()

            if self.tolerance == 0:
                deferred_fidelity.append(fidelity)
                continue
            error = fidelity.item()
            if not math.isfinite(error):
                raise RuntimeError(f"OS-SART produced a non-finite residual at iteration {iteration + 1}.")
            history.append(error)
            if len(history) > 1 and abs(history[-2] - error) < self.tolerance:
                break

        if deferred_fidelity:
            history = torch.stack(deferred_fidelity).tolist()
            if not all(map(math.isfinite, history)):
                raise RuntimeError("OS-SART produced a non-finite residual.")

        self.convergence_history = history
        return self.projector._restore_output(reconstruction, layout)


class ParallelBeamSARTReconstructor(SARTReconstructor):
    """OS-SART for parallel-beam projection."""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        if not isinstance(projector.geometry, ParallelBeamGeometry):
            raise TypeError("ParallelBeamSARTReconstructor expects parallel-beam geometry.")
        super().__init__(projector, config)


class FanBeamSARTReconstructor(SARTReconstructor):
    """OS-SART for fan-beam projection."""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        if not isinstance(projector.geometry, FanBeamGeometry):
            raise TypeError("FanBeamSARTReconstructor expects fan-beam geometry.")
        super().__init__(projector, config)


class ConeBeamSARTReconstructor(SARTReconstructor):
    """OS-SART for cone-beam projection."""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        if not isinstance(projector.geometry, ConeBeamGeometry):
            raise TypeError("ConeBeamSARTReconstructor expects cone-beam geometry.")
        super().__init__(projector, config)
