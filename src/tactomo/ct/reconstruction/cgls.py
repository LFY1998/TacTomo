"""Weighted conjugate-gradient least squares for CT."""

from __future__ import annotations

from tactomo.core import TensorType
from tactomo.core._cgls import align_weights, solve_cgls

from ..components.projectors import ProjectionOperator
from ..config import CGLSConfig
from ..types import ReconstructionMethod
from .base import ReconstructionAlgorithm


class CGLSReconstructor(ReconstructionAlgorithm):
    """Weighted least-squares reconstruction with the discrete projector and adjoint."""

    def __init__(self, projector: ProjectionOperator, config: CGLSConfig):
        super().__init__(projector)
        self.validate_compatibility(ReconstructionMethod.CGLS)
        self.config = config

    def forward(self, sinogram: TensorType, *, weights: TensorType | None = None) -> TensorType:
        return self.reconstruct(sinogram, weights=weights)

    def reconstruct(self, sinogram: TensorType, *, weights: TensorType | None = None) -> TensorType:
        """Solve ``sum(weights * (A x - y)**2) + regularization * sum(x**2)``.

        The default uses unit weights. Fixed nonnegative weights broadcast
        against the declared projection layout. Zero weights exclude their
        observations, including nonfinite values. The data gradient follows
        the realized CGLS iterations.
        """
        measured, layout = self.projector._prepare_sinogram_input(sinogram)
        weight = None
        if weights is not None:
            # CT kernels always receive BC axes. Match user weights before
            # inserting singleton axes for unbatched or channel-free inputs.
            leading = len(self.projector.layout.leading_axes)
            shape = measured.shape[:leading] + measured.shape[2:]
            weight = align_weights(weights, shape)
            for _ in range(2 - leading):
                weight = weight.unsqueeze(leading)
        result = solve_cgls(
            self.projector._project_norm, self.projector._adjoint_norm, measured,
            batch_ndim=2, image_shape=self.projector.image_shape, weight=weight,
            max_iterations=self.config.max_iterations, tolerance=self.config.tolerance,
            regularization=self.config.regularization, checkpoint_interval=self.config.checkpoint_interval,
        )
        return self.projector._restore_output(result, layout)
