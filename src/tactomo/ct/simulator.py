"""High-level projection, adjoint, and reconstruction interface."""

from __future__ import annotations

from dataclasses import replace

import torch

from tactomo.core import ExecutionConfig, TensorLinearSystem, TensorType

from .components.projectors import (
    ConeBeamProjector,
    FanBeamProjector,
    ParallelBeamProjector,
    ProjectionOperator,
)
from .config import CGLSConfig, FBPConfig, FDKConfig, OSSARTConfig, ReconstructionConfig
from .geometry import CTGeometry, ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from .reconstruction.analytical import FBPReconstructor, FDKReconstructor
from .reconstruction.cgls import CGLSReconstructor
from .reconstruction.iterative import (
    ConeBeamSARTReconstructor,
    FanBeamSARTReconstructor,
    ParallelBeamSARTReconstructor,
)
from .types import TensorLayout


_GEOMETRY_IMPLEMENTATIONS = (
    (ParallelBeamGeometry, ParallelBeamProjector, ParallelBeamSARTReconstructor, FBPConfig),
    (FanBeamGeometry, FanBeamProjector, FanBeamSARTReconstructor, FBPConfig),
    (ConeBeamGeometry, ConeBeamProjector, ConeBeamSARTReconstructor, FDKConfig),
)


class CTSimulator(TensorLinearSystem):
    """A CT module configured by scanner geometry, tensor layout, and execution."""

    supports_cuda_graph = True
    _fixed_dtype = torch.float32

    def __init__(
        self,
        geometry: CTGeometry,
        *,
        layout: TensorLayout | str | None = None,
        reconstruction: ReconstructionConfig | None = None,
        execution: ExecutionConfig | None = None,
    ):
        super().__init__()
        for geometry_type, projector_type, iterative_type, default_config in _GEOMETRY_IMPLEMENTATIONS:
            if isinstance(geometry, geometry_type):
                break
        else:
            raise TypeError(f"Unsupported geometry type {type(geometry).__name__}.")

        if geometry.is_calibrated:
            default_config = OSSARTConfig
        selected = reconstruction if reconstruction is not None else default_config()
        if not isinstance(selected, (FBPConfig, FDKConfig, OSSARTConfig, CGLSConfig)):
            raise TypeError("reconstruction must be an FBPConfig, FDKConfig, OSSARTConfig, or CGLSConfig.")
        settings = replace(selected)
        self._reconstruction_config = settings
        projector = projector_type(geometry, layout=layout, execution=execution)

        if isinstance(settings, FBPConfig):
            self.reconstructor = FBPReconstructor(projector, settings.filter_type)
        elif isinstance(settings, FDKConfig):
            self.reconstructor = FDKReconstructor(
                projector, settings.filter_type, workspace_bytes=settings.workspace_bytes,
                memory_mode=settings.memory_mode, offload_output=settings.offload_output,
                output_device=settings.output_device,
            )
        elif isinstance(settings, CGLSConfig):
            self.reconstructor = CGLSReconstructor(projector, settings)
        else:
            self.reconstructor = iterative_type(projector, settings)

    @property
    def projector(self) -> ProjectionOperator:
        return self.reconstructor.projector

    @property
    def geometry(self) -> CTGeometry:
        return self.projector.geometry

    @property
    def layout(self) -> TensorLayout:
        return self.projector.layout

    @property
    def projection_layout(self) -> str:
        return self.projector.projection_layout

    @property
    def image_shape(self) -> tuple[int, ...]:
        """Return the spatial image or volume shape."""
        return self.projector.image_shape

    @property
    def projection_shape(self) -> tuple[int, ...]:
        """Return the projection shape before adding batch and channel axes."""
        return self.projector.projection_shape

    @property
    def measurement_layout(self) -> str:
        return self.projection_layout

    @property
    def measurement_shape(self) -> tuple[int, ...]:
        return self.projection_shape

    @property
    def reconstruction_config(self) -> ReconstructionConfig:
        """Return a snapshot of the configured reconstruction settings."""
        return replace(self._reconstruction_config)

    @property
    def execution(self) -> ExecutionConfig:
        """Return the effective settings, including the current module device."""
        return self.projector.execution

    @property
    def device(self) -> torch.device:
        return self.projector.device

    def project(self, image: TensorType) -> TensorType:
        """Compute line integrals for the configured geometry and layout."""
        return self.projector(image)

    def simulate(self, image: TensorType) -> TensorType:
        """Simulate a CT acquisition using this scanner geometry."""
        return self.project(image)

    def adjoint(self, sinogram: TensorType) -> TensorType:
        """Apply the discrete transpose of the forward projector."""
        return self.projector.adjoint(sinogram)

    partition_axes = ("A",)

    def _apply_selection(self, data, axis, indices, *, transpose):
        if axis != "A" or type(self) is not CTSimulator:
            return None
        # Slice both calibrated and ideal view tables before launching rays.
        # Repeated views remain separate rows of the linear operator.
        projector = self.projector
        views = tuple(table.index_select(0, indices) for table in projector._ray_view_tensors())
        return projector._rays(data, transpose=transpose, views=views)

    def reconstruct(self, sinogram: TensorType, *, weights: TensorType | None = None) -> TensorType:
        """Reconstruct the projection using the configured algorithm."""
        if weights is not None:
            if not isinstance(self.reconstructor, CGLSReconstructor):
                raise ValueError("Projection weights require CGLSConfig.")
            return self.reconstructor(sinogram, weights=weights)
        return self.reconstructor(sinogram)
