"""Analytical reconstruction algorithms (FBP/FDK)."""

from __future__ import annotations

from typing import Literal

import torch

from tactomo.core import TensorType

from ..components.filters import FDKFilter, FanBeamFilter, ParallelBeamFilter, _validate_fdk_scan
from ..components.projectors import ConeBeamProjector, ProjectionOperator
from ..config.reconstruction import FDKConfig, DEFAULT_FDK_WORKSPACE_BYTES
from ..geometry import FanBeamGeometry
from ..types import FilterType, ReconstructionMethod
from ._fdk_streaming import StreamedFDK, StreamingFDKPlan, full_fdk_fits, host_fdk_prefers_stream
from .base import ReconstructionAlgorithm


class AnalyticalReconstruction(ReconstructionAlgorithm):
    """Analytical reconstruction with an optional frequency window."""

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector)
        self.filter = ParallelBeamFilter(filter_type, projector.execution.output)
        self._fitted_projector = None

    @property
    def analytic_projector(self) -> ProjectionOperator:
        """Parameterized projector for filtering and pixel backprojection only."""
        return self.projector if self._fitted_projector is None else self._fitted_projector

    def _configure_analytical(self, method: ReconstructionMethod) -> None:
        if self.geometry.is_calibrated:
            try:
                fitted = self.geometry.as_parametric()
            except ValueError as exc:
                requirement = (
                    "FBP requires a parameterized scan" if method == ReconstructionMethod.FBP
                    else "FDK requires a circular scan model"
                )
                raise ValueError(f"{requirement}. {exc}") from exc
            self.validate_compatibility(method)
            # Keep project() and adjoint() on the original measured rays.
            self._fitted_projector = type(self.projector)(
                fitted, layout=self.projector.layout, execution=self.projector.execution,
            )
        else:
            self.validate_compatibility(method)


class FBPReconstructor(AnalyticalReconstruction):
    """Filtered backprojection for parallel and fan geometries."""

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector, filter_type)
        self._configure_analytical(ReconstructionMethod.FBP)
        if isinstance(self.geometry, FanBeamGeometry):
            self.filter = FanBeamFilter(filter_type, projector.execution.output)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        projector = self.analytic_projector
        sino, meta = projector._prepare_sinogram_input(sinogram)
        filter_geometry = (
            projector.geometry if isinstance(projector.geometry, FanBeamGeometry)
            else projector.geometry.detector_spacing
        )
        filtered = self.filter(sino, filter_geometry, return_torch=True)
        reconstruction = projector._filtered_backproject_norm(filtered)
        return projector._restore_output(reconstruction, meta)


class FDKReconstructor(AnalyticalReconstruction):
    """Circular cone-beam FDK, with full-volume and eager streamed execution."""

    def __init__(
        self,
        projector: ConeBeamProjector,
        filter_type: FilterType = FilterType.RAMP,
        *,
        workspace_bytes: int = DEFAULT_FDK_WORKSPACE_BYTES,
        memory_mode: Literal["auto", "full", "stream"] = "auto",
        offload_output: bool = False,
        output_device: Literal["input", "compute"] = "input",
    ):
        config = FDKConfig(filter_type, workspace_bytes, memory_mode, offload_output, output_device)
        super().__init__(projector, config.filter_type)
        if config.output_device == "compute" and projector.execution.output != "torch":
            raise ValueError("FDK output_device='compute' requires Torch output.")
        self._configure_analytical(ReconstructionMethod.FDK)
        self.filter = FDKFilter(
            config.filter_type, projector.execution.output, workspace_bytes=config.workspace_bytes
        )
        self.memory_mode = config.memory_mode
        self.offload_output = config.offload_output
        self.output_device = config.output_device

    def _reconstruct_full(self, projection: TensorType) -> TensorType:
        projector = self.analytic_projector
        projections, meta = projector._prepare_sinogram_input(projection)
        filtered = self.filter(projections, projector.geometry, return_torch=True)
        reconstruction = projector._filtered_backproject_norm(filtered)
        output_device = projector.device if self.output_device == "compute" else None
        return projector._restore_output(reconstruction, meta, output_device=output_device)

    def reconstruct(self, projection: TensorType) -> TensorType:
        projector = self.analytic_projector
        _validate_fdk_scan(projector.geometry)
        use_auto = self.memory_mode == "auto" and not self.offload_output
        if self.memory_mode == "full" or (
            use_auto and (torch.compiler.is_compiling() or projector.device.type == "cpu")
        ):
            return self._reconstruct_full(projection)
        if torch.compiler.is_compiling():
            raise RuntimeError("Streamed FDK uses eager execution. Use memory_mode='full' when compiling.")

        projections, meta = projector._prepare_sinogram_input(projection, prepare_storage=False)
        output_device = meta.device
        if self.offload_output or projector.execution.output == "numpy":
            output_device = torch.device("cpu")
        elif self.output_device == "compute":
            output_device = projector.device
        plan = StreamingFDKPlan(
            projector.geometry, projector._plan, self.filter.filter_type,
            self.filter.workspace_bytes,
        )
        if (
            use_auto
            and not host_fdk_prefers_stream(projections, plan, projector.device, output_device)
            and full_fdk_fits(projections, projector, self.filter.workspace_bytes)
        ):
            try:
                return self._reconstruct_full(projection)
            except torch.OutOfMemoryError:
                # Stream after releasing temporaries from the failed full call.
                pass
        cosine, sine = projector._angle_tensors()
        result = StreamedFDK.apply(projections, cosine, sine, plan, output_device)
        return projector._restore_output(result, meta, output_device=output_device)
