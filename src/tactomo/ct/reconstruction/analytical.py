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
from ._fdk_streaming import StreamedFDK, StreamingFDKPlan, full_fdk_fits
from .base import ReconstructionAlgorithm


class AnalyticalReconstruction(ReconstructionAlgorithm):
    """Analytical reconstruction with an optional frequency window."""

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector)
        self.filter = ParallelBeamFilter(filter_type, projector.execution.output)


class FBPReconstructor(AnalyticalReconstruction):
    """Filtered backprojection for parallel and fan geometries."""

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector, filter_type)
        self.validate_compatibility(ReconstructionMethod.FBP)
        if isinstance(self.geometry, FanBeamGeometry):
            self.filter = FanBeamFilter(filter_type, projector.execution.output)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        sino, meta = self.projector._prepare_sinogram_input(sinogram)
        filter_geometry = (
            self.geometry if isinstance(self.geometry, FanBeamGeometry)
            else self.geometry.detector_spacing
        )
        filtered = self.filter(sino, filter_geometry, return_torch=True)
        reconstruction = self.projector._filtered_backproject_norm(filtered)
        return self.projector._restore_output(reconstruction, meta)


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
    ):
        config = FDKConfig(filter_type, workspace_bytes, memory_mode, offload_output)
        super().__init__(projector, config.filter_type)
        self.validate_compatibility(ReconstructionMethod.FDK)
        self.filter = FDKFilter(
            config.filter_type, projector.execution.output, workspace_bytes=config.workspace_bytes
        )
        self.memory_mode = config.memory_mode
        self.offload_output = config.offload_output

    def _reconstruct_full(self, projection: TensorType) -> TensorType:
        projections, meta = self.projector._prepare_sinogram_input(projection)
        filtered = self.filter(projections, self.geometry, return_torch=True)
        reconstruction = self.projector._filtered_backproject_norm(filtered)
        return self.projector._restore_output(reconstruction, meta)

    def reconstruct(self, projection: TensorType) -> TensorType:
        _validate_fdk_scan(self.geometry)
        use_auto = self.memory_mode == "auto" and not self.offload_output
        if self.memory_mode == "full" or (
            use_auto and (torch.compiler.is_compiling() or self.projector.device.type == "cpu")
        ):
            return self._reconstruct_full(projection)
        if torch.compiler.is_compiling():
            raise RuntimeError("Streamed FDK uses eager execution. Use memory_mode='full' when compiling.")

        projections, meta = self.projector._prepare_sinogram_input(projection, prepare_storage=False)
        if use_auto and full_fdk_fits(projections, self.projector, self.filter.workspace_bytes):
            try:
                return self._reconstruct_full(projection)
            except torch.OutOfMemoryError:
                # Stream after releasing temporaries from the failed full call.
                pass

        output_device = (
            torch.device("cpu")
            if self.offload_output or self.projector.execution.output == "numpy" else meta.device
        )
        plan = StreamingFDKPlan(
            self.geometry, self.projector._plan, self.filter.filter_type,
            self.filter.workspace_bytes, self.projector.execution.copy_input,
        )
        cosine, sine = self.projector._angle_tensors()
        result = StreamedFDK.apply(projections, cosine, sine, plan, output_device)
        return self.projector._restore_output(result, meta, output_device=output_device)
