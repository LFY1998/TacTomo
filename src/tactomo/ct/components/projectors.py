"""CT projectors with explicit image and projection layouts."""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from tactomo.core import ExecutionConfig, TensorType
from tactomo.core.tensors import as_tensor, prepare_tensor, restore_tensor

from ..geometry import CTGeometry, ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from ..kernels import _planar, cone
from ..kernels._operators import apply_linear
from ..types import TensorLayout


class _OutputMetadata(NamedTuple):
    device: torch.device


class ProjectionOperator(nn.Module):
    """Discrete CT projection and its Euclidean adjoint.

    Axis order is fixed at construction. Batch and channel dimensions
    are preserved, and each channel is processed independently.
    """

    geometry_type: type[CTGeometry]
    kernels: object

    def __init__(
        self,
        geometry: CTGeometry,
        *,
        execution: ExecutionConfig | None = None,
        layout: TensorLayout | str | None = None,
    ):
        super().__init__()
        if not isinstance(geometry, self.geometry_type):
            raise TypeError(f"{type(self).__name__} expects {self.geometry_type.__name__}.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._geometry = geometry
        self._plan = self.kernels.make_plan(geometry)
        self._ray_operation = self._ray_kernel()
        self._pixel_operation = self.kernels.PIXELS
        spatial_rank = len(self._plan.image_shape)
        if layout is None and spatial_rank == 2:
            layout = TensorLayout.BCHW
        try:
            layout = TensorLayout(layout)
        except ValueError:
            layout = None
        if layout is None or layout.spatial_rank != spatial_rank:
            choices = ", ".join(item.value for item in TensorLayout if item.spatial_rank == spatial_rank)
            raise ValueError(f"{type(self).__name__} requires layout to be one of {choices}.")
        self._layout = layout

        device = execution.resolve_device()
        # DDP synchronizes registered buffers, including nonpersistent ones.
        # The placement scalar can be synchronized; the acquisition is rank-local.
        self.register_buffer("_placement", torch.zeros((), device=device, dtype=torch.uint8), persistent=False)
        self._views = self._build_view_tables(self.device)
        self._execution = replace(execution, device=self.device)

    @torch.inference_mode(False)
    def _build_view_tables(self, device: torch.device):
        if self.geometry.is_calibrated:
            return self.kernels.calibrated_view_tables(self.geometry, device)
        angles = np.array(self.geometry.angles, dtype=np.float64, copy=True)
        return tuple(
            torch.from_numpy(values.astype(np.float32)).to(device)
            for values in (angles, np.cos(angles), np.sin(angles))
        )

    @property
    def device(self) -> torch.device:
        return self._placement.device

    def _view_tables(self) -> tuple[torch.Tensor, ...]:
        # DataParallel replicas replace the placement buffer after copying attributes.
        if self._views[0].device != self.device:
            self._views = self._build_view_tables(self.device)
        return self._views

    def _angle_tables(self) -> tuple[torch.Tensor, ...]:
        self.geometry._require_parametric()
        return self._view_tables()

    @property
    def angles(self) -> torch.Tensor:
        return self._angle_tables()[0]

    @property
    def angles_cos(self) -> torch.Tensor:
        return self._angle_tables()[1]

    @property
    def angles_sin(self) -> torch.Tensor:
        return self._angle_tables()[2]

    @property
    def geometry(self) -> CTGeometry:
        return self._geometry

    @property
    def execution(self) -> ExecutionConfig:
        return self._execution

    @property
    def layout(self) -> TensorLayout:
        return self._layout

    @property
    def projection_layout(self) -> str:
        return self.layout.projection_layout

    @property
    def image_shape(self) -> tuple[int, ...]:
        return self._plan.image_shape

    @property
    def projection_shape(self) -> tuple[int, ...]:
        return (self.geometry.n_views, *self._plan.detector_shape)

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._view_tables()
        self._execution = replace(self._execution, device=self.device)
        return self

    def __getstate__(self):
        # Dispatcher callables are registered separately in each process.
        state = super().__getstate__()
        del state["_ray_operation"], state["_pixel_operation"]
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._ray_operation = self._ray_kernel()
        self._pixel_operation = self.kernels.PIXELS
        self._execution = replace(self._execution, device=self.device)

    def _prepare_input(
        self,
        data: TensorType,
        spatial_shape: tuple[int, ...],
        *,
        name: str,
        layout: str,
        device: torch.device | str | None = None,
        prepare_storage: bool = True,
        expand_layout: bool = True,
    ) -> tuple[torch.Tensor, _OutputMetadata]:
        tensor = as_tensor(data)
        output_device = tensor.device if isinstance(data, torch.Tensor) else self.device

        if tensor.layout != torch.strided or tensor.is_nested:
            raise TypeError(f"{name} expects a dense strided tensor.")

        if tensor.ndim != len(layout) or tuple(tensor.shape[-len(spatial_shape):]) != spatial_shape:
            expected = ", ".join((*self.layout.leading_axes, *map(str, spatial_shape)))
            raise ValueError(
                f"{name} in {layout} layout expects ({expected}), got {tuple(tensor.shape)}."
            )
        if tensor.is_complex():
            raise TypeError(f"{name} must be real-valued.")

        if expand_layout:
            leading_axes = self.layout.leading_axes
            if not leading_axes:
                tensor = tensor.reshape(1, 1, *tensor.shape)
            elif leading_axes == "B":
                tensor = tensor.unsqueeze(1)
        if prepare_storage:
            tensor = prepare_tensor(
                tensor,
                self.execution,
                device=self.device if device is None else device,
                dtype=torch.float32,
            ).resolve_neg().contiguous()
        elif not self.execution.differentiable:
            tensor = tensor.detach()
        return tensor, _OutputMetadata(output_device)

    def _prepare_sinogram_input(
        self,
        data: TensorType,
        *,
        device: torch.device | str | None = None,
        prepare_storage: bool = True,
    ) -> tuple[torch.Tensor, _OutputMetadata]:
        return self._prepare_input(
            data, self.projection_shape, name="Projection", layout=self.projection_layout,
            device=device, prepare_storage=prepare_storage,
        )

    def _restore_output(
        self, data: torch.Tensor, meta: _OutputMetadata, *, output_device: torch.device | str | None = None
    ) -> TensorType:
        if not self.layout.leading_axes:
            # Removing only singleton axes is a view. Integer indexing
            # would allocate zeroed select_backward buffers on each call.
            data = data.reshape(data.shape[2:])
        elif self.layout.leading_axes == "B":
            data = data.squeeze(1)
        return restore_tensor(
            data, self.execution, device=meta.device if output_device is None else output_device
        )

    def _angle_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        _, cosine, sine = self._angle_tables()
        return cosine, sine

    def _ray_kernel(self):
        return self.kernels.CALIBRATED_RAYS if self.geometry.is_calibrated else self.kernels.RAYS

    def _ray_view_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.geometry.is_calibrated:
            return self._view_tables()
        return self._angle_tensors()

    def _run_norm(self, data, operator, parameters, *, transpose=False, views=None):
        # The native ABI has one batch axis. In particular HW and BHW
        # need no intermediate BCHW tensor or channel-index backward.
        views = self._ray_view_tensors() if views is None else views
        leading = data.ndim - len(self._plan.image_shape)
        if leading == 0:
            flat = data.unsqueeze(0)
        elif leading == 1:
            flat = data
        else:
            flat = data.flatten(0, 1)
        result = apply_linear(
            operator, flat.contiguous(),
            (self._plan.image_shape, self._plan.detector_shape, parameters), transpose,
            *views,
        )
        if leading == 0:
            return result.squeeze(0)
        if leading == 1:
            return result
        return result.reshape(*data.shape[:2], *result.shape[1:])

    def _project_norm(self, image, views=None):
        return self._run_norm(image, self._ray_operation, self._plan.ray_parameters, views=views)

    def _adjoint_norm(self, sinogram, views=None):
        return self._run_norm(
            sinogram, self._ray_operation, self._plan.ray_parameters, transpose=True, views=views
        )

    def _filtered_backproject_norm(self, sinogram):
        self.geometry._require_parametric()
        return self._run_norm(sinogram, self._pixel_operation, self._plan.pixel_parameters)

    def _rays(self, data, *, transpose=False, views=None):
        if transpose:
            shape = self.projection_shape if views is None else (views[0].shape[0], *self._plan.detector_shape)
            name, layout = "Projection", self.projection_layout
        else:
            shape, name, layout = self.image_shape, "Image", self.layout.value
        tensor, meta = self._prepare_input(data, shape, name=name, layout=layout, expand_layout=False)
        result = self._run_norm(
            tensor, self._ray_operation, self._plan.ray_parameters, transpose=transpose, views=views,
        )
        return restore_tensor(result, self.execution, device=meta.device)

    def project(self, image: TensorType) -> TensorType:
        """Compute the discrete line-integral projection."""
        return self._rays(image)

    def forward(self, image: TensorType) -> TensorType:
        return self.project(image)

    def adjoint(self, sinogram: TensorType) -> TensorType:
        """Apply the exact transpose of the discrete forward projector."""
        return self._rays(sinogram, transpose=True)

    def filtered_backproject(self, sinogram: TensorType) -> TensorType:
        """Apply the analytical backprojection to already weighted and filtered data.

        To perform detector weighting and filtering as well, use the matching
        FBPReconstructor or FDKReconstructor.
        """
        data, layout = self._prepare_sinogram_input(sinogram)
        return self._restore_output(self._filtered_backproject_norm(data), layout)


class ParallelBeamProjector(ProjectionOperator):
    """Joseph projector for 2D parallel-beam acquisition."""

    geometry_type = ParallelBeamGeometry
    kernels = _planar


class FanBeamProjector(ProjectionOperator):
    """Joseph projector for 2D fan-beam acquisition."""

    geometry_type = FanBeamGeometry
    kernels = _planar


class ConeBeamProjector(ProjectionOperator):
    """Joseph projector for 3D cone-beam acquisition."""

    geometry_type = ConeBeamGeometry
    kernels = cone
