"""Analytical reconstruction algorithms (FBP/FDK)."""

from __future__ import annotations

import torch

from ..components.filters import FDKFilter, FanBeamFilter, ParallelBeamFilter
from ..components.projectors import ConeBeamProjector, ProjectionOperator
from ..geometry import FanBeamGeometry
from ..ops.fan_ops import FanBeamBackwardFunction
from ..ops.parallel_ops import ParallelBackwardFunction
from ..types import FilterType, ReconstructionMethod, TensorType
from .base import ReconstructionAlgorithm

class AnalyticalReconstruction(ReconstructionAlgorithm):
    """解析重建基类"""

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector)
        self.filter = ParallelBeamFilter(filter_type, projector.backend)


class FBPReconstructor(AnalyticalReconstruction):
    """FBP 重建器（平行束）"""

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector, filter_type)
        self.validate_compatibility(ReconstructionMethod.FBP)

        # ✅ 根据几何类型选择滤波器
        if isinstance(self.geometry, FanBeamGeometry):
            # 使用扇形束专用滤波器
            self.filter = FanBeamFilter(filter_type, projector.backend)
        else:
            # 平行束使用标准滤波器
            self.filter = ParallelBeamFilter(filter_type, projector.backend)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """
        FBP 重建。

        设计目标：
        - 外部遵循 projector.backend（numpy/torch）I/O 语义；
        - 内部尽量保持 torch 张量，避免 filter->backproject 的 numpy 往返拷贝。
        """
        # 统一输入到 projector 的 torch 规范形态 [B,1,A,U]
        sino_t, meta = self.projector._prepare_sinogram_input(sinogram)

        # 滤波（保持 torch 输出，供后续 backprojection 直接消费）
        if isinstance(self.geometry, FanBeamGeometry):
            filtered_t = self.filter(sino_t, self.geometry, return_torch=True)
        else:
            filtered_t = self.filter(
                sino_t, self.geometry.detector_spacing, return_torch=True
            )

        # 后向投影：梯度模式走 autograd，否则走 torch+Taichi ndarray 快速路径
        if self.projector.grad_enabled and filtered_t.requires_grad:
            if isinstance(self.geometry, FanBeamGeometry):
                recon_t = FanBeamBackwardFunction.apply(
                    filtered_t, self.projector.angles, self.geometry
                )  # [B,1,H,W]
            else:
                recon_t = ParallelBackwardFunction.apply(
                    filtered_t, self.projector.angles, self.geometry
                )  # [B,1,H,W]
        else:
            B = int(filtered_t.shape[0])
            img_list = [
                self.projector._backward_no_grad(filtered_t[b, 0]) for b in range(B)
            ]
            recon_t = torch.stack(img_list, dim=0).unsqueeze(1)  # [B,1,H,W]

        return self.projector._restore_output(recon_t, meta)


class FDKReconstructor(AnalyticalReconstruction):
    """FDK 重建器（锥束）"""

    def __init__(
        self, projector: ConeBeamProjector, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector, filter_type)
        self.validate_compatibility(ReconstructionMethod.FDK)

        # ✅ 使用 FDK 专用滤波器
        self.filter = FDKFilter(filter_type, projector.backend)

    def reconstruct(self, projection: TensorType) -> TensorType:
        """
        FDK 重建（标准流程：冗余权重/余弦权重 + 1D ramp 滤波 + FDK backprojection）。

        设计目标同 FBP：内部保持 torch，避免 numpy 往返。
        """
        proj_t, meta = self.projector._prepare_sinogram_input(projection)  # [B,1,A,U,V]

        # ✅ 滤波（已包含冗余加权 + 余弦加权），保持 torch 输出
        filtered_t = self.filter(proj_t, self.geometry, return_torch=True)  # [B,1,A,U,V]

        if self.projector.grad_enabled and filtered_t.requires_grad:
            raise NotImplementedError(
                "Cone-beam FDK is not differentiable in this build (step ray-marching removed). "
                "Please run FDK in no-grad mode."
            )

        B = int(filtered_t.shape[0])
        vol_list = [self.projector._backward_no_grad(filtered_t[b, 0]) for b in range(B)]
        recon_t = torch.stack(vol_list, dim=0).unsqueeze(1)  # [B,1,nx,ny,nz]

        if self.projector.device.type == "cuda" and isinstance(recon_t, torch.Tensor):
            if recon_t.device.type == "cpu" and meta.get("device", None) is not None:
                meta["force_output_device"] = torch.device("cpu")
        return self.projector._restore_output(recon_t, meta)


