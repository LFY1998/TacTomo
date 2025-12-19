"""Iterative reconstruction algorithms (e.g., OS-SART)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..config import OSSARTConfig
from ..components.projectors import ProjectionOperator
from ..components.utils import TaichiMainThreadExecutor
from ..geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from ..kernels.fan import (
    fanbeam_forward_joseph_kernel,
    fanbeam_forward_joseph_kernel_grad,
    fanbeam_ossart_subset_correction_kernel,
)
from ..kernels.parallel import (
    parallel_forward_joseph_kernel,
    parallel_forward_joseph_kernel_grad,
    parallel_ossart_subset_correction_kernel,
)
from ..types import ReconstructionMethod, TensorType
from .base import ReconstructionAlgorithm

class IterativeReconstruction(ReconstructionAlgorithm):
    """迭代重建基类"""

    def __init__(
        self,
        projector: ProjectionOperator,
        max_iterations: int = 50,
        tolerance: float = 1e-7,
    ):
        super().__init__(projector)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.convergence_history = []

    def _compute_data_fidelity(
        self, current_recon: TensorType, measured_sino: TensorType
    ) -> float:
        """计算数据保真项"""
        forward_sino = self.projector.forward(current_recon)

        if isinstance(forward_sino, torch.Tensor):
            return torch.mean((forward_sino - measured_sino) ** 2).item()
        else:
            return np.mean((forward_sino - measured_sino) ** 2)


class SARTReconstructor(IterativeReconstruction, ABC):
    """OS-SART 重建器基类（Ordered Subsets SART）。

    本实现遵循标准预条件形式：
        x <- x + λ * C * A^T * R * (b - A x)
    - R：行归一化（每条射线除以 A(1)）
    - C：列归一化/灵敏度图（每个像素除以 A^T(1)）
    其中 A 为 Joseph 离散前向算子；A^T 由对应的伴随核实现。
    """

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(
            projector, max_iterations=config.max_iterations, tolerance=config.tolerance
        )
        self.validate_compatibility(ReconstructionMethod.SART)
        self.config = config

    def _resolve_n_subsets(self, n_angles: int) -> int:
        """解析本次重建使用的子集数量（可选自适应子集大小）。"""
        if n_angles <= 0:
            return 1

        n_subsets = min(int(self.config.n_subsets), n_angles)
        if not self.config.adaptive_subset_size:
            return max(1, n_subsets)

        target_subset_size = int(self.config.target_subset_size)
        suggested = (n_angles + target_subset_size - 1) // target_subset_size
        return max(1, min(n_subsets, suggested))

    def _build_subset_indices(
        self, device: torch.device, n_angles: int, n_subsets: int
    ) -> List[torch.Tensor]:
        """构建子集索引（放在 GPU 上，避免频繁 H2D）。"""
        if self.config.subset_mode == "interleaved":
            subset_indices = [
                torch.arange(i, n_angles, n_subsets, device=device, dtype=torch.long)
                for i in range(n_subsets)
            ]
        elif self.config.subset_mode == "contiguous":
            chunk = (n_angles + n_subsets - 1) // n_subsets
            subset_indices = []
            for i in range(n_subsets):
                start = i * chunk
                end = min((i + 1) * chunk, n_angles)
                if start >= end:
                    continue
                subset_indices.append(torch.arange(start, end, device=device, dtype=torch.long))
        else:
            raise ValueError(f"Unknown subset_mode: {self.config.subset_mode!r}")

        return [idx for idx in subset_indices if idx.numel() > 0]

    def _compute_relaxation(self, iteration: int) -> float:
        """计算当前迭代的松弛因子（Relaxation Decay）。"""
        alpha = float(self.config.relaxation) * (float(self.config.relaxation_decay) ** iteration)
        return max(float(self.config.relaxation_min), alpha)

    def _build_subset_order(self, rng: random.Random, n_subsets: int) -> List[int]:
        """生成当前迭代的子集处理顺序（可选 Shuffle）。"""
        order = list(range(n_subsets))
        if self.config.shuffle_subsets and n_subsets > 1:
            rng.shuffle(order)
        return order

    @abstractmethod
    def _execute_forward_ones(
        self,
        ones_img: torch.Tensor,
        ray_weight_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        """计算行归一化分母：A(1) -> ray_weight_out。"""

    @abstractmethod
    def _execute_adjoint_ones(
        self,
        sensitivity_out: torch.Tensor,
        ones_sino: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        """计算列归一化分母：A^T(1) -> sensitivity_out。"""

    @abstractmethod
    def _execute_subset_correction(
        self,
        image: torch.Tensor,
        measured_subset: torch.Tensor,
        inv_ray_weight: torch.Tensor,
        correction_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        """计算子集修正项：correction_out += A^T(R(b - A(image)))。"""

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """执行 OS-SART 重建（当前仅支持 2D 平行束/扇形束，torch backend）。"""
        if self.projector.backend != "torch":
            raise NotImplementedError("OS-SART currently supports torch backend only.")

        if isinstance(self.geometry, ConeBeamGeometry):
            raise NotImplementedError("Cone-beam OS-SART is not implemented yet.")

        # 先用 projector 的严格接口做维度校验与规范化：torch, [B,1,A,U]
        sino_t, meta = self.projector._prepare_sinogram_input(sinogram)
        device = sino_t.device
        B = int(sino_t.shape[0])
        n_angles = int(self.geometry.n_angles)

        recon_shape = (B, 1, *self.geometry.img_size_2d)
        reconstruction = torch.zeros(recon_shape, device=device)
        sinogram_norm = sino_t.detach()

        img_size = int(self.geometry.img_size_2d[0])
        n_det = int(self.geometry.n_detectors)
        eps = 1e-6

        n_subsets = self._resolve_n_subsets(n_angles)

        # ---- 预条件（R/C）缓存：与几何+设备+子集划分相关 ----
        cache_key = (
            type(self.geometry).__name__,
            str(device),
            int(n_angles),
            int(n_det),
            int(img_size),
            int(n_subsets),
            str(self.config.subset_mode),
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
            float(getattr(self.geometry, "source_distance", 0.0)),
            float(getattr(self.geometry, "detector_distance", 0.0)),
        )

        cache = getattr(self, "_ossart_cache", None)
        if cache is not None and cache.get("key") == cache_key:
            subset_indices = cache["subset_indices"]
            subset_angles = cache["subset_angles"]
            subset_inv_ray_weight = cache["subset_inv_ray_weight"]
            subset_inv_sensitivity = cache["subset_inv_sensitivity"]
        else:
            subset_indices = self._build_subset_indices(device, n_angles, n_subsets)

            cos_full = self.projector.angles_cos
            sin_full = self.projector.angles_sin
            if cos_full.device != device:
                cos_full = cos_full.to(device)
            if sin_full.device != device:
                sin_full = sin_full.to(device)

            subset_angles = [
                (
                    cos_full.index_select(0, idx).contiguous(),
                    sin_full.index_select(0, idx).contiguous(),
                )
                for idx in subset_indices
            ]

            ones_img = torch.ones((img_size, img_size), device=device, dtype=torch.float32)

            subset_inv_ray_weight = []
            subset_inv_sensitivity = []
            for cos_sub, sin_sub in subset_angles:
                # 行归一化分母：A(1) -> [S,U]
                ray_weight = torch.empty(
                    (int(cos_sub.shape[0]), n_det), device=device, dtype=torch.float32
                )
                self._execute_forward_ones(ones_img, ray_weight, cos_sub, sin_sub)
                inv_ray = torch.where(ray_weight > eps, 1.0 / ray_weight, 0.0).contiguous()
                subset_inv_ray_weight.append(inv_ray)

                # 列归一化分母：A^T(1) -> [H,W]
                sens = torch.zeros((img_size, img_size), device=device, dtype=torch.float32)
                ones_sino = torch.ones_like(ray_weight)
                self._execute_adjoint_ones(sens, ones_sino, cos_sub, sin_sub)
                inv_sens = torch.where(sens > eps, 1.0 / sens, 0.0).contiguous()
                subset_inv_sensitivity.append(inv_sens)

            self._ossart_cache = {
                "key": cache_key,
                "subset_indices": subset_indices,
                "subset_angles": subset_angles,
                "subset_inv_ray_weight": subset_inv_ray_weight,
                "subset_inv_sensitivity": subset_inv_sensitivity,
            }

        # 当前输入 sinogram 的子集视图（每次 reconstruct 都不同，不能缓存）
        sino_bau = sino_t[:, 0]  # [B, A, U]
        subset_measured = [
            sino_bau.index_select(1, idx).contiguous() for idx in subset_indices
        ]  # List[[B, S, U]]

        rng = random.Random(self.config.shuffle_seed)
        corr_buffers = [torch.empty_like(reconstruction[b, 0]) for b in range(B)]

        n_subsets_cached = len(subset_indices)
        for iteration in range(self.max_iterations):
            alpha = self._compute_relaxation(iteration)

            subset_order = self._build_subset_order(rng, n_subsets_cached)
            for s in subset_order:
                cos_sub, sin_sub = subset_angles[s]
                meas_bsu = subset_measured[s]
                inv_ray = subset_inv_ray_weight[s]
                inv_sens = subset_inv_sensitivity[s]

                for b in range(B):
                    img = reconstruction[b, 0]
                    meas_sub = meas_bsu[b]
                    corr = corr_buffers[b]
                    corr.zero_()

                    self._execute_subset_correction(
                        img, meas_sub, inv_ray, corr, cos_sub, sin_sub
                    )

                    corr.mul_(inv_sens)
                    reconstruction[b, 0].add_(corr, alpha=alpha)

            fidelity = self._compute_data_fidelity(reconstruction, sinogram_norm)
            self.convergence_history.append(fidelity)

            if (
                iteration > 0
                and abs(self.convergence_history[-2] - fidelity) < self.tolerance
            ):
                print(f"SART converged at iteration {iteration}")
                break

        return self.projector._restore_output(reconstruction, meta)


class ParallelBeamSARTReconstructor(SARTReconstructor):
    """2D 平行束 OS-SART（Joseph A / 手写 A^T）。"""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(projector, config)
        if not isinstance(self.geometry, ParallelBeamGeometry):
            raise TypeError(
                f"ParallelBeamSARTReconstructor requires ParallelBeamGeometry, got {type(self.geometry)}"
            )

    def _execute_forward_ones(
        self,
        ones_img: torch.Tensor,
        ray_weight_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            parallel_forward_joseph_kernel,
            ones_img,
            ray_weight_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )

    def _execute_adjoint_ones(
        self,
        sensitivity_out: torch.Tensor,
        ones_sino: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            parallel_forward_joseph_kernel_grad,
            sensitivity_out,
            ones_sino,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )

    def _execute_subset_correction(
        self,
        image: torch.Tensor,
        measured_subset: torch.Tensor,
        inv_ray_weight: torch.Tensor,
        correction_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            parallel_ossart_subset_correction_kernel,
            image,
            measured_subset,
            inv_ray_weight,
            correction_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )


class FanBeamSARTReconstructor(SARTReconstructor):
    """2D 扇形束 OS-SART（Joseph A / 手写 A^T）。"""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(projector, config)
        if not isinstance(self.geometry, FanBeamGeometry):
            raise TypeError(
                f"FanBeamSARTReconstructor requires FanBeamGeometry, got {type(self.geometry)}"
            )

    def _execute_forward_ones(
        self,
        ones_img: torch.Tensor,
        ray_weight_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            fanbeam_forward_joseph_kernel,
            ones_img,
            ray_weight_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
        )

    def _execute_adjoint_ones(
        self,
        sensitivity_out: torch.Tensor,
        ones_sino: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            fanbeam_forward_joseph_kernel_grad,
            sensitivity_out,
            ones_sino,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
        )

    def _execute_subset_correction(
        self,
        image: torch.Tensor,
        measured_subset: torch.Tensor,
        inv_ray_weight: torch.Tensor,
        correction_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            fanbeam_ossart_subset_correction_kernel,
            image,
            measured_subset,
            inv_ray_weight,
            correction_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
        )


class ConeBeamSARTReconstructor(SARTReconstructor):
    """锥束 SART/OS-SART 占位类（暂不实现）。"""

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        raise NotImplementedError("Cone-beam OS-SART is not implemented yet.")


# ==================== Main CT Simulator ====================


