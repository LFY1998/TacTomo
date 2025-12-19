"""CTSimulator facade: assemble geometry, projector, and reconstructor."""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import torch

from .config import FBPConfig, FDKConfig, OSSARTConfig, ReconstructionConfig
from .components.projectors import ConeBeamProjector, FanBeamProjector, ParallelBeamProjector
from .geometry import CTGeometry, ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from .reconstruction.analytical import FBPReconstructor, FDKReconstructor
from .reconstruction.iterative import (
    ConeBeamSARTReconstructor,
    FanBeamSARTReconstructor,
    ParallelBeamSARTReconstructor,
)
from .types import Backend, FilterType, GeometryType, ReconstructionMethod, TensorType

class CTSimulator:
    def __init__(
        self,
        geometry: CTGeometry,
        config: Optional[ReconstructionConfig] = None,
        backend: Backend = "torch",
        device: Optional[torch.device] = None,
        grad_enabled: bool = False,
        inplace: bool = True,
    ):
        """
        Args:
            config: 重建配置（如 `FBPConfig` / `FDKConfig` / `OSSARTConfig`）。
        """
        self.geometry = geometry
        self.backend = backend
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.grad_enabled = grad_enabled
        self.inplace = inplace

        if isinstance(config, ReconstructionMethod) or isinstance(config, FilterType):
            raise TypeError(
                "CTSimulator no longer accepts `reconstruction_method` / `filter_type` in the constructor. "
                "Please pass a dataclass config via `config=...`, e.g. `FBPConfig()` / `FDKConfig()` / `OSSARTConfig()`."
            )
        if config is None:
            config = FDKConfig() if isinstance(self.geometry, ConeBeamGeometry) else FBPConfig()
        self.config = config

        self.projector = self._create_projector()
        self.reconstructor = self._create_reconstructor(self.config)
        self.timing = {}

    def _create_projector(self) -> ProjectionOperator:
        """创建投影算子（传递 device）。"""
        if isinstance(self.geometry, ParallelBeamGeometry):
            return ParallelBeamProjector(
                geometry=self.geometry,
                backend=self.backend,
                grad_enabled=self.grad_enabled,
                device=self.device,
                inplace=self.inplace,
            )
        elif isinstance(self.geometry, FanBeamGeometry):
            return FanBeamProjector(
                geometry=self.geometry,
                backend=self.backend,
                grad_enabled=self.grad_enabled,
                device=self.device,
                inplace=self.inplace,
            )
        elif isinstance(self.geometry, ConeBeamGeometry):
            if self.grad_enabled:
                raise NotImplementedError(
                    "Cone-beam differentiable projector is not supported (step ray-marching removed). "
                    "Please set grad_enabled=False for cone-beam."
                )
            return ConeBeamProjector(
                geometry=self.geometry,
                backend=self.backend,
                grad_enabled=self.grad_enabled,
                device=self.device,
                inplace=self.inplace,
            )
        else:
            raise ValueError(f"Unsupported geometry type: {type(self.geometry)}")

    def _create_reconstructor(self, config: ReconstructionConfig) -> ReconstructionAlgorithm:
        """创建重建器。"""
        if isinstance(config, FBPConfig):
            if isinstance(self.geometry, ConeBeamGeometry):
                raise ValueError(
                    "FBP is not compatible with cone-beam geometry. Use `FDKConfig()` instead."
                )
            return FBPReconstructor(self.projector, config.filter_type)

        if isinstance(config, FDKConfig):
            if not isinstance(self.geometry, ConeBeamGeometry):
                raise ValueError("FDK is only compatible with cone-beam geometry")
            return FDKReconstructor(self.projector, config.filter_type)

        if isinstance(config, OSSARTConfig):
            if isinstance(self.geometry, ConeBeamGeometry):
                raise NotImplementedError("Cone-beam OS-SART is not implemented yet.")
            if isinstance(self.geometry, ParallelBeamGeometry):
                return ParallelBeamSARTReconstructor(self.projector, config)
            if isinstance(self.geometry, FanBeamGeometry):
                return FanBeamSARTReconstructor(self.projector, config)
            raise ValueError(f"Unsupported geometry for OS-SART: {type(self.geometry)}")

        raise ValueError(f"Unknown reconstruction config type: {type(config)}")

    def forward_project(self, image: TensorType) -> TensorType:
        """前向投影（可选梯度）"""
        import time

        t0 = time.time()
        sinogram = self.projector.forward(image)
        self.timing["forward_projection"] = time.time() - t0
        return sinogram

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（可选梯度）"""
        import time

        t0 = time.time()
        image = self.projector.backward_project(sinogram)
        self.timing["backward_projection"] = time.time() - t0
        return image

    def forward(self, image: TensorType) -> TensorType:
        return self.forward_project(image)

    def fbp(self, sinogram: TensorType) -> TensorType:
        return self.reconstruct(sinogram)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """重建（可选梯度）"""
        import time

        t0 = time.time()
        reconstruction = self.reconstructor.reconstruct(sinogram)
        self.timing["reconstruction"] = time.time() - t0
        return reconstruction

    def full_pipeline(self, phantom: TensorType) -> Dict[str, TensorType]:
        """完整流程"""
        sinogram = self.forward_project(phantom)
        reconstruction = self.reconstruct(sinogram)

        return {
            "sinogram": sinogram,
            "reconstruction": reconstruction,
            "timing": self.timing,
        }

    def print_timing(self):
        """打印性能统计"""
        print("\n" + "=" * 60)
        print("Performance Timing")
        print("=" * 60)
        for key, value in self.timing.items():
            print(f"{key:.<50} {value * 1000:>8.2f} ms")
        print(
            f"{'Gradient Mode':.<50} {'Enabled' if self.grad_enabled else 'Disabled':>8}"
        )
        print("=" * 60)

    def __del__(self):
        """清理资源（torch/taichi 的缓存由各自运行时管理）。"""
        return


# ==================== Export ====================

