"""
ct_sim：CT 仿真与重建框架（多后端 + 可选自动微分）。

该包由原单文件 `Simulator.py` 拆分而来，目标是：
- 分层清晰（types/config/geometry/kernels/ops/components/reconstruction/simulator）
- 低耦合高内聚，便于后续维护与扩展

说明：
- 为保持向后兼容，仓库根目录的 `Simulator.py` 会作为薄封装继续提供原有导入路径。
"""

from .config import FBPConfig, FDKConfig, OSSARTConfig, ReconstructionConfig
from .components import (
    ConeBeamProjector,
    FanBeamProjector,
    ParallelBeamFilter,
    ParallelBeamProjector,
    TaichiFieldManager,
    TensorUtils,
)
from .geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from .reconstruction import (
    ConeBeamSARTReconstructor,
    FanBeamSARTReconstructor,
    FBPReconstructor,
    FDKReconstructor,
    ParallelBeamSARTReconstructor,
    SARTReconstructor,
)
from .simulator import CTSimulator
from .types import Backend, FilterType, GeometryType, PhysicalUnit, ReconstructionMethod, TensorType

__all__ = [
    "TensorType",
    "Backend",
    "PhysicalUnit",
    "GeometryType",
    "ReconstructionMethod",
    "FilterType",
    "ReconstructionConfig",
    "FBPConfig",
    "FDKConfig",
    "OSSARTConfig",
    "ParallelBeamGeometry",
    "FanBeamGeometry",
    "ConeBeamGeometry",
    "ParallelBeamProjector",
    "FanBeamProjector",
    "ConeBeamProjector",
    "FBPReconstructor",
    "FDKReconstructor",
    "SARTReconstructor",
    "ParallelBeamSARTReconstructor",
    "FanBeamSARTReconstructor",
    "ConeBeamSARTReconstructor",
    "CTSimulator",
    "ParallelBeamFilter",
    "TensorUtils",
    "TaichiFieldManager",
]
