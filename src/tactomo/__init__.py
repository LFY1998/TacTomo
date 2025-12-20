"""
TacTomo：基于 Taichi 的 CT 仿真与重建框架（多后端 + 可选自动微分）。

该包由原单文件 `Simulator.py` 拆分而来，目标是：
- 分层清晰（types/config/geometry/kernels/ops/components/reconstruction/simulator）
- 低耦合高内聚，便于后续维护与扩展
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tactomo")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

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
    "__version__",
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
