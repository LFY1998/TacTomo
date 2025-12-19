"""
CT geometry abstract base class.

The geometry layer is responsible for:
- describing geometry parameters and derived properties;
- validating parameter consistency;
- staying free of projector/reconstructor details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

from ..types import GeometryType, ReconstructionMethod


@dataclass(frozen=True)
class CTGeometry(ABC):
    """CT几何基类"""

    @abstractmethod
    def get_type(self) -> GeometryType:
        """返回几何类型"""
        pass

    @abstractmethod
    def validate(self) -> None:
        """验证几何参数有效性"""
        pass

    @abstractmethod
    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        """返回兼容的重建方法"""
        pass


# ==================== ParallelBeamGeometry ====================


