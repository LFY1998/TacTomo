"""Computed tomography layouts, units, and reconstruction types."""

from __future__ import annotations

from enum import Enum
from typing import Literal

PhysicalUnit = Literal["mm", "cm", "normalized"]


class TensorLayout(str, Enum):
    """Axis order of images and volumes at the projector boundary."""

    HW = "HW"
    BHW = "BHW"
    BCHW = "BCHW"
    XYZ = "XYZ"
    BXYZ = "BXYZ"
    BCXYZ = "BCXYZ"

    @property
    def spatial_rank(self) -> int:
        return 3 if self.value.endswith("XYZ") else 2

    @property
    def leading_axes(self) -> str:
        return self.value[:-self.spatial_rank]

    @property
    def projection_layout(self) -> str:
        return self.leading_axes + ("AUV" if self.spatial_rank == 3 else "AU")


class GeometryType(Enum):
    """CT 成像几何类型。"""

    PARALLEL = "parallel"
    FANBEAM = "fanbeam"
    CONEBEAM = "conebeam"


class ReconstructionMethod(Enum):
    """重建算法类型。"""

    FBP = "fbp"
    FDK = "fdk"
    CGLS = "cgls"
    SART = "sart"
    OSEM = "osem"
    ADMM = "admm"


class FilterType(Enum):
    """滤波器类型。"""

    RAMP = "ramp"
    SHEPP_LOGAN = "shepp-logan"
    COSINE = "cosine"
    HAMMING = "hamming"
    HANN = "hann"


__all__ = [
    "TensorLayout",
    "PhysicalUnit",
    "GeometryType",
    "ReconstructionMethod",
    "FilterType",
]
