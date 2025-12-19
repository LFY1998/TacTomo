"""
ct_sim 类型与枚举定义。

设计原则：
- 尽量作为低层“叶子节点”，供其他模块引用；
- 仅放置类型别名、Enum 等通用定义，避免引入具体实现类以防循环依赖。
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Union

import numpy as np
import torch

TensorType = Union[np.ndarray, torch.Tensor]
Backend = Literal["numpy", "torch"]
PhysicalUnit = Literal["mm", "cm", "normalized"]


class GeometryType(Enum):
    """CT 成像几何类型。"""

    PARALLEL = "parallel"
    FANBEAM = "fanbeam"
    CONEBEAM = "conebeam"


class ReconstructionMethod(Enum):
    """重建算法类型。"""

    FBP = "fbp"
    FDK = "fdk"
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
    "TensorType",
    "Backend",
    "PhysicalUnit",
    "GeometryType",
    "ReconstructionMethod",
    "FilterType",
]

