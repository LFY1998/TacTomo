"""
重建算法的配置（纯数据对象）。

注意：
- Config 仅负责“参数承载”，不应引用具体算法类；
- 这样能有效避免拆分文件后出现循环引用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from ..types import FilterType


@dataclass
class ReconstructionConfig:
    """CTSimulator 重建配置基类（多态 dataclass）。

    设计目标：
    - 通过 Config 的具体子类来区分重建方法（FBP/FDK/OS-SART 等），避免 CTSimulator 入口出现大量散乱参数；
    - 解析重建（FBP/FDK）仅暴露少量必要参数；迭代重建（OS-SART）集中管理迭代/子集等参数。
    """


@dataclass
class FBPConfig(ReconstructionConfig):
    """FBP 重建配置。

    Attributes:
        filter_type: 1D 滤波类型（Ramp/Shepp-Logan 等）。
    """

    filter_type: FilterType = FilterType.RAMP


@dataclass
class FDKConfig(ReconstructionConfig):
    """FDK 重建配置（锥束）。"""

    filter_type: FilterType = FilterType.RAMP


@dataclass
class OSSARTConfig(ReconstructionConfig):
    """标准 OS-SART（含 R/C 两个归一化）配置。

    更新形式：
        x <- x + λ * C * A^T * R * (b - A x)

    - R：行归一化（每条射线除以 A(1)）
    - C：列归一化/灵敏度图（每个像素除以 A^T(1)）
    """

    max_iterations: int = 75
    tolerance: float = 1e-7
    relaxation: float = 2.0

    n_subsets: int = 15
    subset_mode: Literal["interleaved", "contiguous"] = "interleaved"

    adaptive_subset_size: bool = False
    target_subset_size: int = 36

    relaxation_decay: float = 0.999
    relaxation_min: float = 0.5

    shuffle_subsets: bool = True
    shuffle_seed: Optional[int] = 1

    def __post_init__(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}.")
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}.")
        if self.relaxation < 0.0:
            raise ValueError(f"relaxation must be non-negative, got {self.relaxation}.")
        if self.n_subsets <= 0:
            raise ValueError(f"n_subsets must be positive, got {self.n_subsets}.")
        if self.subset_mode not in ("interleaved", "contiguous"):
            raise ValueError(f"subset_mode must be 'interleaved' or 'contiguous', got {self.subset_mode!r}.")
        if self.target_subset_size <= 0:
            raise ValueError(
                f"target_subset_size must be positive, got {self.target_subset_size}."
            )
        if self.relaxation_decay <= 0.0:
            raise ValueError(
                f"relaxation_decay must be positive, got {self.relaxation_decay}."
            )
        if self.relaxation_min < 0.0:
            raise ValueError(
                f"relaxation_min must be non-negative, got {self.relaxation_min}."
            )


__all__ = [
    "ReconstructionConfig",
    "FBPConfig",
    "FDKConfig",
    "OSSARTConfig",
]

