"""Reconstruction algorithm base classes."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn

from ..components.projectors import ProjectionOperator
from ..types import ReconstructionMethod, TensorType

class ReconstructionAlgorithm(ABC, nn.Module):
    """重建算法基类"""

    def __init__(self, projector: ProjectionOperator):
        super().__init__()
        self.projector = projector
        self.geometry = projector.geometry

    @abstractmethod
    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """重建"""
        pass

    def validate_compatibility(self, method: ReconstructionMethod):
        """验证算法与几何的兼容性"""
        compatible_methods = self.geometry.get_compatible_methods()
        if method not in compatible_methods:
            raise ValueError(
                f"{method.value} is not compatible with {self.geometry.get_type().value} geometry. "
                f"Compatible methods: {[m.value for m in compatible_methods]}"
            )


