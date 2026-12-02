"""Base interface for reconstruction algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import nn

from tactomo.core import TensorType

from ..components.projectors import ProjectionOperator
from ..types import ReconstructionMethod


class ReconstructionAlgorithm(ABC, nn.Module):
    """Reconstruction module with a shared projector and geometry."""

    def __init__(self, projector: ProjectionOperator):
        super().__init__()
        self.projector = projector
        self.geometry = projector.geometry

    def forward(self, sinogram: TensorType) -> TensorType:
        return self.reconstruct(sinogram)

    @abstractmethod
    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """Recover an image or volume from a set of line integrals."""

    def validate_compatibility(self, method: ReconstructionMethod) -> None:
        compatible_methods = self.geometry.get_compatible_methods()
        if method not in compatible_methods:
            choices = ", ".join(method.value for method in compatible_methods)
            raise ValueError(
                f"{method.value} is incompatible with {self.geometry.get_type().value} geometry. "
                f"Supported methods are {choices}."
            )
