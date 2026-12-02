"""Common callable contract for imaging systems and their linear subset."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from torch import nn

_Scene = TypeVar("_Scene")
_Measurements = TypeVar("_Measurements")


class ImagingSystem(nn.Module, ABC, Generic[_Scene, _Measurements]):
    """A PyTorch module that simulates measurements from a modality's scene."""

    @abstractmethod
    def simulate(self, image: _Scene) -> _Measurements:
        """Generate measurements using this system's acquisition model."""
        raise NotImplementedError

    def forward(self, image: _Scene) -> _Measurements:
        return self.simulate(image)


class LinearImagingSystem(ImagingSystem[_Scene, _Measurements], ABC):
    """An imaging system whose discrete acquisition has a matched adjoint."""

    @abstractmethod
    def adjoint(self, measurements: _Measurements) -> _Scene:
        """Apply the transpose for real inputs or the Hermitian adjoint for complex inputs."""
        raise NotImplementedError
