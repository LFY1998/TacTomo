"""Chunked row interpolation with a single accumulator for the helical adjoint."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from tactomo.core._linear import MatchedLinearTransform


class RayStencil(NamedTuple):
    indices: torch.Tensor
    weights: torch.Tensor

    def sample(self, data: torch.Tensor) -> torch.Tensor:
        dtype = torch.float64 if data.dtype == torch.float64 else torch.float32
        if data.is_contiguous():
            values = data.flatten(-3).index_select(-1, self.indices.flatten()).unflatten(-1, self.indices.shape)
        else:
            # Avoid materializing a full contiguous scan when e.g. an AVU
            # acquisition was transposed to AUV at the API boundary.
            nu, nv = data.shape[-2:]
            rays = self.indices // nv
            values = data[..., rays // nu, rays % nu, self.indices % nv]
        return (values * self.weights.to(dtype)).sum(dim=-1).to(data.dtype)


class HelicalInterpolation:
    """Fixed linear part of a rebin, including any auxiliary axial planes.

    A separate index_select backward for every block would repeatedly allocate
    and add dense (A,U,V) tensors. The transpose scatters into one buffer.
    """

    def __init__(self, source_shape: tuple[int, int, int], stencils: tuple[RayStencil, ...]):
        self.source_shape = source_shape
        self.stencils = stencils
        self.lengths = tuple(len(stencil.indices) for stencil in stencils)

    def __call__(self, data: torch.Tensor) -> tuple[torch.Tensor, ...]:
        projected = MatchedLinearTransform.apply(data, self, False)
        return projected.split(self.lengths, dim=-1)

    def evaluate(self, data: torch.Tensor, transpose: bool) -> torch.Tensor:
        if not transpose:
            return torch.cat([stencil.sample(data) for stencil in self.stencils], dim=-1)

        dtype = torch.float64 if data.dtype == torch.float64 else torch.float32
        gradient = data.new_zeros((*data.shape[:-1], math.prod(self.source_shape)), dtype=dtype)
        for stencil, block in zip(self.stencils, data.split(self.lengths, dim=-1)):
            contributions = block[..., None] * stencil.weights.to(dtype)
            gradient.index_add_(-1, stencil.indices.flatten(), contributions.flatten(-2))
        return gradient.to(data.dtype).unflatten(-1, self.source_shape)
