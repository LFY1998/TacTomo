"""Differentiate fixed linear operators using their supplied adjoints."""

import inspect
from dataclasses import dataclass

import torch


class MatchedLinearTransform(torch.autograd.Function):
    """Apply a fixed operator whose evaluate method implements both directions."""

    @staticmethod
    def forward(data, operator, transpose):
        return operator.evaluate(data, transpose)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, ctx.operator, ctx.transpose = inputs
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return None, None, None
        return MatchedLinearTransform.apply(gradient, ctx.operator, not ctx.transpose), None, None

    @staticmethod
    def jvp(ctx, direction, _operator, _transpose):
        return None if direction is None else MatchedLinearTransform.apply(direction, ctx.operator, ctx.transpose)

    @staticmethod
    def vmap(info, in_dims, data, operator, transpose):
        batch = in_dims[0]
        if batch is None:
            return MatchedLinearTransform.apply(data, operator, transpose), None
        return MatchedLinearTransform.apply(data.movedim(batch, 0), operator, transpose), 0


# Autograd binds this fixed signature on every forward, JVP and backward.
MatchedLinearTransform.forward.__signature__ = inspect.signature(MatchedLinearTransform.forward)


def compressed_rows(matrix):
    """Pack a fixed coalesced operator on-device with the smallest safe index dtype."""
    rows, columns = matrix.indices()
    dtype = torch.int32 if max(matrix.shape[1], matrix._nnz()) < 2**31 else torch.int64
    offsets = rows.new_zeros(matrix.shape[0] + 1, dtype=dtype)
    offsets[1:] = torch.bincount(rows, minlength=matrix.shape[0]).cumsum(0, dtype=dtype)
    # The values view otherwise keeps the entire COO index buffer alive.
    values = matrix.values().detach()
    return torch.sparse_csr_tensor(offsets, columns.to(dtype=dtype), values, size=matrix.shape)


@dataclass(frozen=True)
class SparseMatrixPair:
    """Fixed sparse operator and its transpose acting on the last input axis."""

    matrix: torch.Tensor
    matrix_transpose: torch.Tensor

    def __deepcopy__(self, memo):
        # CSR tensors cannot be deep-copied through untyped_storage().
        return type(self)(self.matrix.clone(), self.matrix_transpose.clone())

    @classmethod
    def from_coalesced(cls, matrix):
        return cls(compressed_rows(matrix), compressed_rows(matrix.transpose(0, 1).coalesce()))

    def to(self, device):
        return SparseMatrixPair(self.matrix.to(device), self.matrix_transpose.to(device))

    def evaluate(self, data, transpose):
        matrix = self.matrix_transpose if transpose else self.matrix
        with torch.autocast(device_type=data.device.type, enabled=False):
            columns = data.reshape(-1, matrix.shape[1]).T.contiguous()
            result = torch.sparse.mm(matrix, columns).T
        return result.reshape(*data.shape[:-1], matrix.shape[0])
