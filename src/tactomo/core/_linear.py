"""Differentiate fixed linear operators using their supplied adjoints."""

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


def compressed_rows(matrix):
    """Pack coalesced sparse rows on the input device using the smallest safe index dtype."""
    rows, columns = matrix.indices()
    dtype = torch.int32 if max(matrix.shape[1], matrix._nnz()) < 2**31 else torch.int64
    offsets = rows.new_zeros(matrix.shape[0] + 1, dtype=dtype)
    offsets[1:] = torch.bincount(rows, minlength=matrix.shape[0]).cumsum(0, dtype=dtype)
    return torch.sparse_csr_tensor(offsets, columns.to(dtype=dtype), matrix.values(), size=matrix.shape)
