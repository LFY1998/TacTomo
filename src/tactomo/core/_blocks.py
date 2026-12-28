"""Explicit, read-only array access for acquisitions larger than memory."""

from __future__ import annotations

from collections.abc import Callable
from math import prod
from numbers import Integral
from threading import Lock

import numpy as np
import torch

from .spec import TensorSpec, _sizes
from .tensors import as_tensor
from .types import TensorType


class BlockSource:
    """An acquisition with an explicit shape and a CPU reader.

    The reader receives a tuple of nonnegative integers and unit-stride
    slices. It must return only the requested region, in the same order,
    backed by stable storage. Calls on a source are serialized. Keep the
    file open and its content fixed for the entire operation.
    """

    device = torch.device("cpu")
    requires_grad = False

    def __init__(self, shape, read: Callable[[tuple], TensorType], *, dtype=torch.float32):
        self._shape = _sizes(shape, "shape", 0)
        if not self._shape:
            raise ValueError("A block source needs at least one axis.")
        if not callable(read):
            raise TypeError("read must accept an index tuple.")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype.")
        self._dtype = dtype
        self._read = read
        self._lock = Lock()

    @classmethod
    def from_array(cls, array):
        """Wrap a CPU array, memory map or sliceable dataset without reading it."""
        if isinstance(array, torch.Tensor):
            if (array.requires_grad or array.device.type != "cpu"
                    or torch.autograd.forward_ad.unpack_dual(array).tangent is not None):
                raise ValueError("Expected a fixed CPU tensor.")
            dtype = array.dtype
        else:
            if not all(hasattr(array, key) for key in ("shape", "dtype", "__getitem__")):
                raise TypeError("Expected a sliceable array with shape and dtype.")
            dtype = torch.from_numpy(np.empty((), dtype=np.dtype(array.dtype).newbyteorder("="))).dtype
        return cls(array.shape, array.__getitem__, dtype=dtype)

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return prod(self.shape)

    def __getitem__(self, index):
        return self._block(index)

    def _block(self, index, *, pin=False):
        if not isinstance(index, tuple):
            index = (index,)
        if len(index) > self.ndim:
            raise IndexError("Too many indices for a block source.")
        key, expected = [], []
        for item, size in zip(index + (slice(None),) * (self.ndim - len(index)), self.shape):
            if isinstance(item, Integral) and not isinstance(item, bool):
                if not 0 <= item < size:
                    raise IndexError("Block index out of range.")
                key.append(int(item))
            elif isinstance(item, slice) and item.step in (None, 1):
                start, stop, _ = item.indices(size)
                key.append(slice(start, stop))
                expected.append(max(0, stop - start))
            else:
                raise IndexError("Use nonnegative integers or unit-stride slices.")
        with self._lock:
            value = self._read(tuple(key))
            if isinstance(value, np.generic):
                value = np.asarray(value)
            # For a read-only mapping, copy straight into the CUDA staging
            # allocation. Going through as_tensor first would copy twice.
            stage = pin and prod(expected) * self.dtype.itemsize <= 64 << 20
            if stage and isinstance(value, np.ndarray) and value.shape == tuple(expected):
                native = value.dtype.newbyteorder("=")
                if torch.from_numpy(np.empty((), dtype=native)).dtype == self.dtype:
                    try:
                        host = torch.empty(expected, dtype=self.dtype, pin_memory=True, device="cpu")
                    except RuntimeError:
                        stage = False  # Locked pages unavailable, use ordinary CPU storage.
                    else:
                        np.copyto(host.numpy(), value, casting="equiv")
                        return host
            value = as_tensor(value)
            if (value.device.type != "cpu" or value.requires_grad or value.is_nested
                    or value.is_quantized or value.layout != torch.strided
                    or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):
                raise TypeError("The reader must return a fixed dense CPU array.")
            if value.shape != tuple(expected):
                raise ValueError(f"Expected block shape {tuple(expected)}, got {tuple(value.shape)}.")
            if value.is_complex() and not self.dtype.is_complex:
                raise TypeError("Cannot read complex measurements into a real block.")
            value = value.to(self.dtype)
            if stage:
                try:
                    return value.pin_memory()
                except RuntimeError:
                    pass
            return value

    def for_layout(self, layout, shape, *, batch_ndim, dtype):
        """Validate an acquisition and insert missing singleton batch axes lazily."""
        batch = TensorSpec(layout, shape).validate_shape(self, name="Measurements")
        if self.dtype.is_complex and not dtype.is_complex:
            raise TypeError("This system requires real-valued measurements.")
        if len(batch) > batch_ndim:
            raise ValueError("Too many batch axes.")
        pad = (1,) * (batch_ndim - len(batch))

        def read(key):
            first = len(batch)
            last = first + len(pad)
            block = self[key[:first] + key[last:]]
            # Integer indexing removes an axis. Sliced singleton axes remain.
            pos = sum(isinstance(k, slice) for k in key[:first])
            for item in key[first:last]:
                if isinstance(item, slice):
                    block = block.unsqueeze(pos).narrow(pos, 0, max(0, item.stop - item.start))
                    pos += 1
            return block

        return BlockSource((*batch, *pad, *shape), read, dtype=dtype)
