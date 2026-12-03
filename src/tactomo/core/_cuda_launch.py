"""Launch a CuPy kernel on PyTorch's current stream with tensor pointers."""

import numpy as np


class _StreamRef:
    def __init__(self, pointer):
        self.pointer = pointer

    def __cuda_stream__(self):
        return 0, self.pointer


def launch_raw(cupy, kernel, stream, grid, block, tensors, scalars):
    for tensor in tensors:
        tensor.record_stream(stream)
    packed = tuple(np.uint64(tensor.data_ptr()) for tensor in tensors) + scalars
    if stream.cuda_stream == 0:
        launch_stream = cupy.cuda.Stream.null
    elif hasattr(cupy.cuda.Stream, "from_external"):
        launch_stream = cupy.cuda.Stream.from_external(_StreamRef(stream.cuda_stream))
    else:
        launch_stream = cupy.cuda.ExternalStream(stream.cuda_stream, stream.device_index)
    kernel(grid, block, packed, stream=launch_stream)
