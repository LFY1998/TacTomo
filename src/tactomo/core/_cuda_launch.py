"""Optional CUDA kernels using PyTorch-owned storage and streams."""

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


class _CuPyKernel:
    """Use the same launch contract as a kernel loaded by the CUDA driver."""

    def __init__(self, cupy, kernel):
        self.cupy = cupy
        self.kernel = kernel

    def launch(self, stream, grid, block, tensors, scalars):
        with self.cupy.cuda.Device(stream.device_index):
            launch_raw(self.cupy, self.kernel, stream, grid, block, tensors, scalars)


def optional_kernels(module, device_index, names, *, templates=False, required=False):
    """Resolve a complete set on one device, or let the caller use PyTorch.

    A missing optional JIT dependency can prevent compilation. Driver errors
    and errors from an actual launch must always reach the caller.
    """
    from ._cuda_driver import get_kernel
    from ._cuda_sources import OPTIONS, source_bytes

    kernels = {}
    for key, name in names.items():
        kernel = get_kernel(module, name, device_index)
        if kernel is None:
            break
        kernels[key] = kernel
    else:
        return kernels

    try:
        import cupy
    except (ImportError, OSError) as exc:
        if required:
            from ._cuda_driver import load_module

            reason = load_module(module, device_index)[2]
            raise RuntimeError(
                f"{module} has no CUDA compiler available ({reason}). "
                "Check the NVRTC runtime for this PyTorch installation or install matching CuPy."
            ) from exc
        return None
    code = source_bytes(module).decode()
    expressions = tuple(names.values()) if templates else None
    try:
        with cupy.cuda.Device(device_index):
            raw = cupy.RawModule(code=code, options=OPTIONS, name_expressions=expressions)
            return {key: _CuPyKernel(cupy, raw.get_function(name)) for key, name in names.items()}
    except (OSError, RuntimeError):
        if required:
            raise
        # Importing CuPy can succeed even when its NVRTC libraries are missing.
        return None
