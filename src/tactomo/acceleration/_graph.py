"""CUDA graphs sharing immutable calibration but no writable storage."""

from functools import lru_cache
from threading import Lock
from weakref import finalize

import torch


# PyTorch's allocator reuses eager warm-up blocks on their original stream.
# Concurrent graph construction is serialized. Replays use the caller's stream.
_capture_lock = Lock()


@lru_cache(maxsize=None)
def _capture_stream(device):
    return torch.cuda.Stream(device=device)


def _determinism():
    return torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()


class CaptureUnavailable(RuntimeError):
    """A valid eager operation could not run under stream capture."""


class _Direction:
    def __init__(self, operation, shape, result_shape, device, dtype, stream):
        self.source = torch.zeros(shape, device=device, dtype=dtype)
        # Warm cuFFT, cuSPARSE, NVRTC and any fixed trajectory plans on the
        # capture stream. Nothing from this loop is part of the replay graph.
        for _ in range(3):
            value = operation(self.source)
        if not (
            isinstance(value, torch.Tensor) and value.layout == torch.strided and value.device == device
            and value.dtype == dtype and tuple(value.shape) == result_shape
        ):
            raise ValueError("Output shape, dtype or device disagrees with the declared linear system.")
        del value
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        # Use independent graph pools. Forward and backward can be called
        # repeatedly and in any order. No global allocator cache flush.
        try:
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self.result = operation(self.source)
            finally:
                graph.capture_end()
        except RuntimeError as exc:
            # Only classify actual capture failures. Shape errors and
            # unrelated kernel faults should never silently switch execution.
            if "captur" not in str(exc).lower():
                raise
            raise CaptureUnavailable(str(exc)) from exc
        self.graph = graph

    def run(self, data):
        self.source.copy_(data)
        self.graph.replay()
        # The caller can keep results across later forwards and backwards.
        return self.result.clone()


class GraphSet:
    """Serialize access to fixed addresses across host threads and CUDA streams."""

    def __init__(self, model, directions, dtype):
        self._lock = Lock()
        self.device = torch.device("cuda", torch.cuda.current_device()) if model.device.index is None else model.device
        self._deterministic = _determinism()
        with _capture_lock, torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            stream = _capture_stream(torch.cuda.current_device())
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._graphs = tuple(
                    _Direction(operation, source, result, self.device, dtype, stream)
                    for operation, source, result in directions
                )
                self._event = stream.record_event()
                self._stream = stream
        # A caller can discard its last handle before asynchronous replay
        # finishes. Protect graph-private allocations even without a with block.
        self._finish = finalize(self, self._event.synchronize)
        self._finish.atexit = False
        # Kernels reference external tensors, including the interpolation
        # tables and CSR matrices. Keep them alive for the entire graph lifetime.
        self._model = model

    def evaluate(self, data, transpose):
        with self._lock, torch.cuda.device(self.device):
            if self._graphs is None:
                raise RuntimeError("The execution plan is closed.")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Use the original system inside another CUDA graph capture.")
            if _determinism() != self._deterministic:
                raise RuntimeError("Determinism policy changed. Prepare a new execution plan.")
            stream = torch.cuda.current_stream()
            if stream != self._stream:
                stream.wait_event(self._event)
            graph = self._graphs[transpose]
            try:
                # MatchedLinearTransform.vmap prepends mapped axes. Replay each
                # fixed batch separately instead of broadcasting into the buffer.
                extra = data.ndim - graph.source.ndim
                if extra > 0:
                    prefix = data.shape[:extra]
                    if not data.numel():
                        return data.new_empty((*prefix, *graph.result.shape))
                    outputs = [self._run(graph, x) for x in data.flatten(0, extra - 1)]
                    return torch.stack(outputs).reshape(*prefix, *graph.result.shape)
                return self._run(graph, data)
            finally:
                self._event.record(stream)
                self._stream = stream

    def _run(self, graph, data):
        return graph.run(data)

    def close(self):
        with self._lock:
            if self._graphs is not None:
                self._finish()
                self._graphs = None
                self._model = None


class GraphPair(GraphSet):
    def __init__(self, model, image, measurement, dtype):
        super().__init__(model, (
            (model, image, measurement),
            (model.adjoint, measurement, image),
        ), dtype)
