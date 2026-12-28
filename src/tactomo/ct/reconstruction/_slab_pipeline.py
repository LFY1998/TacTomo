"""Bounded asynchronous CPU/CUDA transfers for independent FDK slabs."""

from collections import deque
from contextlib import ExitStack
import math
from threading import Lock

import torch

from ._fdk_streaming import _MAX_PINNED_UPLOAD_BYTES, _to_compute, _try_pinned_buffers


_MIN_PIPELINE_BYTES = 16 << 20
_MAX_PINNED_RESULT_BYTES = 256 << 20


def use_pipeline(data, target, devices, output_bytes):
    # Keep tensor subclasses and differentiable data on the original stream
    # to preserve custom dispatch and the stream owning the backward graph.
    return (
        target.type == "cpu" and data.device.type == "cpu" and devices[0].type == "cuda"
        and not data.requires_grad and (not isinstance(data, torch.Tensor) or type(data) is torch.Tensor)
        and (output_bytes >= _MIN_PIPELINE_BYTES or data.numel() * 4 >= _MIN_PIPELINE_BYTES)
        and data.numel() > 0
    )


class ViewUpload:
    """One in-flight view group with an independent DMA stream.

    The raw device input can be overwritten as soon as filtering is done.
    Backprojection reads only filtered data and can run during the next DMA.
    """

    def __init__(self, shape, stream):
        self.stream = stream
        self.compute = torch.cuda.current_stream(stream.device)
        count = math.prod(shape)
        self.host, = _try_pinned_buffers(min(count, _MAX_PINNED_UPLOAD_BYTES // 4), 1, stream.device)
        if self.host is not None:
            self.buffer = torch.empty(shape, device=stream.device, dtype=torch.float32)
            # Also protect the raw buffer if an exception interrupts upload
            # before the consumer can wait on its completion event.
            self.buffer.record_stream(stream)
            stream.wait_stream(self.compute)
            self.done = torch.cuda.Event()
            self.busy = False

    def upload(self, source):
        if self.host is None:
            return _to_compute(source, self.stream.device)
        result = self.buffer[:source.shape[0]]
        # Stage complete detector windows, including for transposed inputs.
        # Do not materialize a contiguous copy of a strided host view group.
        views = self.host.numel() // math.prod(source.shape[1:])
        if views == 0:
            result.copy_(source)
            return result
        with torch.cuda.stream(self.stream):
            for block, target in zip(source.split(views), result.split(views)):
                if self.busy:
                    self.done.synchronize()
                host = self.host[:block.numel()].view(block.shape)
                host.copy_(block)
                target.copy_(host, non_blocking=True)
                self.done.record(self.stream)
                self.busy = True
        self.compute.wait_event(self.done)
        return result

    def filtered(self):
        if self.host is not None:
            self.stream.wait_stream(self.compute)


def _download(result):
    if result.numel() * result.element_size() <= _MAX_PINNED_RESULT_BYTES:
        host, = _try_pinned_buffers(result.numel(), 1, result.device)
        if host is not None:
            # Each yielded tensor owns its CPU storage. Consumers may retain
            # or mutate earlier slabs without racing the producer.
            host = host.view(result.shape)
            host.copy_(result, non_blocking=True)
            return host
    return result.cpu()


# PyTorch's caching allocator prefers the original allocation stream. A
# fresh pair per iterator can strand a whole workspace on every stream.
# Keep at most one idle pair per GPU. Concurrent or nested iterators must
# lease distinct pairs and never wait for another iterator to release one.
_idle = {}
_lock = Lock()


def _streams(device):
    with _lock:
        pair = _idle.pop(device, None)
    if pair is None:
        pair = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    pair[0].wait_stream(torch.cuda.current_stream(device))
    return pair


def pipeline(blocks, compute):
    """Deliver in order while at most one slab is prefetched per GPU."""
    parts = iter(blocks)
    queue = deque()
    streams = {}

    def submit():
        item = next(parts, None)
        if item is None:
            return
        device, part = item
        worker, transfer = streams[device]
        with torch.cuda.device(device), torch.cuda.stream(worker):
            host = _download(compute(device, part, transfer))
            queue.append((part, host, worker.record_event()))

    try:
        for device in blocks.devices:
            streams[device] = _streams(device)
            submit()
        while queue:
            part, host, ready = queue.popleft()
            ready.synchronize()
            submit()
            yield part, host
            del host
    finally:
        # Finish transfers on early stop or a read error before releasing
        # pinned staging storage. Never synchronize unrelated streams.
        with ExitStack() as drain:
            for worker, transfer in streams.values():
                drain.callback(worker.synchronize)
                drain.callback(transfer.synchronize)
        # Never return a failed stream. The next acquisition also waits
        # for its own caller's angle tables, regardless of host thread.
        with _lock:
            for device, pair in streams.items():
                _idle.setdefault(device, pair)
