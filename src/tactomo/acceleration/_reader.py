"""One bounded host read ahead of a partitioned operator."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import torch

from ..core import BlockSource


def region(array, axis, part):
    key = [slice(None)] * array.ndim
    key[axis] = part
    return array[tuple(key)]


@contextmanager
def block_reader(plan, sources, *, prefetch):
    """Read fixed sources in plan order, staging one future CPU block.

    Each entry is (data, axis). A None axis denotes shared, broadcast values.
    Tensor slicing and all operations on CUDA tensors stay on the caller's
    stream. Only explicit fixed CPU block readers run on the worker.
    """
    lazy = [i for i, (data, _) in enumerate(sources) if isinstance(data, BlockSource)]
    threaded = prefetch and bool(lazy) and len(plan) > 1
    pin = threaded and plan.devices[0].type == "cuda"
    shared = {}
    events = {}

    @torch.no_grad()
    def load(part):
        blocks = {}
        for i in lazy:
            data, axis = sources[i]
            if axis is None:
                if i not in shared:
                    shared[i] = data[()]
                value = shared[i]
            else:
                value = data._block((slice(None),) * axis + (part,), pin=pin)
            blocks[i] = value
        return blocks

    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="tactomo-read")
          if threaded else nullcontext()) as pool:
        parts = iter(plan)

        def submit():
            item = next(parts, None)
            return pool.submit(load, item[1]) if item is not None else None

        future = submit() if threaded else None

        def read(device, part):
            nonlocal future
            if future is None:
                values = load(part) if lazy else {}
            else:
                values = future.result()
                future = submit()
            if pin and device in events:
                # Bound outstanding pinned copies even if CUDA lags the host.
                events[device].synchronize()
            for i, (data, axis) in enumerate(sources):
                if i not in values:
                    values[i] = data if axis is None else region(data, axis, part)
                elif pin and axis is not None and values[i].is_pinned():
                    values[i] = values[i].to(device, non_blocking=True)
            if pin:
                events[device] = torch.cuda.current_stream(device).record_event()
            return tuple(values[i] for i in range(len(sources)))

        try:
            yield read
        finally:
            if future is not None:
                future.cancel()
