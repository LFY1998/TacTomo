"""Device and block planning shared by linear systems and slab reconstruction."""

from dataclasses import dataclass
from itertools import islice
from numbers import Integral

import torch

from .execution import ExecutionConfig


def positive_size(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def resolve_devices(devices, default):
    if devices is None:
        devices = (default,)
    if isinstance(devices, (str, torch.device)):
        devices = (devices,)
    result = []
    for item in devices:
        if not isinstance(item, (str, torch.device)):
            raise TypeError("Use device names such as 'cpu' or 'cuda:0'.")
        device = ExecutionConfig(device=item).resolve_device()
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable.")
            index = device.index if device.index is not None else torch.cuda.current_device()
            if index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {index} is unavailable.")
            device = torch.device("cuda", index)
        else:
            device = torch.device("cpu")
        if device in result:
            raise ValueError(f"Duplicate device {device}.")
        result.append(device)
    if not result or (len(result) > 1 and any(d.type == "cpu" for d in result)):
        raise ValueError("Choose one CPU or one or more distinct CUDA devices.")
    return tuple(result)


def available_bytes(device):
    """Estimate reusable CUDA memory within the process limit."""
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    free += max(0, torch.cuda.memory_reserved(device) - allocated)
    fraction = getattr(torch.cuda.memory, "get_per_process_memory_fraction", None)
    if fraction is not None:
        free = min(free, int(total * fraction(device)) - allocated)
    return max(0, free)


def budget_bytes(devices, requested):
    budget = None if requested is None else positive_size(requested, "workspace_bytes")
    for device in devices:
        if device.type == "cuda":
            free = int(available_bytes(device) * 0.75)
            budget = free if budget is None else min(budget, free)
    return budget


@dataclass(frozen=True)
class PartitionPlan:
    """One ordered, non-overlapping partition of a named axis.

    The byte estimate covers the indicated working tensors per device,
    excluding caller storage, the assembled output and kernel internals.
    """

    axis: str
    size: int
    chunk_size: int
    devices: tuple[torch.device, ...]
    workspace_bytes: int | None
    estimated_bytes: int

    def __len__(self):
        return (self.size + self.chunk_size - 1) // self.chunk_size

    def __iter__(self):
        for index, start in enumerate(range(0, self.size, self.chunk_size)):
            yield self.devices[index % len(self.devices)], slice(start, min(start + self.chunk_size, self.size))


def plan_blocks(axis, size, devices, chunk_size, budget, *, fixed, per_item):
    limit = (size + len(devices) - 1) // len(devices)
    if chunk_size is not None:
        limit = min(limit, positive_size(chunk_size, "chunk_size"))
    if budget is not None:
        limit = min(limit, (budget - fixed) // per_item)
        if limit < 1 and size:
            raise ValueError(f"One {axis} block needs at least {fixed + per_item} bytes, got {budget}.")
    limit = max(1, limit)
    return PartitionPlan(axis, size, limit, devices, budget, fixed + per_item * limit if size else 0)


def waves(plan, compute):
    """Enqueue one operation per GPU before consuming the first result."""
    pairs = iter(plan)
    while True:
        wave = []
        for device, part in islice(pairs, len(plan.devices)):
            wave.append((part, compute(device, part)))
        if not wave:
            break
        yield from wave
        del wave
