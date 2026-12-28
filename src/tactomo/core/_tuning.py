"""Opt-in timing of equivalent CUDA launches, shared by imaging modalities."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from statistics import median
import tempfile
from threading import Lock

import torch

from ._cuda_sources import OPTIONS, source_bytes


@dataclass(frozen=True)
class TuningResult:
    """One decision. Timings are (configuration, median milliseconds) pairs."""

    kernel: str
    shape: tuple[int, ...]
    device: torch.device
    configuration: dict[str, int]
    source: str
    timings_ms: tuple[tuple[dict[str, int], float], ...]


_ACTIVE = ContextVar("tactomo_autotune", default=None)
_RECENT = OrderedDict()
_LOCK = Lock()


@contextmanager
def autotune(*, refresh: bool = False):
    """Measure CUDA launch variants encountered in this scope, once per shape.

    Yield a list of TuningResult records. Use representative inputs before
    training and before prepare(). Each timed operation synchronizes its own
    stream. Backward runs on the calling thread for this scope, so gradient
    kernels can also participate. Existing choices are reused unless
    refresh=True. Ordinary calls never benchmark.
    """
    if type(refresh) is not bool:
        raise TypeError("refresh must be a boolean")
    results = []
    token = _ACTIVE.set((refresh, results, {}))
    try:
        # CUDA autograd worker threads do not inherit the caller's ContextVar.
        with torch.autograd.grad_mode.set_multithreading_enabled(False):
            yield results
    finally:
        _ACTIVE.reset(token)


@lru_cache(maxsize=32)
def _identity(module, device):
    props = torch.cuda.get_device_properties(device)
    source = hashlib.sha256(source_bytes(module)).hexdigest()
    return (module, source, OPTIONS, torch.__version__, torch.version.cuda, props.name,
            props.major, props.minor, props.multi_processor_count,
            os.getenv("TACTOMO_CUDA_BACKEND", "auto"), os.getenv("TACTOMO_CUDA_IMAGE_DIR"))


def _path(key):
    module, name, device, shape, choices = key
    signature = (2, name, _identity(module, device), shape, choices)
    digest = hashlib.sha256(repr(signature).encode()).hexdigest()
    root = os.getenv("TACTOMO_CACHE_DIR")
    if not root:
        root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "tactomo"
    return Path(root) / "tuning" / (digest + ".json")


def _read(key):
    try:
        with _path(key).open("rb") as file:
            data = file.read(32)
        if len(data) == 32 or not data.isdigit():
            return None
        decision = int(data)
        # Never pass values from disk as launch parameters. Accept only an
        # index into the safe candidates for this exact hardware and shape.
        if 0 <= decision < len(key[-1]):
            return decision
    except (OSError, ValueError):
        pass
    return None


def _save(key, decision):
    path = _path(key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            file = Path(directory) / "index"
            file.write_text(str(decision), encoding="ascii")
            file.replace(path)
        return True
    except OSError:
        return False


def _remember(key, choice):
    _RECENT[key] = choice
    _RECENT.move_to_end(key)
    if len(_RECENT) > 256:
        _RECENT.popitem(last=False)


def _measure(choices, run):
    # Only the caller's private result buffer may be overwritten. Compile
    # all variants before measuring, then rotate the order to limit bias.
    for choice in choices:
        run(choice)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5 * len(choices) + 1)]
    samples = [[] for _ in choices]
    events[0].record()
    for i, event in enumerate(events[1:]):
        index = (i + i // len(choices)) % len(choices)
        run(choices[index])
        event.record()
        samples[index].append((events[i], event))
    events[-1].synchronize()
    return tuple(median(a.elapsed_time(b) for a, b in sample) for sample in samples)


def _winner(times):
    # Slight differences in clocks or launch order can reverse a narrow
    # win on the next process. Keep the hardware policy in that range.
    fastest = min(range(len(times)), key=times.__getitem__)
    return fastest if times[fastest] < 0.92 * times[0] else 0


def select(module, name, device, shape, choices, run):
    """Select from hashable named tuples. The first is the untuned policy."""
    if len(choices) == 1:
        return choices[0]
    active = _ACTIVE.get()
    key = (module, name, device, shape, choices)
    # Fast path including graph replay preparation. No event or filesystem
    # activity on a warm dispatch. A miss is also memoized.
    if active is None:
        try:
            return choices[_RECENT[key] or 0]
        except KeyError:
            pass
    else:
        refresh, results, selected = active
        if key in selected:
            return choices[selected[key]]
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return choices[_RECENT.get(key) or 0]
        with _LOCK:
            if key not in _RECENT:
                _remember(key, _read(key))
            index = _RECENT[key]
        if active is None:
            return choices[index or 0]
        source, timings = "cache", ()
        if refresh or index is None:
            times = _measure(choices, run)
            index = _winner(times)
            timings = tuple((c._asdict(), t) for c, t in zip(choices, times))
            with _LOCK:
                source = "measured" if _save(key, index) else "memory"
                _remember(key, index)
        results.append(TuningResult(name, shape, device, choices[index]._asdict(), source, timings))
        selected[key] = index
        return choices[index]
