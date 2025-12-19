"""
Taichi runtime initialization helpers.

Why this exists:
- Taichi requires `ti.init()` before kernels are defined/executed.
- `ti.init()` is not re-entrant; calling it twice will raise.
- Taichi 1.7.x does not provide `ti.is_initialized()`, so we inspect runtime state.

This module intentionally depends only on Taichi (no torch), so that `ct_sim.kernels`
stays free of PyTorch dependencies.
"""

from __future__ import annotations

import taichi as ti
import taichi.lang.impl as impl


def is_taichi_initialized() -> bool:
    """Return whether Taichi runtime has been initialized in this process."""
    return impl.get_runtime().prog is not None


def ensure_taichi_initialized() -> None:
    """Initialize Taichi once with a CUDA-first, CPU-fallback strategy."""
    if is_taichi_initialized():
        return

    try:
        ti.init(arch=ti.cuda, default_fp=ti.f32)
    except Exception:
        # Keep consistent with the legacy behavior: CPU fallback to ensure usability.
        ti.init(arch=ti.cpu, default_fp=ti.f32)


__all__ = [
    "is_taichi_initialized",
    "ensure_taichi_initialized",
]

