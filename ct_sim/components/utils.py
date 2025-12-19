"""Utilities: tensor conversion helpers and Taichi execution guards."""

from __future__ import annotations

import threading
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import taichi as ti
import torch

from ..taichi_runtime import ensure_taichi_initialized
from ..types import Backend, TensorType

ensure_taichi_initialized()

class TensorUtils:
    """张量工具类"""

    @staticmethod
    def to_backend(
        data: TensorType, backend: Backend, device: Optional[torch.device] = None
    ) -> TensorType:
        """转换到指定后端"""
        if backend == "torch":
            if isinstance(data, torch.Tensor):
                return data.to(device) if device else data
            else:
                tensor = torch.from_numpy(data)
                return tensor.to(device) if device else tensor
        else:
            if isinstance(data, torch.Tensor):
                return data.detach().cpu().numpy()
            else:
                return data

    @staticmethod
    def validate_shape(
        data: TensorType, expected_ndim: int, name: str = "tensor"
    ) -> None:
        """验证张量维度"""
        actual_ndim = data.ndim
        if actual_ndim != expected_ndim:
            raise ValueError(
                f"{name} expected {expected_ndim}D, got {actual_ndim}D with shape {data.shape}"
            )

    @staticmethod
    def ensure_batch(data: TensorType, backend: Backend) -> TensorType:
        """确保有batch维度"""
        if isinstance(data, torch.Tensor):
            ndim = data.ndim
            if ndim == 2:
                return data.unsqueeze(0).unsqueeze(0)
            elif ndim == 3:
                if data.shape[0] < 10:
                    return data.unsqueeze(0)
                else:
                    return data.unsqueeze(0).unsqueeze(0)
            elif ndim == 4:
                return data
            return data
        else:
            ndim = data.ndim
            if ndim == 2:
                return data[np.newaxis, np.newaxis, ...]
            elif ndim == 3:
                if data.shape[0] < 10:
                    return data[np.newaxis, ...]
                else:
                    return data[np.newaxis, np.newaxis, ...]
            elif ndim == 4:
                return data
            return data

    @staticmethod
    def remove_batch(data: TensorType, original_ndim: int) -> TensorType:
        """移除batch维度"""
        if isinstance(data, torch.Tensor):
            if original_ndim == 2:
                return data.squeeze(0).squeeze(0)
            elif original_ndim == 3:
                if data.ndim == 5:
                    return data.squeeze(0).squeeze(0)
                elif data.ndim == 4:
                    return data.squeeze(0)
            return data
        else:
            if original_ndim == 2:
                return data.squeeze(0).squeeze(0)
            elif original_ndim == 3:
                if data.ndim == 5:
                    return data.squeeze(0).squeeze(0)
                elif data.ndim == 4:
                    return data.squeeze(0)
            return data


class TaichiFieldManager:
    """
    Legacy: Taichi Field 管理器（Taichi 1.7+ 兼容版）。

    说明：
        当前主路径已迁移到 torch.Tensor <-> ti.ndarray 直连（不再依赖 ti.field/FieldsBuilder），
        因此本类仅保留用于历史脚本兼容（例如手动清理缓存）。
    """

    _fields = {}
    _builders = {}  # ✅ 存储 FieldsBuilder
    _cache_enabled = False  # ✅ 默认禁用缓存

    @classmethod
    def get_field(
        cls,
        shape: Tuple[int, ...],
        dtype=ti.f32,
        key_prefix: str = "",
        use_cache: bool = None,
    ) -> ti.field:
        """
        获取 Taichi field（支持强制不缓存，兼容 Taichi 1.7+）

        Args:
            shape: field 形状
            dtype: 数据类型
            key_prefix: 键前缀（必须唯一！）
            use_cache: 是否使用缓存（None=使用全局设置）
        """
        if use_cache is None:
            use_cache = cls._cache_enabled

        key = (key_prefix, shape, dtype)

        # ✅ 如果禁用缓存，直接创建新 field
        if not use_cache:
            builder = ti.FieldsBuilder()
            field = ti.field(dtype=dtype)
            builder.dense(
                ti.ijk if len(shape) == 3 else (ti.ij if len(shape) == 2 else ti.i),
                shape,
            ).place(field)
            snode_tree = builder.finalize()

            # ✅ 存储 builder 以便后续销毁
            cls._builders[id(field)] = snode_tree
            return field

        # 缓存逻辑（不推荐使用）
        if key not in cls._fields:
            builder = ti.FieldsBuilder()
            field = ti.field(dtype=dtype)
            builder.dense(
                ti.ijk if len(shape) == 3 else (ti.ij if len(shape) == 2 else ti.i),
                shape,
            ).place(field)
            snode_tree = builder.finalize()
            cls._fields[key] = field
            cls._builders[key] = snode_tree

        return cls._fields[key]

    @classmethod
    def destroy_field(cls, field):
        """销毁 field（Taichi 1.7+ 正确方法）"""
        try:
            field_id = id(field)
            if field_id in cls._builders:
                snode_tree = cls._builders[field_id]
                snode_tree.destroy()  # ✅ 使用 SNodeTree.destroy()
                del cls._builders[field_id]
        except Exception as e:
            pass  # 静默失败

    @classmethod
    def clear_cache(cls):
        """清理所有缓存的 fields"""
        # 销毁所有缓存的 SNodeTree
        for snode_tree in cls._builders.values():
            try:
                snode_tree.destroy()
            except:
                pass

        cls._fields.clear()
        cls._builders.clear()

        # 强制清理资源
        ti.sync()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc

        gc.collect()

    @classmethod
    def set_cache_mode(cls, enabled: bool):
        """设置缓存模式"""
        prev = cls._cache_enabled
        cls._cache_enabled = enabled
        # 仅在“从启用 -> 禁用”时清空，避免重复 clear 导致性能损失
        if prev and (not enabled):
            cls.clear_cache()


class TaichiMainThreadExecutor:
    """
    Taichi kernel 执行器（梯度模式推荐使用）。

    说明：
        PyTorch autograd 可能在多线程中执行 backward。Taichi 的运行时/编译过程对并发并不总是安全，
        因此这里使用全局锁对 kernel 调用进行串行化，避免潜在的竞态与崩溃。
    """

    _main_thread_id = threading.current_thread().ident
    _lock = threading.Lock()
    _warned_non_main_thread = False

    @staticmethod
    def is_main_thread():
        return (
            threading.current_thread().ident == TaichiMainThreadExecutor._main_thread_id
        )

    @staticmethod
    def execute(func, *args, **kwargs):
        """执行 Taichi kernel，并在多线程场景下串行化。"""
        if not TaichiMainThreadExecutor.is_main_thread():
            if not TaichiMainThreadExecutor._warned_non_main_thread:
                warnings.warn(
                    "Taichi kernel 在非主线程中被调用；已使用全局锁串行化以确保安全，但可能降低梯度性能。",
                    RuntimeWarning,
                )
                TaichiMainThreadExecutor._warned_non_main_thread = True

        with TaichiMainThreadExecutor._lock:
            result = func(*args, **kwargs)
            ti.sync()
        return result


# ==================== PyTorch Autograd Functions (Gradient Mode) ====================


