"""Filtering components used by analytical reconstructions (FBP/FDK)."""

from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from ..geometry import FanBeamGeometry, ConeBeamGeometry
from ..types import Backend, FilterType, TensorType

class ParallelBeamFilter(nn.Module):
    """CT滤波器（GPU加速）"""

    def __init__(
        self, filter_type: FilterType = FilterType.RAMP, backend: Backend = "torch"
    ):
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self._cache = {}

    def _create_filter_kernel(
        self, n_det: int, det_spacing: float, padded_size: int, device: torch.device
    ) -> torch.Tensor:
        """创建滤波器核"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.rfftfreq(padded_size, d=det_spacing, device=device)
        fc = freq.abs().max() + 1e-12  # 防除零
        H = freq.abs()  # ramp ∝ |f|

        if self.filter_type == FilterType.SHEPP_LOGAN:
            H *= torch.sinc(freq / (2 * fc))
        elif self.filter_type == FilterType.COSINE:
            H *= torch.cos(torch.pi * freq / (2 * fc))
        elif self.filter_type == FilterType.HAMMING:
            H *= 0.54 + 0.46 * torch.cos(torch.pi * freq / fc)
        elif self.filter_type == FilterType.HANN:
            H *= 0.5 * (1 + torch.cos(torch.pi * freq / fc))

        self._cache[cache_key] = H
        return H

    def forward(
        self, sinogram: TensorType, det_spacing: float, return_torch: bool = False
    ) -> TensorType:
        """
        应用滤波器：沿探测器 U 方向做 1D FFT 滤波。

        Args:
            sinogram: 输入投影数据（numpy/torch），支持：
                - 2D: (A, U)
                - 3D: (B, A, U) 或 (A, U, V)
                - 4D: (B, C, A, U)
                - 5D: (B, C, A, U, V)
            det_spacing: 探测器采样间距（物理单位）。
            return_torch: True 时强制返回 torch.Tensor（用于内部流水线避免 numpy 往返）。
        """
        # 内部统一用 torch 做计算：backend 仅控制“默认输出类型”
        if isinstance(sinogram, torch.Tensor):
            sino_torch = sinogram
        elif isinstance(sinogram, np.ndarray):
            sino_torch = torch.from_numpy(sinogram)
        else:
            raise TypeError(f"Unsupported sinogram type: {type(sinogram)}")

        original_shape = tuple(sino_torch.shape)
        device, dtype = sino_torch.device, sino_torch.dtype

        # 规范到 [B, C, Aflat, U] 做 1D ramp 滤波（沿最后一维 U）
        if sino_torch.ndim == 2:
            # (A, U) -> B=1,C=1,Aflat=A,U=U
            A, U = sino_torch.shape
            B = C = 1
            V = 1
            sino4 = sino_torch.unsqueeze(0).unsqueeze(0)  # [1,1,A,U]

            def reshape_back(x):  # -> (A,U)
                return x.squeeze(0).squeeze(0)

        elif sino_torch.ndim == 3:
            # 约定为 (B, A, U)（2D 扫描的批量 sinogram，无通道）
            B, A, U = sino_torch.shape
            C = 1
            V = 1
            sino4 = sino_torch.unsqueeze(1)  # [B,1,A,U]

            def reshape_back(x):  # -> (B,A,U)
                return x.squeeze(1)

        elif sino_torch.ndim == 4:
            # (B, C, A, U)
            B, C, A, U = sino_torch.shape
            V = 1
            sino4 = sino_torch

            def reshape_back(x):  # 恒等
                return x

        elif sino_torch.ndim == 5:
            # (B, C, A, U, V) -> [B,C,A*V,U]
            B, C, A, U, V = sino_torch.shape
            sino4 = sino_torch.permute(0, 1, 2, 4, 3).reshape(B, C, A * V, U)

            def reshape_back(x):  # -> [B,C,A,U,V]
                return x.reshape(B, C, A, V, U).permute(0, 1, 2, 4, 3)

        else:
            raise ValueError(
                f"CTFilter expects 2D/3D/4D/5D, got shape {original_shape}"
            )

        # 做 1D ramp 滤波（沿 U 维）
        _, _, Aflat, U = sino4.shape
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))

        padded = torch.zeros(B, C, Aflat, padded_size, dtype=dtype, device=device)
        padded[..., :U] = sino4

        filter_kernel = self._create_filter_kernel(
            U, det_spacing, padded_size, device
        )  # [padded]
        fft_sino = torch.fft.rfft(padded, dim=-1)
        fft_sino.mul_(filter_kernel)  # 依靠广播沿最后一维相乘
        filtered = torch.fft.irfft(fft_sino, n=padded_size, dim=-1)

        result4 = filtered[..., :U]
        result = reshape_back(result4)

        if return_torch:
            return result
        if self.backend == "numpy":
            return result.detach().cpu().numpy()
        return result


class RedundancyWeighter:
    """
    冗余加权工具（Wesarg/Silverstein 自适应公式）

    功能：
        1. 全扫描 (≈2π)            -> 0.5
        2. 标准短扫 (π + 2γ_max)   -> Parker 权重
        3. 超短扫 (π + 2γ_max < range < 2π) -> 自适应权重
        4. 数据不足                -> 返回 1 并发出警告
    """

    @staticmethod
    def compute_weights(
        sinogram: torch.Tensor, geometry: Union["FanBeamGeometry", "ConeBeamGeometry"]
    ) -> torch.Tensor:
        """
        计算冗余加权

        Args:
            sinogram: 规范化后的投影张量。
                      FanBeam: [B, C, A, U]
                      ConeBeam: [B, C, A, U, V]
            geometry: FanBeamGeometry 或 ConeBeamGeometry 对象

        Returns:
            torch.Tensor: 与 `sinogram` 同形状的权重
        """
        if not isinstance(sinogram, torch.Tensor):
            raise TypeError("RedundancyWeighter 需要 torch.Tensor 作为输入。")

        device = sinogram.device
        dtype = sinogram.dtype
        compute_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32

        scan_range = geometry.scan_range
        # 全扫描：直接返回 0.5
        if np.isclose(scan_range, 2 * np.pi, atol=1e-3):
            # 使用标量避免分配与投影同等大小的权重张量
            return torch.tensor(0.5, device=device, dtype=dtype)

        if sinogram.ndim == 4:
            n_angles = sinogram.shape[-2]
            target_shape_gamma = (1, 1, 1, -1)
            target_shape_beta = (1, 1, -1, 1)
            det_dim = sinogram.shape[-1]
        elif sinogram.ndim == 5:
            n_angles = sinogram.shape[-3]
            target_shape_gamma = (1, 1, 1, -1, 1)
            target_shape_beta = (1, 1, -1, 1, 1)
            det_dim = sinogram.shape[-2]
        else:
            raise ValueError(
                f"Redundancy weighting expects 4D or 5D tensors, got shape {tuple(sinogram.shape)}"
            )

        if isinstance(geometry, FanBeamGeometry):
            n_det_u = geometry.n_detectors
            det_center = geometry.detector_center
            det_spacing = geometry.detector_spacing
            sid = geometry.source_distance + geometry.detector_distance
            offset_u = geometry.detector_offset
        elif isinstance(geometry, ConeBeamGeometry):
            n_det_u = geometry.detector_size[0]
            det_center = geometry.detector_center[0]
            det_spacing = geometry.detector_spacing[0]
            sid = geometry.source_distance + geometry.detector_distance
            offset_u = geometry.detector_offset[0]
        else:
            raise TypeError("Unsupported geometry type for redundancy weighting.")

        if n_angles != geometry.n_angles:
            warnings.warn(
                f"角度数量与几何不一致：张量 {n_angles} vs 几何 {geometry.n_angles}",
                UserWarning,
            )
        if det_dim != n_det_u:
            warnings.warn(
                f"探测器数量与几何不一致：张量 {det_dim} vs 几何 {n_det_u}",
                UserWarning,
            )

        # 为 ConeBeam 减少权重维度：权重只依赖 (Angle, U)，V 方向广播即可
        if sinogram.ndim == 4:
            weights_shape = (1, 1, n_angles, n_det_u)
        else:
            weights_shape = (1, 1, n_angles, n_det_u, 1)

        u = (
            torch.arange(n_det_u, device=device, dtype=compute_dtype)
            - torch.tensor(det_center, device=device, dtype=compute_dtype)
        ) * det_spacing + torch.tensor(offset_u, device=device, dtype=compute_dtype)
        sid_tensor = torch.tensor(sid, device=device, dtype=compute_dtype)
        gamma = torch.atan(u / sid_tensor)

        required_angle = geometry.min_short_scan_angle

        if scan_range < required_angle - 1e-3:
            warnings.warn(
                f"Short scan range {np.rad2deg(scan_range):.2f}° 小于最小需求 "
                f"{np.rad2deg(required_angle):.2f}°，可能出现伪影。",
                UserWarning,
            )
            return torch.ones(weights_shape, device=device, dtype=dtype)

        gamma = gamma.view(target_shape_gamma)
        beta = torch.linspace(
            0.0,
            float(scan_range),
            steps=n_angles,
            device=device,
            dtype=compute_dtype,
        ).view(target_shape_beta)

        weights = torch.ones(weights_shape, device=device, dtype=compute_dtype)
        pi = torch.tensor(np.pi, device=device, dtype=compute_dtype)
        scan_tensor = torch.tensor(scan_range, device=device, dtype=compute_dtype)

        # Leading edge
        delta_L = torch.clamp(scan_tensor - pi - 2.0 * gamma, min=1e-6)
        mask_L = beta < delta_L
        if mask_L.any():
            ratio = torch.clamp(beta / delta_L, 0.0, 1.0)
            val = torch.sin(0.5 * pi * ratio).pow(2)
            weights = torch.where(mask_L, val, weights)

        # Trailing edge
        delta_R = torch.clamp(scan_tensor - pi + 2.0 * gamma, min=1e-6)
        dist_from_end = scan_tensor - beta
        mask_R = dist_from_end < delta_R
        if mask_R.any():
            ratio = torch.clamp(dist_from_end / delta_R, 0.0, 1.0)
            val = torch.sin(0.5 * pi * ratio).pow(2)
            weights = torch.where(mask_R, val, weights)

        return weights.to(dtype=dtype)


class FanBeamFilter(nn.Module):
    """扇形束专用滤波器（包含余弦加权）"""

    def __init__(
        self, filter_type: FilterType = FilterType.RAMP, backend: Backend = "torch"
    ):
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self._cache = {}

    def _create_filter_kernel(
        self, n_det: int, det_spacing: float, padded_size: int, device: torch.device
    ) -> torch.Tensor:
        """创建标准 ramp 滤波器核（与平行束相同）"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.rfftfreq(padded_size, d=det_spacing, device=device)
        fc = freq.abs().max() + 1e-12  # 防除零
        H = freq.abs()  # ramp ∝ |f|

        if self.filter_type == FilterType.SHEPP_LOGAN:
            H *= torch.sinc(freq / (2 * fc))
        elif self.filter_type == FilterType.COSINE:
            H *= torch.cos(torch.pi * freq / (2 * fc))
        elif self.filter_type == FilterType.HAMMING:
            H *= 0.54 + 0.46 * torch.cos(torch.pi * freq / fc)
        elif self.filter_type == FilterType.HANN:
            H *= 0.5 * (1 + torch.cos(torch.pi * freq / fc))

        self._cache[cache_key] = H
        return H

    def _compute_cosine_weight(
        self,
        n_det: int,
        det_center: float,
        det_spacing: float,
        det_offset: float,
        source_dist: float,
        detector_dist: float,
        device: torch.device,
    ) -> torch.Tensor:
        """计算扇形束余弦权重 cos(γ)"""
        # 探测器坐标（物理单位）
        u = (torch.arange(n_det, device=device) - det_center) * det_spacing + det_offset

        # 扇角 γ = arctan(u / SID)
        SID = source_dist + detector_dist
        gamma = torch.atan(u / SID)

        # 余弦权重
        return torch.cos(gamma)

    def forward(
        self,
        sinogram: TensorType,
        geometry: FanBeamGeometry,
        return_torch: bool = False,
    ) -> TensorType:
        """
        扇形束滤波（正确步骤）：
        1. 投影数据乘以 cos(γ)（空间域）
        2. 1D ramp 滤波（频率域）
        """
        det_spacing = geometry.detector_spacing
        det_center = geometry.detector_center
        source_dist = geometry.source_distance
        detector_dist = geometry.detector_distance

        # 内部统一用 torch 做计算：backend 仅控制“默认输出类型”
        if isinstance(sinogram, torch.Tensor):
            sino_torch = sinogram
        elif isinstance(sinogram, np.ndarray):
            sino_torch = torch.from_numpy(sinogram)
        else:
            raise TypeError(f"Unsupported sinogram type: {type(sinogram)}")

        device, dtype = sino_torch.device, sino_torch.dtype
        original_shape = tuple(sino_torch.shape)

        # 规范化到 [B, C, A, U]
        if sino_torch.ndim == 2:
            # (A,U) -> [1,1,A,U]
            sino_torch = sino_torch.unsqueeze(0).unsqueeze(0)
            squeeze_mode = "bc"
        elif sino_torch.ndim == 3:
            # (B,A,U) -> [B,1,A,U]
            sino_torch = sino_torch.unsqueeze(1)
            squeeze_mode = "c"
        else:
            squeeze_mode = None

        B, C, A, U = sino_torch.shape

        # ✅ 冗余加权（Parker/Adaptive）
        # 为避免额外的同尺寸临时张量，在无梯度场景下使用原地乘法
        redundancy_weights = RedundancyWeighter.compute_weights(sino_torch, geometry)
        if torch.is_grad_enabled() and sino_torch.requires_grad:
            sino_torch = sino_torch * redundancy_weights
        else:
            sino_torch.mul_(redundancy_weights)
        del redundancy_weights

        # ✅ 第一步：cos(γ) 加权
        cos_weight = self._compute_cosine_weight(
            U, det_center, det_spacing, geometry.detector_offset, source_dist, detector_dist, device
        )  # shape: [U]
        cos_weight = cos_weight.to(dtype=dtype)

        # 为避免额外的同尺寸临时张量，在无梯度场景下尽量用原地乘法
        inplace_ok = not (torch.is_grad_enabled() and sino_torch.requires_grad)
        if inplace_ok:
            sino_torch.mul_(cos_weight)  # 广播到 [B,C,A,U]
            weighted_sino = sino_torch
        else:
            weighted_sino = sino_torch * cos_weight  # 广播到 [B,C,A,U]

        # ✅ 第二步：1D ramp 滤波
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))
        padded = torch.zeros(B, C, A, padded_size, dtype=dtype, device=device)
        padded[..., :U] = weighted_sino

        filter_kernel = self._create_filter_kernel(U, det_spacing, padded_size, device)
        fft_sino = torch.fft.rfft(padded, dim=-1)
        fft_sino.mul_(filter_kernel)
        filtered = torch.fft.irfft(fft_sino, n=padded_size, dim=-1)[..., :U]

        result = filtered

        if squeeze_mode == "bc":
            result = result.squeeze(0).squeeze(0)
        elif squeeze_mode == "c":
            result = result.squeeze(1)

        if return_torch:
            return result
        if self.backend == "numpy":
            return result.detach().cpu().numpy()
        return result


class FDKFilter(nn.Module):
    """FDK 专用滤波器（修复显存估算）"""

    def __init__(
        self,
        filter_type: FilterType = FilterType.RAMP,
        backend: Backend = "torch",
        memory_margin: float = 0.5,
        aggressive_cuda_cache_clear: bool = False,
        verbose: bool = False,
    ):  # ✅ 增加到 50% 安全边际
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self.memory_margin = memory_margin
        self.aggressive_cuda_cache_clear = aggressive_cuda_cache_clear
        self.verbose = verbose
        self._cache = {}

    def _create_filter_kernel(
        self, n_det: int, det_spacing: float, padded_size: int, device: torch.device
    ) -> torch.Tensor:
        """标准 ramp 滤波器"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.rfftfreq(padded_size, d=det_spacing, device=device)
        fc = freq.abs().max() + 1e-12
        H = freq.abs()

        if self.filter_type == FilterType.SHEPP_LOGAN:
            H *= torch.sinc(freq / (2 * fc))
        elif self.filter_type == FilterType.COSINE:
            H *= torch.cos(torch.pi * freq / (2 * fc))
        elif self.filter_type == FilterType.HAMMING:
            H *= 0.54 + 0.46 * torch.cos(torch.pi * freq / fc)
        elif self.filter_type == FilterType.HANN:
            H *= 0.5 * (1 + torch.cos(torch.pi * freq / fc))

        self._cache[cache_key] = H
        return H

    def _compute_cosine_weight(
        self,
        nu: int,
        nv: int,
        det_center_u: float,
        det_center_v: float,
        det_spacing_u: float,
        det_spacing_v: float,
        det_offset_u: float,
        det_offset_v: float,
        source_dist: float,
        detector_dist: float,
        device: torch.device,
    ) -> torch.Tensor:
        """计算 FDK 余弦权重"""
        SID = source_dist + detector_dist
        u_coords = (torch.arange(nu, device=device) - det_center_u) * det_spacing_u + det_offset_u
        v_coords = (torch.arange(nv, device=device) - det_center_v) * det_spacing_v + det_offset_v
        u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing="ij")
        # 标准 FDK 预加权：cos(theta) = SID / sqrt(SID^2 + u^2 + v^2)
        weight = SID / torch.sqrt(SID**2 + u_grid**2 + v_grid**2)
        return weight

    def _estimate_memory_usage(
        self,
        B: int,
        C: int,
        A: int,
        chunk_v: int,
        U: int,
        padded_size: int,
        dtype: torch.dtype,
    ) -> int:
        """
        ✅ 修复：更准确的显存估算

        关键修复点：
        1. FFT 会产生复数（2倍显存）
        2. PyTorch 内部会有额外的临时缓存
        3. 考虑显存碎片化
        """
        bytes_per_element = 4 if dtype == torch.float32 else 8

        # 1. 输入数据
        input_memory = B * C * A * U * chunk_v * bytes_per_element

        # 2. Cosine 加权后的数据（会保留原数据）
        weighted_memory = input_memory

        # 3. Reshape 后的数据
        reshaped_memory = B * C * A * chunk_v * U * bytes_per_element

        # 4. Zero-padding（最大显存消耗点）
        padded_memory = B * C * A * chunk_v * padded_size * bytes_per_element
        freq_bins = padded_size // 2 + 1

        # 5. ✅ FFT 结果（复数，2倍！）
        fft_memory = B * C * A * chunk_v * freq_bins * bytes_per_element * 2

        # 6. ✅ FFT 滤波后（仍是复数）
        filtered_fft_memory = fft_memory

        # 7. IFFT 结果（实数）
        ifft_memory = padded_memory

        # 8. 截断后的输出
        output_memory = reshaped_memory

        # ✅ 峰值显存 = 同时存在的最大数据量
        # 在 FFT 阶段：padded + fft + filter_kernel
        peak_memory = (
            padded_memory  # 输入 padding
            + fft_memory  # FFT 复数结果
            + filtered_fft_memory  # 滤波后的 FFT（乘法前需要两份）
        )

        # ✅ 额外开销：
        # - PyTorch 缓存分配器：1.2×
        # - 中间变量：1.1×
        # - 碎片化：1.15×
        safety_multiplier = 1.2 * 1.1 * 1.15

        total_memory = peak_memory * safety_multiplier

        return int(total_memory)

    def _calculate_optimal_chunks(
        self,
        B: int,
        C: int,
        A: int,
        U: int,
        V: int,
        padded_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> int:
        """✅ 修复：更保守的分块策略"""
        if device.type != "cuda":
            return 1

        try:
            # ✅ 清理缓存，获取更准确的可用显存
            # 注意：此处不强制 empty_cache()，避免破坏 PyTorch caching allocator 的吞吐

            # ✅ 关键修复：使用全局 CUDA 空闲显存（包含 Taichi 等非 PyTorch 占用）
            # 否则会高估可用显存，导致后续大张量/FFT 临时缓冲 OOM。
            try:
                free_memory, total_memory = torch.cuda.mem_get_info(device)
            except TypeError:
                # 旧版 PyTorch 兼容：mem_get_info 不接受 device 参数
                free_memory, total_memory = torch.cuda.mem_get_info()

            used_memory = total_memory - free_memory

            # PyTorch 自身的 caching allocator 中，reserved 但未 allocated 的部分也可被复用
            try:
                reserved = torch.cuda.memory_reserved(device)
                allocated = torch.cuda.memory_allocated(device)
            except TypeError:
                reserved = torch.cuda.memory_reserved()
                allocated = torch.cuda.memory_allocated()
            torch_free_pool = max(0, int(reserved - allocated))

            available_memory = free_memory + torch_free_pool

            # ✅ 只使用一部分空闲显存（memory_margin=0.5 -> 使用 50%）
            usable_memory = available_memory * (1 - self.memory_margin)

            # 估算单个 V 切片的显存需求
            single_v_memory = self._estimate_memory_usage(
                B, C, A, 1, U, padded_size, dtype
            )

            # ✅ 计算理论最小分块数
            if single_v_memory * V <= usable_memory:
                return 1
            else:
                # 每块的 V 尺寸
                chunk_v_size = int(usable_memory / single_v_memory)
                if chunk_v_size < 1:
                    chunk_v_size = 1
                min_chunks = int(np.ceil(V / chunk_v_size))

            # ✅ 增加更大的安全系数
            if V > 1024:
                safety_factor = 2.0  # 大数据：2×
            elif V > 512:
                safety_factor = 1.8
            else:
                safety_factor = 1.5

            optimal_chunks = int(np.ceil(min_chunks * safety_factor))

            # ✅ 限制范围
            optimal_chunks = max(optimal_chunks, 2)  # 至少 2 块
            optimal_chunks = min(optimal_chunks, V // 2)  # 最多 V/2 块
            optimal_chunks = min(optimal_chunks, 64)  # 绝对上限 64 块

            # 计算实际分块大小
            # 防止极端情况下 optimal_chunks 被夹到 0（例如 V=1 且使用 V//2 上限）
            optimal_chunks = max(int(optimal_chunks), 1)
            optimal_chunks = min(int(optimal_chunks), int(V))
            chunk_v_size = (V + optimal_chunks - 1) // optimal_chunks
            per_chunk_memory = self._estimate_memory_usage(
                B, C, A, chunk_v_size, U, padded_size, dtype
            )

            # ✅ 验证：如果单块显存仍超限，强制增加分块数
            max_iterations = 10
            iteration = 0
            while per_chunk_memory > usable_memory and iteration < max_iterations:
                optimal_chunks = int(optimal_chunks * 1.5)
                optimal_chunks = min(optimal_chunks, V // 2)
                optimal_chunks = max(int(optimal_chunks), 1)
                optimal_chunks = min(int(optimal_chunks), int(V))
                chunk_v_size = (V + optimal_chunks - 1) // optimal_chunks
                per_chunk_memory = self._estimate_memory_usage(
                    B, C, A, chunk_v_size, U, padded_size, dtype
                )
                iteration += 1

            # ✅ 警告检查（无论是否 verbose 都保留）
            if per_chunk_memory > usable_memory:
                warnings.warn(
                    f"WARNING: Per-chunk memory ({per_chunk_memory / 1e9:.2f} GB) exceeds "
                    f"usable memory ({usable_memory / 1e9:.2f} GB). "
                    f"Consider reducing detector resolution or volume size."
                )

            if self.verbose:
                print(f"\n{'=' * 70}")
                print("FDK Filter Dynamic Memory Allocation (Fixed)")
                print(f"{'=' * 70}")
                print(f"Total GPU Memory       : {total_memory / 1e9:.2f} GB")
                print(f"Currently Used         : {used_memory / 1e9:.2f} GB")
                print(f"Available Memory       : {available_memory / 1e9:.2f} GB")
                print(f"Usable Memory (50%)    : {usable_memory / 1e9:.2f} GB")
                print(f"Single V-slice Memory  : {single_v_memory / 1e9:.3f} GB")
                print(f"Theoretical Min Chunks : {min_chunks}")
                print(f"Safety Factor          : {safety_factor:.1f}x")
                print(f"Optimal Chunks         : {optimal_chunks}")
                print(f"Chunk Size (V-dim)     : {chunk_v_size}")
                print(f"Per-Chunk Memory       : {per_chunk_memory / 1e9:.2f} GB")
                print(f"Peak Memory per Chunk  : {per_chunk_memory / 1e9:.2f} GB")
                print(f"{'=' * 70}\n")

            return optimal_chunks

        except Exception as e:
            warnings.warn(
                f"Failed to calculate optimal chunks: {e}. Using conservative default."
            )
            return max(1, min(32, V // 4))  # 保守默认值

    def forward(
        self,
        projection: TensorType,
        geometry: ConeBeamGeometry,
        return_torch: bool = False,
    ) -> TensorType:
        """FDK 滤波（流式处理版）"""
        det_spacing_u = geometry.detector_spacing[0]
        det_spacing_v = geometry.detector_spacing[1]
        det_center_u = geometry.detector_center[0]
        det_center_v = geometry.detector_center[1]
        source_dist = geometry.source_distance
        detector_dist = geometry.detector_distance

        # 内部统一用 torch 做计算：backend 仅控制“默认输出类型”
        if isinstance(projection, torch.Tensor):
            proj_torch = projection
        elif isinstance(projection, np.ndarray):
            proj_torch = torch.from_numpy(projection)
        else:
            raise TypeError(f"Unsupported projection type: {type(projection)}")

        device, dtype = proj_torch.device, proj_torch.dtype

        # 规范化到 [B, C, A, U, V]
        if proj_torch.ndim == 3:
            # (A,U,V) -> [1,1,A,U,V]
            proj_torch = proj_torch.unsqueeze(0).unsqueeze(0)
            squeeze_mode = "bc"
        elif proj_torch.ndim == 4:
            # (B,A,U,V) -> [B,1,A,U,V]
            proj_torch = proj_torch.unsqueeze(1)
            squeeze_mode = "c"
        else:
            squeeze_mode = None

        B, C, A, U, V = proj_torch.shape

        # ✅ 冗余加权（覆盖 Parker / Adaptive）
        # ConeBeam 权重只依赖 (Angle, U)，在 V 上广播；无梯度时原地相乘节省显存
        redundancy_weights = RedundancyWeighter.compute_weights(proj_torch, geometry)
        if torch.is_grad_enabled() and proj_torch.requires_grad:
            proj_torch = proj_torch * redundancy_weights
        else:
            proj_torch.mul_(redundancy_weights)
        del redundancy_weights

        # 可选：清理显存缓存（会显著降低速度，默认关闭）
        if self.aggressive_cuda_cache_clear and device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # 余弦加权
        cos_weight = self._compute_cosine_weight(
            U,
            V,
            det_center_u,
            det_center_v,
            det_spacing_u,
            det_spacing_v,
            geometry.detector_offset[0],
            geometry.detector_offset[1],
            source_dist,
            detector_dist,
            device,
        )
        cos_weight = cos_weight.to(dtype=dtype)

        # ✅ 关键修复：避免 `weighted_proj = proj_torch * cos_weight` 产生整幅额外拷贝（~5GB）
        # 在无梯度/不需要保留输入的情况下，允许原地预加权 + 原地写回滤波结果，从而避免 OOM。
        inplace_ok = not (torch.is_grad_enabled() and proj_torch.requires_grad)
        if inplace_ok:
            # 注意：这会修改输入 projection（当前实现已对冗余权重做了原地乘法，因此语义一致）
            proj_torch.mul_(cos_weight)
        # 动态计算分块数
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))
        n_chunks = self._calculate_optimal_chunks(
            B, C, A, U, V, padded_size, dtype, device
        )

        chunk_size = (V + n_chunks - 1) // n_chunks

        # ✅ 关键修复：优先使用原地写回（无梯度场景）避免一次性分配整幅输出导致 OOM
        # 若需要保留输入（requires_grad=True），再分配输出张量。
        result = proj_torch if inplace_ok else torch.empty_like(proj_torch)

        # ✅ 流式处理：直接写入预分配的张量
        for i in range(n_chunks):
            v_start = i * chunk_size
            v_end = min((i + 1) * chunk_size, V)

            if v_start >= V:
                break

            # 提取当前块
            # - inplace_ok=True: proj_torch 已完成余弦预加权，直接取块
            # - inplace_ok=False: 在块上做余弦预加权，避免整幅拷贝
            chunk = proj_torch[:, :, :, :, v_start:v_end].contiguous()
            if not inplace_ok:
                cw = cos_weight[:, v_start:v_end].view(1, 1, 1, U, v_end - v_start)
                chunk.mul_(cw)

            # 拉平成 [B, C, A×chunk_size, U]
            chunk_reshaped = (
                chunk.permute(0, 1, 2, 4, 3)
                .reshape(B, C, A * (v_end - v_start), U)
                .contiguous()
            )

            # FFT 滤波
            padded = torch.zeros(
                B, C, A * (v_end - v_start), padded_size, dtype=dtype, device=device
            )
            padded[..., :U] = chunk_reshaped

            filter_kernel = self._create_filter_kernel(
                U, det_spacing_u, padded_size, device
            )

            # 原地操作
            fft_proj = torch.fft.rfft(padded, dim=-1)
            del padded

            fft_proj.mul_(filter_kernel)
            filtered = torch.fft.irfft(fft_proj, n=padded_size, dim=-1)[..., :U].contiguous()
            del fft_proj

            # 还原形状
            filtered_chunk = (
                filtered.reshape(B, C, A, v_end - v_start, U)
                .permute(0, 1, 2, 4, 3)
                .contiguous()
            )
            del filtered

            # ✅ 直接写入预分配的张量（避免拼接）
            result[:, :, :, :, v_start:v_end] = filtered_chunk

            # 立即清理
            del chunk, chunk_reshaped, filtered_chunk
            if self.aggressive_cuda_cache_clear and device.type == "cuda":
                torch.cuda.empty_cache()

        if squeeze_mode == "bc":
            result = result.squeeze(0).squeeze(0)
        elif squeeze_mode == "c":
            result = result.squeeze(1)

        if return_torch:
            return result
        if self.backend == "numpy":
            return result.detach().cpu().numpy()
        return result


# ==================== Reconstruction Algorithms ====================
