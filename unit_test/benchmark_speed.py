"""
Benchmark: TacTomo vs ASTRA/ODL（解析重建）
=====================================

对比三种几何（参数与 `unit_test/test.py` 对齐）的：
- 投影时间（Forward）
- 解析重建时间（FBP/FDK）
- 投影→重建 PSNR

对比对象：
1) TacTomo（本项目）
2) 纯 ASTRA CUDA
3) ODL + ASTRA CUDA
4) ASTRA CPU

注意：
- GPU/taichi/torch 均存在异步执行，本脚本在计时前后做同步。
- 为保证“算子/算法”计时可比性：TacTomo 与 ASTRA 的计时默认不包含把结果拷回 CPU（PSNR 评估时会单独取一次数据）；ODL 路径由于接口返回 ndarray，会包含输出拷贝与框架开销。
- ConeBeam 的 `odl+astra_cuda` 在当前 ODL 版本缺失 FDK 算子，因此标记为 N/A。
- ASTRA CPU 不支持 3D（ConeBeam），因此标记为 N/A。
- ASTRA 官方 CPU FBP 不支持 fan-beam，因此 fan-beam 的 `ASTRA CPU` 通过 ODL 的 `astra_cpu` 后端实现。

输出：
- 控制台打印汇总表
- 生成美观的 benchmark 柱状图（SVG），默认保存到 `docs/assets/benchmark.svg`

运行示例：
    conda run -n FlashAttn python unit_test\benchmark_speed.py
    conda run -n FlashAttn python unit_test\benchmark_speed.py --runs2d 20 --runs3d 1
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

import tactomo as ttm

try:
    import astra  # type: ignore

    ASTRA_AVAILABLE = True
except Exception:
    ASTRA_AVAILABLE = False

try:
    import odl  # type: ignore
    from odl.tomo.operators.ray_trafo import RayTransform  # type: ignore

    ODL_AVAILABLE = True
except Exception:
    ODL_AVAILABLE = False

try:
    import taichi as ti  # type: ignore
except Exception:  # pragma: no cover
    ti = None  # type: ignore


# ----------------------------- Utils -----------------------------


def _sync(device: Optional[torch.device]) -> None:
    if device is not None and device.type == "cuda":
        try:
            torch.cuda.synchronize(device)
        except TypeError:
            torch.cuda.synchronize()
    if ti is not None:
        try:
            ti.sync()
        except Exception:
            pass


def _cleanup_cuda(device: Optional[torch.device]) -> None:
    if device is None or device.type != "cuda":
        return
    gc.collect()
    torch.cuda.empty_cache()


def _psnr_db(ref: np.ndarray, pred: np.ndarray, data_range: Optional[float] = None) -> float:
    ref_f = ref.astype(np.float32, copy=False)
    pred_f = pred.astype(np.float32, copy=False)
    mse = float(np.mean((ref_f - pred_f) ** 2))
    if mse <= 0.0:
        return float("inf")
    if data_range is None:
        data_range = float(ref_f.max() - ref_f.min())
        if data_range <= 0.0:
            data_range = 1.0
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def _time_runs(
    fn: Callable[[], None],
    runs: int,
    warmup: int,
    sync_device: Optional[torch.device],
) -> Tuple[float, float]:
    """Return (avg_ms, std_ms)."""
    times_s: List[float] = []
    for i in range(warmup + runs):
        _sync(sync_device)
        t0 = time.perf_counter()
        fn()
        _sync(sync_device)
        dt = time.perf_counter() - t0
        if i >= warmup:
            times_s.append(dt)
    avg_ms = float(np.mean(times_s)) * 1000.0
    std_ms = float(np.std(times_s)) * 1000.0
    return avg_ms, std_ms


def _time_once(fn: Callable[[], object], sync_device: Optional[torch.device]) -> Tuple[float, object]:
    """Return (ms, output). Suitable for very heavy 3D workloads."""
    _sync(sync_device)
    t0 = time.perf_counter()
    out = fn()
    _sync(sync_device)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return float(dt_ms), out


def _ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ----------------------------- Data -----------------------------


def _load_test_phantom_2d() -> np.ndarray:
    phantom_path = Path(__file__).resolve().parent / "test_phantom.npy"
    phantom = np.load(phantom_path).astype(np.float32, copy=False)
    if phantom.ndim != 2 or phantom.shape[0] != phantom.shape[1]:
        raise ValueError(f"Expected square 2D phantom, got {phantom.shape}")
    return phantom


def _stack_to_volume(phantom_2d: np.ndarray, nz: int) -> np.ndarray:
    return np.repeat(phantom_2d[:, :, None], nz, axis=2).astype(np.float32, copy=False)


# ----------------------------- Geometry (TacTomo) -----------------------------


def _make_tactomo_parallel() -> ttm.ParallelBeamGeometry:
    return ttm.ParallelBeamGeometry(
        image_size=512,
        n_angles=768,
        n_detectors=912,
        detector_spacing=42 * np.sqrt(2.0) / 912,
        pixel_size=42 / 512,
        detector_offset=5,
    )


def _make_tactomo_fan() -> ttm.FanBeamGeometry:
    return ttm.FanBeamGeometry(
        image_size=512,
        n_angles=805,
        n_detectors=1525,
        detector_spacing=0.13,
        pixel_size=0.08203125,
        source_distance=200,
        detector_distance=200,
        angle_range=(0.0, 3 * np.pi / 2),
        unit="mm",
        detector_offset=0,
    )


def _make_tactomo_cone() -> ttm.ConeBeamGeometry:
    # 用户确认：volume_size 改为 (512,512,512)，其余参数保持 `unit_test/test.py` 不变
    return ttm.ConeBeamGeometry(
        volume_size=(512, 512, 512),
        n_angles=965,
        detector_size=(1152, 1152),
        detector_spacing=(0.11, 0.11),
        source_distance=600.0,
        detector_distance=400.0,
        voxel_size=(42 / 1024, 42 / 1024, 42 / 2048),
        unit="mm",
        angle_range=(0.0, np.pi * 3 / 2),
        detector_offset=(5, 5),
    )


# ----------------------------- ASTRA helpers -----------------------------


def _warmup_tactomo_cone_kernels(geo: ttm.ConeBeamGeometry, device: torch.device) -> None:
    """用极小张量触发 Taichi kernel 编译，避免 3D 额外 warmup 成本。"""
    try:
        from tactomo.kernels.cone import (  # type: ignore
            conebeam_backward_set_kernel,
            conebeam_forward_joseph_kernel,
        )
    except Exception:
        return

    vol = torch.zeros((8, 8, 8), device=device, dtype=torch.float32)
    proj = torch.zeros((1, 8, 8), device=device, dtype=torch.float32)
    cos = torch.ones((1,), device=device, dtype=torch.float32)
    sin = torch.zeros((1,), device=device, dtype=torch.float32)

    conebeam_forward_joseph_kernel(
        vol,
        proj,
        cos,
        sin,
        float(geo.detector_spacing[0]),
        float(geo.detector_spacing[1]),
        float(geo.detector_center[0]),
        float(geo.detector_center[1]),
        float(geo.detector_offset[0]),
        float(geo.detector_offset[1]),
        float(geo.source_distance),
        float(geo.detector_distance),
        float(geo.voxel_size[0]),
        float(geo.voxel_size[1]),
        float(geo.voxel_size[2]),
    )

    out = torch.empty_like(vol)
    conebeam_backward_set_kernel(
        proj,
        out,
        cos,
        sin,
        float(geo.detector_spacing[0]),
        float(geo.detector_spacing[1]),
        float(geo.detector_center[0]),
        float(geo.detector_center[1]),
        float(geo.detector_offset[0]),
        float(geo.detector_offset[1]),
        float(geo.source_distance),
        float(geo.detector_distance),
        float(geo.voxel_size[0]),
        float(geo.voxel_size[1]),
        float(geo.voxel_size[2]),
        1.0,
    )
    _sync(device)


def _astra_vol_geom_2d(
    image_size: int,
    pixel_size: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> Dict:
    half = (image_size - 1) * pixel_size * 0.5
    # ASTRA: create_vol_geom(Y, X, minx, maxx, miny, maxy)
    return astra.create_vol_geom(
        image_size,
        image_size,
        -half + float(shift_x),
        half + float(shift_x),
        -half + float(shift_y),
        half + float(shift_y),
    )


def _astra_proj_geom_parallel(geo: ttm.ParallelBeamGeometry) -> Dict:
    proj_geom = astra.create_proj_geom(
        "parallel",
        float(geo.detector_spacing),
        int(geo.n_detectors),
        geo.angles.astype(np.float32, copy=False),
    )
    return proj_geom


def _astra_proj_geom_fan(geo: ttm.FanBeamGeometry) -> Dict:
    proj_geom = astra.create_proj_geom(
        "fanflat",
        float(geo.detector_spacing),
        int(geo.n_detectors),
        geo.angles.astype(np.float32, copy=False),
        float(geo.source_distance),
        float(geo.detector_distance),
    )
    if float(geo.detector_offset) != 0.0:
        shift_px = float(geo.detector_offset) / float(geo.detector_spacing)
        proj_geom = astra.geom_postalignment(proj_geom, shift_px)
    return proj_geom


def _astra_cone_geoms(geo: ttm.ConeBeamGeometry) -> Tuple[Dict, Dict]:
    nx, ny, nz = geo.volume_size
    half_x = (nx - 1) * float(geo.voxel_size[0]) * 0.5
    half_y = (ny - 1) * float(geo.voxel_size[1]) * 0.5
    half_z = (nz - 1) * float(geo.voxel_size[2]) * 0.5

    # ASTRA 3D: create_vol_geom(Y, X, Z, minx, maxx, miny, maxy, minz, maxz)
    vol_geom = astra.create_vol_geom(
        int(ny),
        int(nx),
        int(nz),
        -half_x,
        half_x,
        -half_y,
        half_y,
        -half_z,
        half_z,
    )

    det_u, det_v = geo.detector_size
    # ASTRA cone: (spacing_x, spacing_y, det_row_count, det_col_count, angles, source_origin, origin_det)
    proj_geom = astra.create_proj_geom(
        "cone",
        float(geo.detector_spacing[0]),
        float(geo.detector_spacing[1]),
        int(det_v),
        int(det_u),
        geo.angles.astype(np.float32, copy=False),
        float(geo.source_distance),
        float(geo.detector_distance),
    )

    off_u, off_v = float(geo.detector_offset[0]), float(geo.detector_offset[1])
    if off_u != 0.0 or off_v != 0.0:
        shift_u_px = off_u / float(geo.detector_spacing[0])
        shift_v_px = off_v / float(geo.detector_spacing[1])
        proj_geom = astra.geom_postalignment(proj_geom, (shift_u_px, shift_v_px))

    return proj_geom, vol_geom


@dataclass
class MethodResult:
    method: str
    proj_ms: Optional[float]
    recon_ms: Optional[float]
    psnr_db: Optional[float]
    proj_std_ms: Optional[float] = None
    recon_std_ms: Optional[float] = None
    note: str = ""


# ----------------------------- Bench (TacTomo) -----------------------------


def _bench_tactomo_2d(
    name: str,
    geometry: ttm.CTGeometry,
    phantom_2d: np.ndarray,
    config,
    runs: int,
    warmup: int,
    device: torch.device,
) -> MethodResult:
    sim = ttm.CTSimulator(
        geometry=geometry,
        config=config,
        backend="torch",
        device=device,
        grad_enabled=False,
    )
    phantom_t = torch.from_numpy(phantom_2d).to(sim.device)

    # warmup (compile kernels / allocate caches)
    _ = sim.forward_project(phantom_t)
    _ = sim.reconstruct(sim.forward_project(phantom_t))
    _sync(sim.device)

    def _forward_only() -> None:
        _ = sim.forward_project(phantom_t)

    proj_ms, proj_std = _time_runs(_forward_only, runs=runs, warmup=warmup, sync_device=sim.device)

    sino = sim.forward_project(phantom_t)
    _sync(sim.device)

    def _recon_only() -> None:
        _ = sim.reconstruct(sino)

    recon_ms, recon_std = _time_runs(_recon_only, runs=runs, warmup=warmup, sync_device=sim.device)

    recon = sim.reconstruct(sino)
    _sync(sim.device)

    recon_np = recon.detach().cpu().numpy().astype(np.float32, copy=False)
    psnr = _psnr_db(phantom_2d, recon_np, data_range=float(phantom_2d.max() - phantom_2d.min()))

    return MethodResult(
        method=name,
        proj_ms=proj_ms,
        recon_ms=recon_ms,
        psnr_db=psnr,
        proj_std_ms=proj_std,
        recon_std_ms=recon_std,
    )


def _bench_tactomo_cone(
    phantom_2d: np.ndarray,
    runs: int,
    warmup: int,
    device: torch.device,
) -> MethodResult:
    geo = _make_tactomo_cone()
    sim = ttm.CTSimulator(
        geometry=geo,
        config=ttm.FDKConfig(),
        backend="torch",
        device=device,
        grad_enabled=False,
    )

    vol_np = _stack_to_volume(phantom_2d, nz=geo.volume_size[2])
    vol_t = torch.from_numpy(vol_np).to(sim.device)

    _warmup_tactomo_cone_kernels(geo, sim.device)

    # 3D 工作量极大：默认用单次计时并复用输出，避免重复跑多遍导致耗时过长
    proj_ms, proj = _time_once(lambda: sim.forward_project(vol_t), sync_device=sim.device)
    recon_ms, recon = _time_once(lambda: sim.reconstruct(proj), sync_device=sim.device)

    recon_np = recon.detach().cpu().numpy().astype(np.float32, copy=False)
    mid = recon_np.shape[2] // 2
    psnr = _psnr_db(
        phantom_2d,
        recon_np[:, :, mid],
        data_range=float(phantom_2d.max() - phantom_2d.min()),
    )

    return MethodResult(
        method="TacTomo",
        proj_ms=proj_ms,
        recon_ms=recon_ms,
        psnr_db=psnr,
        proj_std_ms=None,
        recon_std_ms=None,
        note="PSNR 为中间层切片",
    )


# ----------------------------- Bench (ASTRA 2D) -----------------------------


class _Astra2DPipeline:
    def __init__(
        self,
        proj_geom: Dict,
        vol_geom: Dict,
        projector_type: str,
        fp_alg: str,
        fbp_alg: str,
        filter_type: str = "Ram-Lak",
    ):
        self.proj_geom = proj_geom
        self.vol_geom = vol_geom
        self.projector_type = projector_type
        self.fp_alg = fp_alg
        self.fbp_alg = fbp_alg
        self.filter_type = filter_type

        self.proj_id: Optional[int] = None
        self.vol_id: Optional[int] = None
        self.sino_id: Optional[int] = None
        self.rec_id: Optional[int] = None
        self.fp_id: Optional[int] = None
        self.fbp_id: Optional[int] = None

    def build(self, phantom_2d: np.ndarray) -> None:
        self.proj_id = astra.create_projector(self.projector_type, self.proj_geom, self.vol_geom)
        self.vol_id = astra.data2d.create("-vol", self.vol_geom, phantom_2d)
        self.sino_id = astra.data2d.create("-sino", self.proj_geom)

        cfg_fp = astra.astra_dict(self.fp_alg)
        cfg_fp["ProjectorId"] = self.proj_id
        cfg_fp["ProjectionDataId"] = self.sino_id
        cfg_fp["VolumeDataId"] = self.vol_id
        self.fp_id = astra.algorithm.create(cfg_fp)

        self.rec_id = astra.data2d.create("-vol", self.vol_geom)
        cfg_fbp = astra.astra_dict(self.fbp_alg)
        cfg_fbp["ReconstructionDataId"] = self.rec_id
        cfg_fbp["ProjectionDataId"] = self.sino_id
        if "CUDA" not in self.fbp_alg:
            cfg_fbp["ProjectorId"] = self.proj_id
        cfg_fbp["FilterType"] = self.filter_type
        self.fbp_id = astra.algorithm.create(cfg_fbp)

    def run_forward(self) -> None:
        assert self.fp_id is not None
        astra.algorithm.run(self.fp_id)

    def run_reconstruct(self) -> None:
        assert self.fbp_id is not None
        astra.algorithm.run(self.fbp_id)

    def forward(self) -> np.ndarray:
        assert self.sino_id is not None
        self.run_forward()
        return astra.data2d.get(self.sino_id).astype(np.float32, copy=False)

    def reconstruct(self) -> np.ndarray:
        assert self.rec_id is not None
        self.run_reconstruct()
        return astra.data2d.get(self.rec_id).astype(np.float32, copy=False)

    def close(self) -> None:
        for alg_id in [self.fp_id, self.fbp_id]:
            if alg_id is not None:
                astra.algorithm.delete(alg_id)
        for did in [self.vol_id, self.sino_id, self.rec_id]:
            if did is not None:
                astra.data2d.delete(did)
        if self.proj_id is not None:
            astra.projector.delete(self.proj_id)


def _bench_astra_parallel(
    method: str,
    geo: ttm.ParallelBeamGeometry,
    phantom_2d: np.ndarray,
    runs: int,
    warmup: int,
    use_cuda: bool,
) -> MethodResult:
    vol_geom = _astra_vol_geom_2d(
        int(geo.img_size_2d[0]),
        float(geo.pixel_size),
        shift_x=float(geo.detector_offset),
    )
    proj_geom = _astra_proj_geom_parallel(geo)

    if use_cuda:
        pipeline = _Astra2DPipeline(proj_geom, vol_geom, "cuda", "FP_CUDA", "FBP_CUDA")
    else:
        pipeline = _Astra2DPipeline(proj_geom, vol_geom, "linear", "FP", "FBP")

    try:
        pipeline.build(phantom_2d)
        pipeline.run_forward()
        pipeline.run_reconstruct()

        sync_dev = torch.device("cuda") if use_cuda and torch.cuda.is_available() else None
        proj_ms, proj_std = _time_runs(pipeline.run_forward, runs=runs, warmup=warmup, sync_device=sync_dev)
        pipeline.run_forward()
        recon_ms, recon_std = _time_runs(pipeline.run_reconstruct, runs=runs, warmup=warmup, sync_device=sync_dev)
        pipeline.run_reconstruct()
        assert pipeline.rec_id is not None
        recon = astra.data2d.get(pipeline.rec_id).astype(np.float32, copy=False)

        psnr = _psnr_db(phantom_2d, recon, data_range=float(phantom_2d.max() - phantom_2d.min()))
        return MethodResult(method=method, proj_ms=proj_ms, recon_ms=recon_ms, psnr_db=psnr, proj_std_ms=proj_std, recon_std_ms=recon_std)
    finally:
        pipeline.close()


def _bench_astra_fan_cuda(
    geo: ttm.FanBeamGeometry,
    phantom_2d: np.ndarray,
    runs: int,
    warmup: int,
) -> MethodResult:
    vol_geom = _astra_vol_geom_2d(int(geo.img_size_2d[0]), float(geo.pixel_size))
    proj_geom = _astra_proj_geom_fan(geo)

    pipeline = _Astra2DPipeline(proj_geom, vol_geom, "cuda", "FP_CUDA", "FBP_CUDA")
    try:
        pipeline.build(phantom_2d)
        pipeline.run_forward()
        pipeline.run_reconstruct()

        sync_dev = torch.device("cuda") if torch.cuda.is_available() else None
        proj_ms, proj_std = _time_runs(pipeline.run_forward, runs=runs, warmup=warmup, sync_device=sync_dev)
        pipeline.run_forward()
        recon_ms, recon_std = _time_runs(pipeline.run_reconstruct, runs=runs, warmup=warmup, sync_device=sync_dev)
        pipeline.run_reconstruct()
        assert pipeline.rec_id is not None
        recon = astra.data2d.get(pipeline.rec_id).astype(np.float32, copy=False)

        psnr = _psnr_db(phantom_2d, recon, data_range=float(phantom_2d.max() - phantom_2d.min()))
        return MethodResult(method="ASTRA CUDA", proj_ms=proj_ms, recon_ms=recon_ms, psnr_db=psnr, proj_std_ms=proj_std, recon_std_ms=recon_std)
    finally:
        pipeline.close()


# ----------------------------- Bench (ODL) -----------------------------


def _odl_space_2d(image_size: int, pixel_size: float):
    half = (image_size - 1) * pixel_size * 0.5
    return odl.uniform_discr(
        min_pt=[-half, -half],
        max_pt=[half, half],
        shape=[image_size, image_size],
        dtype="float32",
    )


def _odl_partitions_2d(
    angles: np.ndarray,
    n_det: int,
    det_spacing: float,
    det_center: float,
    det_offset: float,
):
    # ODL 的 fbp_op 需要 uniform discretization（内部会做 padding/resize）。
    angles = angles.astype(np.float32, copy=False)
    if angles.size >= 2:
        dtheta = float(abs(angles[1] - angles[0]))
    else:
        dtheta = 1.0

    a0 = float(angles[0])
    a1 = float(angles[-1])
    if a1 < a0:
        a0, a1 = a1, a0
    apart = odl.uniform_partition(min_pt=a0 - 0.5 * dtheta, max_pt=a1 + 0.5 * dtheta, shape=int(angles.size))

    u_min = (0.0 - float(det_center)) * float(det_spacing) + float(det_offset)
    u_max = ((float(n_det) - 1.0) - float(det_center)) * float(det_spacing) + float(det_offset)
    if u_max < u_min:
        u_min, u_max = u_max, u_min

    det_spacing = float(det_spacing)
    dpart = odl.uniform_partition(
        min_pt=u_min - 0.5 * det_spacing,
        max_pt=u_max + 0.5 * det_spacing,
        shape=int(n_det),
    )

    return apart, dpart


def _bench_odl_2d(
    method: str,
    impl: str,
    geometry_kind: str,
    geo,
    phantom_2d: np.ndarray,
    runs: int,
    warmup: int,
) -> MethodResult:
    space = _odl_space_2d(int(geo.img_size_2d[0]), float(getattr(geo, "pixel_size", 1.0)))
    phantom_el = space.element(phantom_2d.astype(np.float32, copy=False))

    apart, dpart = _odl_partitions_2d(
        geo.angles,
        int(geo.n_detectors),
        float(geo.detector_spacing),
        float(geo.detector_center),
        float(geo.detector_offset),
    )

    if geometry_kind == "parallel":
        geom = odl.tomo.Parallel2dGeometry(apart, dpart)
    elif geometry_kind == "fan":
        geom = odl.tomo.FanBeamGeometry(
            apart,
            dpart,
            src_radius=float(geo.source_distance),
            det_radius=float(geo.detector_distance),
        )
    else:
        raise ValueError(f"Unknown geometry_kind: {geometry_kind}")

    ray_trafo = RayTransform(space, geom, impl=impl, use_cache=True)
    fbp = odl.tomo.fbp_op(ray_trafo, filter_type="Ram-Lak")

    _ = ray_trafo(phantom_el)
    _ = fbp(ray_trafo(phantom_el))

    sync_dev = torch.device("cuda") if impl == "astra_cuda" and torch.cuda.is_available() else None
    proj_ms, proj_std = _time_runs(lambda: ray_trafo(phantom_el), runs=runs, warmup=warmup, sync_device=sync_dev)
    sino = ray_trafo(phantom_el)

    recon_ms, recon_std = _time_runs(lambda: fbp(sino), runs=runs, warmup=warmup, sync_device=sync_dev)
    recon = fbp(sino)

    recon_np = np.asarray(recon).astype(np.float32, copy=False)
    psnr = _psnr_db(phantom_2d, recon_np, data_range=float(phantom_2d.max() - phantom_2d.min()))
    return MethodResult(method=method, proj_ms=proj_ms, recon_ms=recon_ms, psnr_db=psnr, proj_std_ms=proj_std, recon_std_ms=recon_std)


# ----------------------------- Bench (ASTRA 3D) -----------------------------


def _bench_astra_cone_cuda(
    phantom_2d: np.ndarray,
    runs: int,
    warmup: int,
) -> MethodResult:
    if not ASTRA_AVAILABLE:
        return MethodResult(method="ASTRA CUDA", proj_ms=None, recon_ms=None, psnr_db=None, note="ASTRA not available")

    geo = _make_tactomo_cone()
    proj_geom, vol_geom = _astra_cone_geoms(geo)
    vol_np = _stack_to_volume(phantom_2d, nz=geo.volume_size[2])

    sync_dev = torch.device("cuda") if torch.cuda.is_available() else None

    # 3D 工作量极大：默认用单次计时并复用输出，避免重复跑多遍导致耗时过长
    # 注意：returnData=False 避免把巨大的 sinogram 从 GPU 拷回 CPU（会显著增加时间/内存且不影响 FDK）。
    proj_ms, sino_id = _time_once(
        lambda: astra.create_sino3d_gpu(vol_np, proj_geom, vol_geom, returnData=False),
        sync_device=sync_dev,
    )
    rec_id = astra.data3d.create("-vol", vol_geom)

    cfg = astra.astra_dict("FDK_CUDA")
    cfg["ReconstructionDataId"] = rec_id
    cfg["ProjectionDataId"] = sino_id
    alg_id = astra.algorithm.create(cfg)

    try:
        recon_ms, _ = _time_once(lambda: astra.algorithm.run(alg_id), sync_device=sync_dev)
        rec = np.asarray(astra.data3d.get(rec_id), dtype=np.float32)
        mid = rec.shape[2] // 2
        psnr = _psnr_db(phantom_2d, rec[:, :, mid], data_range=float(phantom_2d.max() - phantom_2d.min()))
        return MethodResult(
            method="ASTRA CUDA",
            proj_ms=proj_ms,
            recon_ms=recon_ms,
            psnr_db=psnr,
            proj_std_ms=None,
            recon_std_ms=None,
            note="PSNR 为中间层切片",
        )
    finally:
        astra.algorithm.delete(alg_id)
        astra.data3d.delete(sino_id)
        astra.data3d.delete(rec_id)


# ----------------------------- Reporting -----------------------------


def _format_cell(v: Optional[float], ndigits: int = 2) -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "N/A"
    return f"{v:.{ndigits}f}"


def _print_table(title: str, results: List[MethodResult]) -> None:
    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)
    header = f"{'Method':<18} | {'Proj (ms)':>10} | {'Recon (ms)':>10} | {'PSNR (dB)':>10} | Note"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.method:<18} | {_format_cell(r.proj_ms):>10} | {_format_cell(r.recon_ms):>10} | {_format_cell(r.psnr_db):>10} | {r.note}"
        )


def _plot_benchmark_svg(
    out_path: Path,
    geom_order: List[str],
    method_order: List[str],
    metrics: Dict[str, Dict[str, MethodResult]],
) -> None:
    _ensure_dir(out_path)

    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    plt.style.use(style)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=120)
    fig.suptitle("TacTomo Benchmark (Analytical Reconstruction)", fontsize=14, fontweight="bold")

    metric_specs = [
        ("proj_ms", "Forward Projection Time (ms)"),
        ("recon_ms", "Analytical Reconstruction Time (ms)"),
        ("psnr_db", "Projection→Reconstruction PSNR (dB)"),
    ]

    x = np.arange(len(geom_order), dtype=np.float32)
    width = 0.18

    palette = {
        "TacTomo": "#1f77b4",
        "ASTRA CUDA": "#ff7f0e",
        "ODL+ASTRA CUDA": "#2ca02c",
        "ASTRA CPU": "#7f7f7f",
    }

    for ax, (key, title) in zip(axes, metric_specs, strict=True):
        for mi, method in enumerate(method_order):
            vals: List[float] = []
            for geom in geom_order:
                r = metrics[geom].get(method)
                v = getattr(r, key) if r is not None else None
                vals.append(float(v) if v is not None else float("nan"))

            offset = (mi - (len(method_order) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                label=method,
                color=palette.get(method, None),
                alpha=0.95,
            )

            for b, v in zip(bars, vals, strict=True):
                if math.isnan(v):
                    ax.text(
                        b.get_x() + b.get_width() * 0.5,
                        0.0,
                        "N/A",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        rotation=90,
                        color="#666666",
                    )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(geom_order, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(bottom=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(method_order),
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))

    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


# ----------------------------- Main -----------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs2d", type=int, default=10, help="2D 计时 runs（不含 warmup）")
    parser.add_argument("--runs3d", type=int, default=1, help="3D 计时 runs（不含 warmup）")
    parser.add_argument("--warmup2d", type=int, default=1, help="2D warmup 次数")
    parser.add_argument(
        "--warmup3d",
        type=int,
        default=0,
        help="3D warmup 次数（默认 0：避免额外大规模 forward/backward；Taichi 编译已用小张量预热）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path("docs/assets/benchmark.svg")),
        help="输出 SVG 路径（建议放到 docs/assets）",
    )
    parser.add_argument("--skip_cone", action="store_true", help="跳过 Cone-beam 基准（仅用于快速验证脚本）")
    args = parser.parse_args()

    phantom_2d = _load_test_phantom_2d()
    data_range = float(phantom_2d.max() - phantom_2d.min())
    print(
        f"[Info] Phantom: {phantom_2d.shape}, range=[{phantom_2d.min():.4f},{phantom_2d.max():.4f}], data_range={data_range:.4f}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Torch device: {device}")
    print(f"[Info] ASTRA available: {ASTRA_AVAILABLE}")
    print(f"[Info] ODL available: {ODL_AVAILABLE}")

    results_by_geom: Dict[str, List[MethodResult]] = {}

    # ---------------- Parallel ----------------
    geo_parallel = _make_tactomo_parallel()
    parallel_results: List[MethodResult] = []

    parallel_results.append(
        _bench_tactomo_2d(
            "TacTomo",
            geo_parallel,
            phantom_2d,
            config=ttm.FBPConfig(),
            runs=int(args.runs2d),
            warmup=int(args.warmup2d),
            device=device,
        )
    )

    if ASTRA_AVAILABLE:
        parallel_results.append(
            _bench_astra_parallel(
                "ASTRA CUDA",
                geo_parallel,
                phantom_2d,
                int(args.runs2d),
                int(args.warmup2d),
                use_cuda=True,
            )
        )
        parallel_results.append(
            _bench_astra_parallel(
                "ASTRA CPU",
                geo_parallel,
                phantom_2d,
                int(args.runs2d),
                int(args.warmup2d),
                use_cuda=False,
            )
        )
    else:
        parallel_results.append(MethodResult("ASTRA CUDA", None, None, None, note="ASTRA not available"))
        parallel_results.append(MethodResult("ASTRA CPU", None, None, None, note="ASTRA not available"))

    if ODL_AVAILABLE:
        parallel_results.append(
            _bench_odl_2d(
                "ODL+ASTRA CUDA",
                "astra_cuda",
                "parallel",
                geo_parallel,
                phantom_2d,
                int(args.runs2d),
                int(args.warmup2d),
            )
        )
    else:
        parallel_results.append(MethodResult("ODL+ASTRA CUDA", None, None, None, note="ODL not available"))

    results_by_geom["Parallel"] = parallel_results
    _print_table("Parallel-beam (FBP)", parallel_results)
    _cleanup_cuda(device)

    # ---------------- Fan ----------------
    geo_fan = _make_tactomo_fan()
    fan_results: List[MethodResult] = []

    fan_results.append(
        _bench_tactomo_2d(
            "TacTomo",
            geo_fan,
            phantom_2d,
            config=ttm.FBPConfig(),
            runs=int(args.runs2d),
            warmup=int(args.warmup2d),
            device=device,
        )
    )

    if ASTRA_AVAILABLE:
        fan_results.append(_bench_astra_fan_cuda(geo_fan, phantom_2d, int(args.runs2d), int(args.warmup2d)))
    else:
        fan_results.append(MethodResult("ASTRA CUDA", None, None, None, note="ASTRA not available"))

    if ODL_AVAILABLE:
        fan_results.append(
            _bench_odl_2d(
                "ODL+ASTRA CUDA",
                "astra_cuda",
                "fan",
                geo_fan,
                phantom_2d,
                int(args.runs2d),
                int(args.warmup2d),
            )
        )
        fan_cpu = _bench_odl_2d(
            "ASTRA CPU",
            "astra_cpu",
            "fan",
            geo_fan,
            phantom_2d,
            int(args.runs2d),
            int(args.warmup2d),
        )
        fan_cpu.note = "ASTRA CPU FBP（官方）不支持 fan-beam，改用 ODL astra_cpu"
        fan_results.append(fan_cpu)
    else:
        fan_results.append(MethodResult("ODL+ASTRA CUDA", None, None, None, note="ODL not available"))
        fan_results.append(MethodResult("ASTRA CPU", None, None, None, note="ODL not available"))

    results_by_geom["Fan"] = fan_results
    _print_table("Fan-beam (FBP)", fan_results)
    _cleanup_cuda(device)

    # ---------------- Cone ----------------
    cone_results: List[MethodResult] = []
    if args.skip_cone:
        cone_results = [
            MethodResult("TacTomo", None, None, None, note="skipped"),
            MethodResult("ASTRA CUDA", None, None, None, note="skipped"),
            MethodResult("ODL+ASTRA CUDA", None, None, None, note="ODL 无 FDK（当前版本）"),
            MethodResult("ASTRA CPU", None, None, None, note="ASTRA CPU 不支持 3D"),
        ]
    else:
        try:
            cone_results.append(
                _bench_tactomo_cone(
                    phantom_2d,
                    runs=int(args.runs3d),
                    warmup=int(args.warmup3d),
                    device=device,
                )
            )
        except Exception as e:
            cone_results.append(
                MethodResult("TacTomo", None, None, None, note=f"Exception: {type(e).__name__}")
            )

        if ASTRA_AVAILABLE and getattr(astra, "use_cuda", lambda: False)():
            try:
                cone_results.append(
                    _bench_astra_cone_cuda(
                        phantom_2d,
                        runs=int(args.runs3d),
                        warmup=int(args.warmup3d),
                    )
                )
            except Exception as e:
                cone_results.append(
                    MethodResult(
                        "ASTRA CUDA", None, None, None, note=f"Exception: {type(e).__name__}"
                    )
                )
        else:
            cone_results.append(
                MethodResult("ASTRA CUDA", None, None, None, note="ASTRA CUDA not available")
            )

        cone_results.append(MethodResult("ODL+ASTRA CUDA", None, None, None, note="ODL 无 FDK（当前版本）"))
        cone_results.append(MethodResult("ASTRA CPU", None, None, None, note="ASTRA CPU 不支持 3D"))

    results_by_geom["Cone"] = cone_results
    _print_table("Cone-beam (FDK)", cone_results)

    # ---------------- Plot ----------------
    method_order = ["TacTomo", "ASTRA CUDA", "ODL+ASTRA CUDA", "ASTRA CPU"]
    geom_order = ["Parallel", "Fan", "Cone"]

    metrics: Dict[str, Dict[str, MethodResult]] = {g: {r.method: r for r in results_by_geom[g]} for g in geom_order}

    out_path = Path(args.out)
    _plot_benchmark_svg(out_path, geom_order, method_order, metrics)
    print(f"\n[OK] Benchmark figure saved to: {out_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
