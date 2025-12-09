"""
Benchmark ODL vs CTSimulator performance (forward projection & FBP reconstruction).

策略：
- 使用与 odl_compare.py 相同的几何和参数，phantom 采用 ODL 自带 Shepp-Logan，避免外部文件依赖。
- 每项基准跑 101 次，首次视为预热（编译/缓存），后 100 次取平均。
- 分别统计：
  * ODL forward
  * CTS forward
  * ODL FBP
  * CTS FBP
"""

import time
from typing import Dict

import numpy as np
import torch
import odl

import Simulator as cts
from odl_compare import initialization, build_gemotry


def prepare_geometries():
    """构建与 odl_compare 相同的 ODL/CTS 几何与重建器。"""
    odl_param = initialization()
    ray_trafo = build_gemotry(odl_param)

    reso = 512 / 416 * 0.03
    su = 2 * np.sqrt(odl_param.param["sx"] ** 2 + odl_param.param["sy"] ** 2)
    detector_spacing = su / odl_param.param["nu_h"]

    geometry = cts.FanBeamGeometry(
        image_size=odl_param.param["nx_h"],
        n_angles=odl_param.param["nProj"],
        n_detectors=odl_param.param["nu_h"],
        source_distance=odl_param.param["dso"],
        detector_distance=odl_param.param["dde"],
        detector_spacing=detector_spacing,
        angle_range=(2 * np.pi, -2 * np.pi / odl_param.param["nProj"]),
        pixel_size=reso,
        unit="mm",
        auto_validate_sampling=False,
    )

    simulator = cts.CTSimulator(
        geometry=geometry,
        reconstruction_method=cts.ReconstructionMethod.FBP,
        filter_type=cts.FilterType.RAMP,
        backend="torch",
        step_size=0.4,
        ray_mode='joseph'
    )

    return odl_param, ray_trafo, simulator


def benchmark(name: str, fn, runs: int = 101) -> Dict[str, float]:
    """重复运行 fn，忽略首轮预热，返回平均耗时（秒）。"""
    times = []
    for i in range(runs):
        t0 = time.time()
        fn()
        dt = time.time() - t0
        if i > 0:  # skip warmup
            times.append(dt)
    avg = float(np.mean(times))
    print(f"{name:<28}: {avg*1000:8.3f} ms (avg over {runs-1} runs, warmup skipped)")
    return {"name": name, "avg_s": avg}


def main():
    # 后端与体模
    odl_param, ray_trafo, simulator = prepare_geometries()
    phantom = odl.phantom.shepp_logan(ray_trafo.domain, modified=True)
    phantom_np = np.array(phantom).astype(np.float32)

    # 预备数据
    phantom_torch = torch.from_numpy(phantom_np).to(simulator.device)

    # ODL组件
    odl_fbp = odl.tomo.fbp_op(ray_trafo, filter_type="Ram-Lak")

    # 预计算基准数据（供重建基准使用）
    odl_sino_np = np.array(ray_trafo(phantom_np)).astype(np.float32)
    cts_sino = simulator.forward_project(phantom_torch)
    cts_sino_np = cts_sino.detach().cpu().numpy().astype(np.float32)

    print("\n==== Benchmark: Forward Projection ====")
    benchmark(
        "ODL forward",
        lambda: np.array(ray_trafo(phantom_np), dtype=np.float32),
    )
    benchmark(
        "CTS forward",
        lambda: simulator.forward_project(phantom_torch),
    )

    print("\n==== Benchmark: FBP Reconstruction ====")
    benchmark(
        "ODL FBP (from ODL sino)",
        lambda: np.array(odl_fbp(odl_sino_np), dtype=np.float32),
    )
    benchmark(
        "CTS FBP (from ODL sino)",
        lambda: simulator.reconstruct(torch.from_numpy(odl_sino_np).to(simulator.device)),
    )
    benchmark(
        "ODL FBP (from CTS sino)",
        lambda: np.array(odl_fbp(ray_trafo.range.element(cts_sino_np)), dtype=np.float32),
    )
    benchmark(
        "CTS FBP (from CTS sino)",
        lambda: simulator.reconstruct(cts_sino),
    )


if __name__ == "__main__":
    main()
