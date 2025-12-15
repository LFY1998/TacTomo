"""
Benchmark CTSimulator performance for three geometries:
- Parallel-beam (FBP)
- Fan-beam (FBP, with optional ODL comparison)
- Cone-beam (FDK)

Notes
-----
- Torch CUDA ops are async; this script synchronizes around timed calls.
- Cone-beam 3D workload is much heavier, so it uses fewer iterations by default.
"""

import gc
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

import Simulator as cts


def _cuda_sync(device: Optional[torch.device]) -> None:
    if device is None or device.type != "cuda":
        return
    try:
        torch.cuda.synchronize(device)
    except TypeError:
        torch.cuda.synchronize()


def _cuda_cleanup(device: Optional[torch.device]) -> None:
    if device is None or device.type != "cuda":
        return
    gc.collect()
    torch.cuda.empty_cache()


def benchmark(
    name: str,
    fn,
    runs: int = 101,
    cuda_device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Repeatedly run fn and report avg time (skip the first warmup run)."""
    times = []
    for i in range(runs):
        _cuda_sync(cuda_device)
        t0 = time.perf_counter()
        fn()
        _cuda_sync(cuda_device)
        dt = time.perf_counter() - t0
        if i > 0:
            times.append(dt)
    avg = float(np.mean(times))
    print(f"{name:<28}: {avg*1000:8.3f} ms (avg over {runs-1} runs, warmup skipped)")
    return {"name": name, "avg_s": avg}


def _prepare_fanbeam_odl_cts():
    import odl  # local import to keep dependencies scoped
    from odl_compare import initialization, build_gemotry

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
        ray_mode="joseph",
    )

    return odl, odl_param, ray_trafo, simulator, reso, detector_spacing


def _make_sphere_phantom(volume_size: Tuple[int, int, int], radius: float = 0.35) -> torch.Tensor:
    nx, ny, nz = volume_size
    x = np.linspace(-1.0, 1.0, nx, dtype=np.float32)[:, None, None]
    y = np.linspace(-1.0, 1.0, ny, dtype=np.float32)[None, :, None]
    z = np.linspace(-1.0, 1.0, nz, dtype=np.float32)[None, None, :]
    sphere = ((x * x + y * y + z * z) <= (radius * radius)).astype(np.float32)
    return torch.from_numpy(sphere)


def main():
    # ---------------- Fan-beam (ODL vs CTS) ----------------
    odl, odl_param, ray_trafo, simulator, reso, detector_spacing = _prepare_fanbeam_odl_cts()

    phantom = odl.phantom.shepp_logan(ray_trafo.domain, modified=True)
    phantom_np = np.array(phantom).astype(np.float32)
    phantom_torch = torch.from_numpy(phantom_np).to(simulator.device)

    odl_fbp = odl.tomo.fbp_op(ray_trafo, filter_type="Ram-Lak")

    odl_sino_np = np.array(ray_trafo(phantom_np)).astype(np.float32)
    cts_sino = simulator.forward_project(phantom_torch)
    cts_sino_np = cts_sino.detach().cpu().numpy().astype(np.float32)

    print("\n==== Benchmark: Fan-beam (Forward) ====")
    benchmark("ODL fan forward", lambda: np.array(ray_trafo(phantom_np), dtype=np.float32))
    benchmark(
        "CTS fan forward",
        lambda: simulator.forward_project(phantom_torch),
        cuda_device=simulator.device,
    )

    print("\n==== Benchmark: Fan-beam (FBP) ====")
    benchmark("ODL fan FBP (ODL sino)", lambda: np.array(odl_fbp(odl_sino_np), dtype=np.float32))
    benchmark(
        "CTS fan FBP (ODL sino)",
        lambda: simulator.reconstruct(torch.from_numpy(odl_sino_np).to(simulator.device)),
        cuda_device=simulator.device,
    )
    benchmark(
        "ODL fan FBP (CTS sino)",
        lambda: np.array(odl_fbp(ray_trafo.range.element(cts_sino_np)), dtype=np.float32),
    )
    benchmark(
        "CTS fan FBP (CTS sino)",
        lambda: simulator.reconstruct(cts_sino),
        cuda_device=simulator.device,
    )

    # ---------------- Parallel-beam (CTS) ----------------
    parallel_geometry = cts.ParallelBeamGeometry(
        image_size=odl_param.param["nx_h"],
        n_angles=odl_param.param["nProj"],
        n_detectors=odl_param.param["nu_h"],
        detector_spacing=detector_spacing,
        angle_range=(0.0, np.pi),
        pixel_size=reso,
        unit="mm",
        auto_validate_sampling=False,
    )
    parallel_sim = cts.CTSimulator(
        geometry=parallel_geometry,
        reconstruction_method=cts.ReconstructionMethod.FBP,
        filter_type=cts.FilterType.RAMP,
        backend="torch",
        step_size=0.4,
        ray_mode="joseph",
        device=simulator.device,
    )
    phantom_torch_parallel = phantom_torch.to(parallel_sim.device)
    parallel_sino = parallel_sim.forward_project(phantom_torch_parallel)

    print("\n==== Benchmark: Parallel-beam (CTS) ====")
    benchmark(
        "CTS parallel forward",
        lambda: parallel_sim.forward_project(phantom_torch_parallel),
        cuda_device=parallel_sim.device,
    )
    benchmark(
        "CTS parallel FBP",
        lambda: parallel_sim.reconstruct(parallel_sino),
        cuda_device=parallel_sim.device,
    )

    # Free 2D large tensors before 3D benchmark.
    del cts_sino, cts_sino_np, parallel_sino
    _cuda_cleanup(simulator.device)

    # ---------------- Cone-beam (CTS) ----------------
    RUNS_3D = 11  # 1 warmup + 10 timed
    vol_size = (256, 256, 256)
    voxel_size = (0.5, 0.5, 0.5)  # mm
    det_size = (512, 512)  # (U,V)
    det_spacing_uv = (0.5, 0.5)  # mm
    SOD = 600.0  # mm
    SDD = 1000.0  # mm

    vol3d = _make_sphere_phantom(vol_size).to(simulator.device)

    conebeam_geometry = cts.ConeBeamGeometry(
        volume_size=vol_size,
        n_angles=360,
        detector_size=det_size,
        detector_spacing=det_spacing_uv,
        detector_offset=(0.0, 0.0),
        source_distance=SOD,
        detector_distance=SDD - SOD,
        angle_range=(0.0, 2 * np.pi),
        voxel_size=voxel_size,
        unit="mm",
        auto_validate_sampling=False,
    )
    conebeam_sim = cts.CTSimulator(
        geometry=conebeam_geometry,
        reconstruction_method=cts.ReconstructionMethod.FDK,
        filter_type=cts.FilterType.RAMP,
        backend="torch",
        step_size=0.4,
        ray_mode="joseph",
        device=simulator.device,
    )

    conebeam_proj = conebeam_sim.forward_project(vol3d)

    print("\n==== Benchmark: Cone-beam (CTS, FDK) ====")
    benchmark(
        "CTS conebeam forward",
        lambda: conebeam_sim.forward_project(vol3d),
        runs=RUNS_3D,
        cuda_device=conebeam_sim.device,
    )
    benchmark(
        "CTS conebeam FDK",
        lambda: conebeam_sim.reconstruct(conebeam_proj),
        runs=RUNS_3D,
        cuda_device=conebeam_sim.device,
    )


if __name__ == "__main__":
    main()

