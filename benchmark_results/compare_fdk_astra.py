"""Compare TacTomo and ASTRA FDK on analytic and optional measured projections.

Use --resident-benchmark for additional GPU-resident timings on a 160³ volume.
Use ASTRA 2.5.0 for the linked-buffer comparison.
"""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import astra
import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig, intensity_to_line_integrals


def analytic_spheres(geometry):
    source, detector, u_step, v_step = np.split(geometry.view_vectors, 4, axis=1)
    nu, nv = geometry.detector_size
    u = np.arange(nu) - (nu - 1) / 2
    v = np.arange(nv) - (nv - 1) / 2
    direction = (
        (detector - source)[:, None, None, :]
        + u[None, :, None, None] * u_step[:, None, None, :]
        + v[None, None, :, None] * v_step[:, None, None, :]
    )
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    axes = [
        (np.arange(size) - (size - 1) / 2) * spacing
        for size, spacing in zip(geometry.volume_size, geometry.voxel_size)
    ]
    coordinates = np.meshgrid(*axes, indexing="ij", sparse=True)

    projection = np.zeros(direction.shape[:-1], dtype=np.float32)
    phantom = np.zeros(geometry.volume_size, dtype=np.float32)
    cores = []
    for center, radius, attenuation in (
        ((-4.0, 1.3, -1.1), 6.0, 0.034),
        ((7.5, -5.0, 4.8), 3.5, 0.022),
        ((3.5, 7.2, -5.1), 2.7, 0.045),
    ):
        delta = np.asarray(center) + geometry.volume_center - source
        dot = np.einsum("auvi,ai->auv", direction, delta)
        perpendicular_sq = np.sum(delta**2, axis=1)[:, None, None] - dot**2
        projection += 2 * attenuation * np.sqrt(np.maximum(radius**2 - perpendicular_sq, 0))
        radius_sq = sum((axis - origin)**2 for axis, origin in zip(coordinates, center))
        phantom[radius_sq <= radius**2] = attenuation
        cores.append((radius_sq <= (0.5 * radius)**2, attenuation))
    return projection, phantom, cores


def astra_geometries(geometry, *, short_scan=False):
    nu, nv = geometry.detector_size
    nx, ny, nz = geometry.volume_size
    extents = [center + limit * extent / 2 for center, extent in zip(geometry.volume_center, geometry.fov)
               for limit in (-1, 1)]
    volume = astra.create_vol_geom(ny, nx, nz, *extents)
    vectors = geometry.view_vectors
    if short_scan:
        # ASTRA's Parker weights assume its standard cone U direction.
        # Reverse the U axis in both the geometry and the samples to keep the rays.
        vectors[:, 6:9] *= -1
    panel = astra.create_proj_geom("cone_vec", nv, nu, vectors)
    return panel, volume


def astra_fdk_config(projection_id, volume_id, *, short_scan=False):
    config = astra.astra_dict("FDK_CUDA")
    config["ProjectionDataId"] = projection_id
    config["ReconstructionDataId"] = volume_id
    config["option"] = {"FilterType": "ram-lak", "GPUindex": torch.cuda.current_device()}
    if short_scan:
        config["option"]["ShortScan"] = True
    return config


def astra_reconstruct(projection, geometry, *, short_scan=False):
    # TacTomo uses AUV/XYZ. ASTRA uses VAU/ZYX in its NumPy interface.
    panel, volume = astra_geometries(geometry, short_scan=short_scan)
    if short_scan:
        projection = projection[:, ::-1, :]
    data_ids = []
    try:
        data_ids.append(astra.data3d.create("-sino", panel, np.ascontiguousarray(projection.transpose(2, 0, 1))))
        data_ids.append(astra.data3d.create("-vol", volume))
        scan, output = data_ids
        algorithm = astra.algorithm.create(astra_fdk_config(scan, output, short_scan=short_scan))
        try:
            astra.algorithm.run(algorithm)
            return astra.data3d.get(output).transpose(2, 1, 0)
        finally:
            astra.algorithm.delete(algorithm)
    finally:
        astra.data3d.delete(data_ids)


@contextmanager
def linked_astra_fdk(projection, output, geometry):
    panel, volume = astra_geometries(geometry)
    ids = []
    try:
        ids.append(astra.data3d.link("-sino", panel, projection))
        ids.append(astra.data3d.link("-vol", volume, output))
        algorithm = astra.algorithm.create(astra_fdk_config(*ids))
        try:
            yield lambda: astra.algorithm.run(algorithm)
        finally:
            astra.algorithm.delete(algorithm)
    finally:
        if ids:
            astra.data3d.delete(ids)


def timed_cuda(operation, device, runs, *, prepare=None):
    samples = []
    for _ in range(runs):
        if prepare is not None:
            prepare()
        torch.cuda.synchronize(device)
        start = perf_counter()
        output = operation()
        torch.cuda.synchronize(device)
        samples.append((perf_counter() - start) * 1000)
        del output
    return {"median_ms": median(samples), "samples_ms": samples}


def sampled_cuda_memory(operation, device, *, prepare=None):
    # Device-wide sampling is separate from timing. ASTRA's CUDA allocations
    # bypass Torch, and transient allocations between samples can be missed.
    if prepare is not None:
        prepare()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    allocated = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    initial_free = torch.cuda.mem_get_info(device)[0]
    samples = [initial_free]
    stop = Event()

    def sample():
        while not stop.wait(0.001):
            samples.append(torch.cuda.mem_get_info(device)[0])

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        output = operation()
        torch.cuda.synchronize(device)
        samples.append(torch.cuda.mem_get_info(device)[0])
        del output
    finally:
        stop.set()
        monitor.join()
    return {
        "sampled_device_peak_extra_mib": (initial_free - min(samples)) / 2**20,
        "torch_peak_extra_mib": (torch.cuda.max_memory_allocated(device) - allocated) / 2**20,
        "samples_including_start_and_end": len(samples),
    }


def export_resident_trace(operation, device, path):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        operation()
        torch.cuda.synchronize(device)
    trace.export_chrome_trace(str(path))


def run_resident_benchmark(runs, trace_dir):
    device = torch.device("cuda", torch.cuda.current_device())
    geometry = ConeBeamGeometry(
        volume_size=(160, 160, 160), n_angles=240,
        detector_size=(256, 224), detector_spacing=(0.3, 0.3),
        source_distance=100, detector_distance=60, voxel_size=(0.24, 0.24, 0.24),
    )
    projections, _, _ = analytic_spheres(geometry)
    native_projection = torch.from_numpy(projections).to(device)
    astra_source = native_projection.permute(2, 0, 1).contiguous()
    astra_scratch = torch.empty_like(astra_source)
    astra_output = torch.empty(tuple(reversed(geometry.volume_size)), device=device, dtype=torch.float32)
    if not torch.equal(astra_source.permute(1, 2, 0), native_projection):
        raise RuntimeError("GPU layout conversion changed the projection samples")
    simulator = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device=device),
        reconstruction=FDKConfig(memory_mode="full"),
    )

    def native_run():
        return simulator.reconstruct(native_projection)

    def astra_reset():
        astra_scratch.copy_(astra_source)

    torch.cuda.synchronize(device)
    setup_start = perf_counter()
    with linked_astra_fdk(astra_scratch, astra_output, geometry) as astra_run:
        torch.cuda.synchronize(device)
        astra_link_setup_ms = (perf_counter() - setup_start) * 1000

        def astra_preserving():
            astra_reset()
            # ASTRA 2.5 launches its own CUDA streams.
            torch.cuda.synchronize(device)
            astra_run()

        for _ in range(2):
            native_run()
            torch.cuda.synchronize(device)
            astra_preserving()
        timings = {
            "tactomo_resident": timed_cuda(native_run, device, runs),
            "astra_consuming_resident": timed_cuda(astra_run, device, runs, prepare=astra_reset),
            "astra_preserving_resident": timed_cuda(astra_preserving, device, runs),
            "astra_reset_copy_vau": timed_cuda(astra_reset, device, runs),
            "input_repack_auv_to_vau": timed_cuda(lambda: native_projection.permute(2, 0, 1).contiguous(), device, runs),
            "output_repack_zyx_to_xyz": timed_cuda(lambda: astra_output.permute(2, 1, 0).contiguous(), device, runs),
        }
        memory = {
            "tactomo_resident": sampled_cuda_memory(native_run, device),
            "astra_preserving_resident": sampled_cuda_memory(astra_preserving, device),
        }
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            export_resident_trace(native_run, device, trace_dir / "tactomo-resident-fdk.json")
            export_resident_trace(astra_preserving, device, trace_dir / "astra-resident-fdk.json")

        native = native_run().cpu().numpy()
        astra_preserving()
        torch.cuda.synchronize(device)
        linked = astra_output.cpu().numpy().transpose(2, 1, 0)
        astra_mutated_scratch = not torch.equal(astra_scratch, astra_source)

    astra_host = astra_reconstruct(projections, geometry)
    if not np.array_equal(native_projection.cpu().numpy(), projections):
        raise RuntimeError("TacTomo changed its caller-owned projection samples")
    return {
        "projection_shape_auv": list(projections.shape),
        "volume_shape_xyz": list(geometry.volume_size),
        "voxel_spacing_xyz_mm": list(geometry.voxel_size),
        "detector_spacing_uv_mm": list(geometry.detector_spacing),
        "source_to_isocenter_mm": geometry.source_distance,
        "source_to_detector_mm": geometry.source_distance + geometry.detector_distance,
        "filter": "ramp / ram-lak, 360 degrees, no Parker weights",
        "input_layout_bridge_bitwise_exact": True,
        "astra_linked_output_equal_to_host_object": bool(np.array_equal(linked, astra_host)),
        "astra_linked_relative_l2_to_host_object": relative_l2(linked, astra_host),
        "tactomo_relative_l2_to_astra": relative_l2(native, linked),
        "astra_mutated_linked_scratch": astra_mutated_scratch,
        "astra_projection_and_volume_link_setup_ms": astra_link_setup_ms,
        "projection_buffer_mib_each": native_projection.nbytes / 2**20,
        "output_buffer_mib_each": astra_output.nbytes / 2**20,
        "timing_semantics": (
            "Device-synchronized wall time after two warmups. Native reconstruction allocates its returned volume. "
            "ASTRA reuses linked output and a preallocated mutable projection. The consuming timer excludes "
            "restoring that projection. The preserving timer includes an on-device copy from a separate master. "
            "Layout repacks allocate new contiguous tensors and are timed separately."
        ),
        "memory_semantics": (
            "Separate runs with ~1 ms device-wide sampling above already-resident buffers, plus exact Torch-only "
            "allocator deltas. The device sampler can miss transient allocations and includes other device activity."
        ),
        "timings": timings,
        "memory": memory,
    }


def relative_l2(result, reference):
    return float(np.linalg.norm(result - reference) / np.linalg.norm(reference))


def tactomo_reconstruct(projections, geometry, *, workspace_bytes):
    full = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device="cuda"),
        reconstruction=FDKConfig(memory_mode="full"),
    )
    stream = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device="cuda"),
        reconstruction=FDKConfig(memory_mode="stream", offload_output=True, workspace_bytes=workspace_bytes),
    )
    data = torch.from_numpy(projections)
    return full.reconstruct(data.to(full.device)).cpu().numpy(), stream.reconstruct(data).numpy()


def run_case(offset, *, short_scan=False):
    geometry = ConeBeamGeometry(
        volume_size=(64, 56, 48), n_angles=180,
        detector_size=(120, 88), detector_spacing=(0.6, 0.6),
        source_distance=100, detector_distance=60, detector_offset=offset,
        voxel_size=(0.6, 0.6, 0.6),
    )
    if short_scan:
        start = 0.31
        geometry = replace(
            geometry, n_angles=244, angle_range=(start, start + geometry.min_short_scan_angle),
            angle_endpoint=False,
        )
    projections, phantom, cores = analytic_spheres(geometry)
    astra_result = astra_reconstruct(projections, geometry, short_scan=short_scan)
    native, streamed = tactomo_reconstruct(projections, geometry, workspace_bytes=256 * 1024)
    return {
        "detector_offset_mm": offset,
        "scan_span_deg": math.degrees(geometry.scan_range),
        "astra_relative_l2_to_phantom": relative_l2(astra_result, phantom),
        "tactomo_relative_l2_to_phantom": relative_l2(native, phantom),
        "tactomo_relative_l2_to_astra": relative_l2(native, astra_result),
        "stream_relative_l2_to_full": relative_l2(streamed, native),
        "core_relative_errors_tactomo": [float(native[mask].mean() / value - 1) for mask, value in cores],
        "core_relative_errors_astra": [float(astra_result[mask].mean() / value - 1) for mask, value in cores],
    }


def run_measured_case(directory):
    """Use the published thmspllgr/CBCT-Reconstruction data/360 scan."""
    from PIL import Image

    geometry = ConeBeamGeometry(
        volume_size=(128, 128, 128), n_angles=180,
        detector_size=(175, 175), detector_spacing=(2 * 127 / 343,) * 2,
        source_distance=308.7, detector_distance=149.0,
        angle_range=(0.0, -math.tau), voxel_size=(0.6, 0.6, 0.6),
    )
    raw = np.empty((geometry.n_angles, *geometry.detector_size), dtype=np.float32)
    for index in range(geometry.n_angles):
        with Image.open(directory / f"Projection{2 * index}.png") as frame:
            pixels = np.asarray(frame)
        if pixels.shape != (350, 350):
            raise ValueError(f"Expected a grayscale 350×350 frame, got {pixels.shape}.")
        raw[index] = pixels.reshape(175, 2, 175, 2).mean(axis=(1, 3))
    # The rotation axis runs along the image columns (V). Use the first
    # frame's left air strip, as the publisher does, for the per-U intensity.
    air = raw[0, :, :10].mean(axis=1, keepdims=True)
    projections = intensity_to_line_integrals(raw, flat=air).clip(0, None)
    astra_result = astra_reconstruct(projections, geometry)
    native, streamed = tactomo_reconstruct(projections, geometry, workspace_bytes=4 * 1024**2)
    x = (np.arange(geometry.volume_size[0]) - (geometry.volume_size[0] - 1) / 2) * geometry.voxel_size[0]
    covered = x[:, None] ** 2 + x[None, :] ** 2 <= 30**2
    return {
        "projection_shape_auv": projections.shape,
        "volume_shape_xyz": native.shape,
        "tactomo_relative_l2_to_astra": relative_l2(native, astra_result),
        "tactomo_relative_l2_to_astra_inside_30mm_radius": relative_l2(native[covered], astra_result[covered]),
        "stream_relative_l2_to_full": relative_l2(streamed, native),
        "stream_matches_full_elementwise": np.array_equal(streamed, native),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured-dir", type=Path, help="Path to CBCT-Reconstruction/data/360")
    parser.add_argument("--resident-benchmark", action="store_true", help="Also benchmark GPU-resident FDK")
    parser.add_argument("--resident-runs", type=int, default=5, help="Number of synchronized resident timings")
    parser.add_argument("--resident-trace-dir", type=Path, help="Optionally save resident CUDA traces")
    args = parser.parse_args()
    if args.resident_runs < 1:
        parser.error("--resident-runs must be positive")
    if args.resident_trace_dir is not None and not args.resident_benchmark:
        parser.error("--resident-trace-dir requires --resident-benchmark")
    with torch.inference_mode():
        report = {
            "torch": torch.__version__, "astra": astra.__version__,
            "gpu": torch.cuda.get_device_name(),
            "analytic_cases": [
                run_case((0.0, 0.0)),
                run_case((2.4, -1.8)),
                run_case((0.0, 0.0), short_scan=True),
            ],
        }
        if args.measured_dir is not None:
            report["measured_case"] = run_measured_case(args.measured_dir)
        if args.resident_benchmark:
            report["resident_benchmark"] = run_resident_benchmark(args.resident_runs, args.resident_trace_dir)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
