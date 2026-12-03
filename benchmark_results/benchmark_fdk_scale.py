"""Compare FDK memory modes on a synthetic scan at the historical C-arm scale.

The benchmark prints JSON Lines. Example small smoke run on one idle GPU:

    CUDA_VISIBLE_DEVICES=1 python benchmark_results/benchmark_fdk_scale.py \
        --binning 16 --mode full --mode stream --workspace-mib 2

Binned C-arm comparison with both result placements:

    python benchmark_results/benchmark_fdk_scale.py --device cuda:0 --binning 2 \
        --mode full --mode auto --mode stream --output-device cpu --output-device cuda \
        --workspace-mib 128 --workspace-mib 512 --warmup 1 --runs 3 --threads 4

Binning retains the physical volume and detector extents and the scan arc.
The analytic projections are generated once on the CPU before measurement.
Device output is copied to the CPU for accuracy checks outside timing and peak
memory measurements. Use the same filter and first successful result as the
numerical reference across modes, budgets and output devices in each run.
Use --compare-pageable-offload to compare both output transfers under the
view-major schedule. Use --compare-pageable-input to isolate projection
uploads with the default streaming schedule and the same output placement.
"""

import argparse
from contextlib import nullcontext
from inspect import signature
import json
import math
from pathlib import Path
import resource
import statistics
import sys
import tempfile
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import tactomo
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig, FilterType
from tactomo.ct.geometry import SamplingValidator


MIB = 2**20
SPHERES = (
    ("background", (-8.0, 4.0, -7.0), 32.0, 0.020),
    ("dense", (31.0, -17.0, 29.0), 11.0, 0.037),
    ("low_contrast", (-24.0, 20.0, 32.0), 8.0, 0.023),
)


def make_geometry(binning):
    volume = (576, 576, 690)
    detector = (1344, 1344)
    shape = tuple(math.ceil(size / binning) for size in volume)
    panel = tuple(math.ceil(size / binning) for size in detector)
    return ConeBeamGeometry(
        volume_size=shape,
        voxel_size=tuple(0.24 * original / reduced for original, reduced in zip(volume, shape)),
        n_angles=max(2, math.ceil(472 / binning)),
        detector_size=panel,
        detector_spacing=tuple(0.154 * original / reduced for original, reduced in zip(detector, panel)),
        source_distance=779.22034,
        detector_distance=1158.7292 - 779.22034,
        detector_offset=(-4.70471546, 16.1262367),
        angle_range=(0.0, math.radians(239.279569)),
        unit="mm",
    )


def analytic_projection(geometry, angle_chunk):
    """Independent chord integrals, using only one small angle block of double precision scratch."""
    nu, nv = geometry.detector_size
    du, dv = geometry.detector_spacing
    ou, ov = geometry.detector_offset
    u = (np.arange(nu, dtype=np.float64) - (nu - 1) / 2) * du + ou
    v = (np.arange(nv, dtype=np.float64) - (nv - 1) / 2) * dv + ov
    sod = geometry.source_distance
    sdd = sod + geometry.detector_distance
    inv_ray_length_squared = 1 / (sdd**2 + u[:, None] ** 2 + v**2)
    angles = geometry.angles.astype(np.float64)
    cosine, sine = np.cos(angles), np.sin(angles)
    output = np.empty((geometry.n_angles, nu, nv), dtype=np.float32)

    for start in range(0, geometry.n_angles, angle_chunk):
        views = slice(start, start + angle_chunk)
        block = output[views]
        block.fill(0)
        for _, (x, y, z), radius, attenuation in SPHERES:
            radial = sod + x * cosine[views] + y * sine[views]
            tangent = -x * sine[views] + y * cosine[views]
            distance_squared = radial**2 + tangent**2 + z**2
            dot = sdd * radial[:, None] + tangent[:, None] * u
            chord = dot[:, :, None] + z * v
            # radius² - squared perpendicular distance from the sphere center.
            np.square(chord, out=chord)
            chord *= inv_ray_length_squared
            chord += (radius**2 - distance_squared)[:, None, None]
            np.maximum(chord, 0, out=chord)
            np.sqrt(chord, out=chord)
            chord *= 2 * attenuation
            np.add(block, chord, out=block, casting="unsafe")
    return torch.from_numpy(output)


def covered_roi(geometry):
    """Cylinder guaranteed to project inside the outer detector sample centers."""
    nu, nv = geometry.detector_size
    du, dv = geometry.detector_spacing
    u0, v0 = geometry.detector_offset
    sod = geometry.source_distance
    sdd = sod + geometry.detector_distance
    limit_u = (nu - 1) * du / 2 - abs(u0)
    if limit_u <= 0:
        raise ValueError("Detector binning leaves no guaranteed central region.")
    radius = sod * limit_u / math.hypot(sdd, limit_u)
    scale_z = (sod - radius) / sdd
    z_min = (v0 - (nv - 1) * dv / 2) * scale_z
    z_max = (v0 + (nv - 1) * dv / 2) * scale_z
    for name, (x, y, z), sphere_radius, _ in SPHERES:
        if (
            math.hypot(x, y) + sphere_radius > radius
            or z - sphere_radius < z_min
            or z + sphere_radius > z_max
        ):
            raise ValueError(f"Detector binning crops the guaranteed coverage of the {name} sphere.")
    return radius, z_min, z_max


def error_metrics(output, geometry, roi, baseline):
    axes = tuple(
        (np.arange(n, dtype=np.float64) - (n - 1) / 2) * step
        for n, step in zip(geometry.volume_size, geometry.voxel_size)
    )
    r_xy, z_min, z_max = roi
    z_covered = (z_min <= axes[2]) & (axes[2] <= z_max)
    # Accumulate counts, squared reconstruction error, and squared truth.
    totals = {name: np.zeros(3, dtype=np.float64) for name in ("all", "covered", "outside")}
    core_count = np.zeros(len(SPHERES), dtype=np.int64)
    core_sum = np.zeros(len(SPHERES), dtype=np.float64)
    biggest_difference = difference_sum = baseline_norm = 0.0
    for start in range(0, geometry.volume_size[0], 8):
        block = slice(start, start + 8)
        estimate = output[block]
        if not np.isfinite(estimate).all():
            raise RuntimeError("FDK produced non-finite samples.")
        x, y, z = axes[0][block, None, None], axes[1][None, :, None], axes[2][None, None, :]
        covered = (x*x + y*y <= r_xy*r_xy) & z_covered
        truth = np.zeros(estimate.shape, dtype=np.float32)
        for index, (_, (cx, cy, cz), radius, attenuation) in enumerate(SPHERES):
            distance_squared = (x - cx)**2 + (y - cy)**2 + (z - cz)**2
            truth[distance_squared <= radius**2] += attenuation
            core = distance_squared <= (radius / 2)**2
            core_count[index] += np.count_nonzero(core)
            core_sum[index] += np.sum(estimate, where=core, dtype=np.float64)

        error_squared = np.square(estimate - truth, dtype=np.float64)
        truth_squared = np.square(truth, dtype=np.float64)
        for region, mask in (("all", True), ("covered", covered), ("outside", ~covered)):
            size = estimate.size if region == "all" else np.count_nonzero(mask)
            totals[region] += (
                size, np.sum(error_squared, where=mask), np.sum(truth_squared, where=mask)
            )
        if baseline is not None:
            difference = np.subtract(estimate, baseline[block], dtype=np.float64)
            biggest_difference = max(biggest_difference, float(np.max(np.abs(difference))))
            difference_sum += np.square(difference).sum()
            baseline_norm += np.square(baseline[block], dtype=np.float64).sum()

    regions = {
        region: {
            "voxels": int(size),
            "fraction": float(size / output.size),
            "rmse_mm_inv": math.sqrt(error / size) if size else None,
            "relative_l2": math.sqrt(error / energy) if energy else None,
        }
        for region, (size, error, energy) in totals.items()
    }
    cores = {}
    for index, (name, _, _, attenuation) in enumerate(SPHERES):
        mean = float(core_sum[index] / core_count[index]) if core_count[index] else None
        cores[name] = {
            "samples": int(core_count[index]),
            "reference_mm_inv": attenuation,
            "mean_mm_inv": mean,
            "relative_bias": mean / attenuation - 1 if mean is not None else None,
        }
    result = {"analytic_error": regions, "sphere_cores": cores}
    if baseline is not None:
        result["against_first_success"] = {
            "max_abs_mm_inv": biggest_difference,
            "relative_l2": math.sqrt(difference_sum / baseline_norm) if baseline_norm else None,
            "elementwise_equal": biggest_difference == 0,
        }
    return result


def resident_mib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024 / MIB
    except OSError:
        return None
    return None


def process_hwm_mib():
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / MIB


class HostMemory:
    """Sample process RSS around each measured reconstruction on Linux."""

    def __init__(self):
        self.start = resident_mib()
        self.peak = self.start
        self.stop = Event()
        self.sampler = Thread(target=self._poll, daemon=True)

    def _sample(self):
        sample = resident_mib()
        if sample is not None:
            self.peak = sample if self.peak is None else max(sample, self.peak)

    def _poll(self):
        while not self.stop.wait(0.01):
            self._sample()

    def __enter__(self):
        self.sampler.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.sampler.join()
        self._sample()


def measure(sim, projection, warmup, runs):
    device = sim.device
    cuda = device.type == "cuda"
    times, runs_memory = [], []
    for _ in range(warmup):
        sim.reconstruct(projection)
    if cuda:
        torch.cuda.synchronize(device)

    for index in range(runs):
        if cuda:
            allocated_start = torch.cuda.memory_allocated(device)
            free, _ = torch.cuda.mem_get_info(device)
            torch.cuda.reset_peak_memory_stats(device)
        with HostMemory() as host:
            start = perf_counter()
            result = sim.reconstruct(projection)
            if cuda:
                torch.cuda.synchronize(device)
            times.append(perf_counter() - start)
        memory = {
            "rss_start_mib": host.start,
            "rss_sample_peak_mib": host.peak,
            "process_hwm_mib": process_hwm_mib(),
        }
        if cuda:
            peak = torch.cuda.max_memory_allocated(device)
            memory.update(
                cuda_free_at_start_mib=free / MIB,
                cuda_allocated_start_mib=allocated_start / MIB,
                cuda_allocated_peak_mib=peak / MIB,
                cuda_allocated_peak_extra_mib=(peak - allocated_start) / MIB,
                cuda_reserved_peak_mib=torch.cuda.max_memory_reserved(device) / MIB,
            )
        runs_memory.append(memory)
        if index + 1 < runs:
            del result
    output_device = str(result.device)
    return result.cpu().numpy(), output_device, times, runs_memory


def export_cuda_trace(simulator, projection, path):
    from torch.profiler import ProfilerActivity, profile

    # Run independently of the timing and peak-memory samples.
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        simulator.reconstruct(projection)
        torch.cuda.synchronize(simulator.device)
    trace.export_chrome_trace(str(path))


def report(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binning", type=int, default=1, help="Spatial and view reduction factor")
    parser.add_argument("--mode", action="append", choices=("auto", "full", "stream"))
    parser.add_argument("--output-device", action="append", choices=("cpu", "cuda"),
                        help="Result storage, repeat to compare both. The projection always starts on CPU.")
    parser.add_argument("--filter", choices=tuple(item.value for item in FilterType), default=FilterType.RAMP.value)
    parser.add_argument("--workspace-mib", action="append", type=float)
    parser.add_argument("--angle-chunk", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--threads", type=int, help="Number of Torch host threads. Defaults to the environment setting.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trace", type=Path, help="Export one additional CUDA run as a Chrome trace")
    parser.add_argument("--compare-pageable-offload", action="store_true",
                        help="Compare pageable and default CPU offload with view-major CUDA streaming")
    parser.add_argument("--compare-pageable-input", action="store_true",
                        help="Compare pageable and default projection upload with CUDA streaming")
    args = parser.parse_args()
    if min(args.binning, args.angle_chunk, args.runs) < 1 or args.warmup < 0:
        parser.error("binning, angle-chunk and runs must be positive, with warmup non-negative")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    workspaces = args.workspace_mib or [128.0]
    if any(not math.isfinite(value) or not 1 <= value * MIB < 2**63 for value in workspaces):
        parser.error("workspace-mib must be at least one byte and fit in a signed 64-bit byte count")
    execution = ExecutionConfig(device=args.device)
    device = execution.resolve_device()
    modes = args.mode or ["auto"]
    output_devices = args.output_device or ["cpu"]
    if "cuda" in output_devices and device.type != "cuda":
        parser.error("--output-device cuda requires CUDA computation")
    if args.compare_pageable_offload and (
        device.type != "cuda" or "stream" not in modes or "cpu" not in output_devices
    ):
        parser.error("--compare-pageable-offload requires CUDA, --mode stream and CPU output")
    if args.compare_pageable_input and (device.type != "cuda" or "stream" not in modes):
        parser.error("--compare-pageable-input requires CUDA and --mode stream")
    if args.compare_pageable_offload and args.compare_pageable_input:
        parser.error("Run pageable upload and offload comparisons separately to isolate each transfer.")
    if args.compare_pageable_offload or args.compare_pageable_input:
        from tactomo.ct.reconstruction import _fdk_streaming

        can_select_slab_major = hasattr(_fdk_streaming, "_slab_major_worthwhile")
        if args.compare_pageable_input and not hasattr(_fdk_streaming, "_PinnedViewUpload"):
            parser.error("--compare-pageable-input requires a TacTomo version with pinned projection uploads")
    cases = []
    for output_device in output_devices:
        for mode in modes:
            for mib in workspaces:
                if mode == "stream" and args.compare_pageable_offload and output_device == "cpu":
                    cases.append((mode, mib, output_device, "pageable"))
                if mode == "stream" and args.compare_pageable_input:
                    cases.append((mode, mib, output_device, "pageable_input"))
                cases.append((mode, mib, output_device, "default"))
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. For a small CPU smoke test use --device cpu --binning 16.")
    if args.trace is not None and (device.type != "cuda" or len(cases) != 1):
        parser.error("--trace requires CUDA and a single mode/workspace combination")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    supports_compute_output = "output_device" in signature(FDKConfig).parameters

    geometry = make_geometry(args.binning)
    roi = covered_roi(geometry)
    coverage = SamplingValidator.validate_conebeam(geometry)["checks"]["detector_coverage"]
    coverage.pop("view_status")
    projection_shape = (geometry.n_angles, *geometry.detector_size)
    report({
        "event": "geometry",
        "tactomo_version": tactomo.__version__,
        "tactomo_source": str(Path(tactomo.__file__).resolve()),
        "torch": torch.__version__,
        "torch_host_threads": torch.get_num_threads(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "binning": args.binning,
        "input_device": "cpu",
        "output_devices": output_devices,
        "filter": args.filter,
        "projection_shape_auv": projection_shape,
        "projection_mib": math.prod(projection_shape) * 4 / MIB,
        "volume_shape_xyz": geometry.volume_size,
        "volume_mib": math.prod(geometry.volume_size) * 4 / MIB,
        "voxel_size_mm": geometry.voxel_size,
        "detector_spacing_mm": geometry.detector_spacing,
        "detector_offset_uv_mm": geometry.detector_offset,
        "source_to_isocenter_mm": geometry.source_distance,
        "source_to_detector_mm": geometry.source_distance + geometry.detector_distance,
        "angle_range_degrees": tuple(map(math.degrees, geometry.angle_range)),
        "scan_mode": geometry.scan_mode,
        "geometry_model": "circular source path, flat detector with constant U/V offset",
        "detector_coverage": coverage,
        "guaranteed_roi_xyz_mm": {"radius_xy": roi[0], "z_min": roi[1], "z_max": roi[2]},
        "sphere_model": SPHERES,
        "angle_chunk": args.angle_chunk,
        "runs": args.runs,
        "warmup": args.warmup,
    })
    print(f"Generating analytic projection with shape {projection_shape}.", file=sys.stderr, flush=True)
    start = perf_counter()
    projection = analytic_projection(geometry, args.angle_chunk)
    report({
        "event": "projection_ready",
        "wall_seconds": perf_counter() - start,
        "rss_mib": resident_mib(),
        "process_hwm_mib": process_hwm_mib(),
    })

    failures = 0
    first_case = None
    with tempfile.TemporaryDirectory(prefix="tactomo-fdk-scale-") as scratch, torch.inference_mode():
        reference_path = Path(scratch) / "reference.npy"
        for mode, workspace_mib, output_device, transport in cases:
            compare_transport = args.compare_pageable_offload and mode == "stream" and output_device == "cpu"
            # On earlier releases a host NumPy input requests compute-device
            # output. The view shares the same CPU storage as the tensor.
            placement = "input"
            placement_options = {}
            measured_projection = projection
            if output_device == "cuda":
                if supports_compute_output:
                    placement = "compute"
                    placement_options["output_device"] = "compute"
                else:
                    placement = "numpy_host_input"
                    measured_projection = projection.numpy()
            settings = {
                "event": "reconstruction", "mode": mode, "workspace_mib": workspace_mib,
                "transport": transport, "input_device": "cpu", "output_device_requested": output_device,
                "placement_api": placement, "filter": args.filter,
                "streaming_policy": "view_major" if compare_transport else "auto",
            }
            print(f"Running FDK {mode} at {workspace_mib:g} MiB ({transport}, CPU → {output_device}).",
                  file=sys.stderr, flush=True)
            simulator = CTSimulator(
                geometry, layout="XYZ", execution=execution,
                reconstruction=FDKConfig(
                    filter_type=args.filter,
                    memory_mode=mode,
                    workspace_bytes=int(workspace_mib * MIB),
                    **placement_options,
                ),
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            route = patch.object(_fdk_streaming, "_slab_major_worthwhile", return_value=False) if (
                compare_transport and can_select_slab_major
            ) else nullcontext()
            offload = patch.object(_fdk_streaming._PinnedSlabTransport, "try_create", return_value=None) if (
                transport == "pageable"
            ) else nullcontext()
            upload = patch.object(_fdk_streaming._PinnedViewUpload, "try_create", return_value=None) if (
                transport == "pageable_input"
            ) else nullcontext()
            try:
                with route, offload, upload:
                    output, actual_device, times, memory = measure(
                        simulator, measured_projection, args.warmup, args.runs,
                    )
                expected_device = device if output_device == "cuda" else torch.device("cpu")
                if torch.device(actual_device) != expected_device:
                    raise ValueError(f"Requested {expected_device} output, received {actual_device}.")
            except (torch.OutOfMemoryError, ValueError) as exc:
                failures += 1
                report({**settings, "status": "failed", "error": str(exc)})
                continue
            baseline = np.load(reference_path, mmap_mode="r") if first_case is not None else None
            metrics = error_metrics(output, geometry, roi, baseline)
            report({
                **settings, "status": "ok", "output_device": actual_device,
                "wall_seconds_median": statistics.median(times), "wall_seconds_samples": times,
                "memory_samples": memory, "first_success": first_case, **metrics,
            })
            if args.trace is not None:
                export_cuda_trace(simulator, measured_projection, args.trace)
                report({"event": "cuda_trace", "path": str(args.trace)})
            if first_case is None and len(cases) > 1:
                first_case = {"mode": mode, "workspace_mib": workspace_mib, "transport": transport,
                              "output_device": actual_device}
                np.save(reference_path, output)
            del output, baseline
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
