"""Compare projection-domain helical rebinning with OS-SART plus projection.

For example, run with PYTHONPATH=src python benchmark_results/benchmark_helical_rebin.py.
All paths use the same simulated line integrals and physical slice location.
The reference is integrated analytically, independently of the tested methods.
Use a fresh process with one --target and the desired --first method for
first-call latency including that method's lazy initialization. Phantom
simulation, scanner construction, and analytic references are untimed.
"""

import argparse
from functools import partial
import json
import math
import statistics
import time

import torch

from tactomo import ExecutionConfig
from tactomo.ct import ConeBeamGeometry, CTSimulator, FanBeamGeometry, OSSARTConfig, ParallelBeamGeometry
from tactomo.ct import tools as ct_tools


_BASE_DIRECT_METHODS = ("180li", "360li")


def _phantom(geometry, device):
    components = (
        ((-0.10, 0.07, -0.04), (0.105, 0.110, 0.105), 0.022),
        ((0.18, -0.12, 0.09), (0.065, 0.080, 0.095), 0.017),
        ((-0.16, -0.20, -0.08), (0.045, 0.048, 0.065), 0.027),
        ((0.14, 0.17, 0.15), (0.035, 0.060, 0.060), 0.012),
    )
    center = torch.tensor(geometry.volume_center, device=device, dtype=torch.float32)
    extent = center.new_tensor(geometry.volume_size) * center.new_tensor(geometry.voxel_size)
    return tuple(
        (center + extent * center.new_tensor(offset), extent * center.new_tensor(sigma), attenuation)
        for offset, sigma, attenuation in components
    )


def _integrate_gaussians(origin, direction, components, length=None):
    result = direction.new_zeros(direction.shape[:-1])
    for center, sigma, attenuation in components:
        offset = (origin - center) / sigma
        velocity = direction / sigma
        speed_squared = velocity.square().sum(dim=-1)
        closest = -(offset * velocity).sum(dim=-1) / speed_squared
        distance_squared = (offset + closest[..., None] * velocity).square().sum(dim=-1)
        integral = attenuation * (2.0 * math.pi / speed_squared).sqrt() * (-0.5 * distance_squared).exp()
        if length is not None:
            scale = (0.5 * speed_squared).sqrt()
            integral *= 0.5 * (torch.erf(closest * scale) + torch.erf((length - closest) * scale))
        result += integral
    return result


def _cone_projections(geometry, components, device):
    vectors = torch.as_tensor(geometry.view_vectors, dtype=torch.float32, device=device).reshape(-1, 4, 3)
    u, v = (torch.arange(size, device=device) - center for size, center in zip(
        geometry.detector_size, geometry.detector_center,
    ))
    output = torch.empty((geometry.n_views, *geometry.detector_size), dtype=vectors.dtype, device=device)
    for start in range(0, geometry.n_views, 32):
        poses = vectors[start:start + 32]
        origin, panel, step_u, step_v = poses.unbind(dim=1)
        origin = origin[:, None, None, :]
        points = panel[:, None, None, :] + u[None, :, None, None] * step_u[:, None, None, :]
        points = points + v[None, None, :, None] * step_v[:, None, None, :]
        delta = points - origin
        length = torch.linalg.vector_norm(delta, dim=-1)
        output[start:start + len(poses)] = _integrate_gaussians(origin, delta / length[..., None], components, length)
    return output


def _planar_reference(geometry, components, z, device):
    vectors = torch.as_tensor(geometry.view_vectors, dtype=torch.float32, device=device).reshape(-1, 3, 2)
    first, center, step_u = vectors.unbind(dim=1)
    u = torch.arange(geometry.n_detectors, device=device) - geometry.detector_center
    points = center[:, None, :] + u[None, :, None] * step_u[:, None, :]
    if isinstance(geometry, FanBeamGeometry):
        xy_origin = first[:, None, :]
        delta = points - xy_origin
        length = torch.linalg.vector_norm(delta, dim=-1)
        xy_direction = delta / length[..., None]
    else:
        xy_origin = points
        xy_direction = first[:, None, :].expand_as(points)
        xy_direction = xy_direction / torch.linalg.vector_norm(xy_direction, dim=-1, keepdim=True)
        length = None
    origin = torch.cat((xy_origin, torch.full_like(xy_origin[..., :1], z)), dim=-1)
    direction = torch.cat((xy_direction, torch.zeros_like(xy_direction[..., :1])), dim=-1)
    return _integrate_gaussians(origin, direction, components, length)


def _geometries(args):
    center = (2.5, -3.0, 5.0)
    total_distance = args.source_distance + args.detector_distance
    spacing_u = 1.08 * args.image_size / args.detectors * total_distance / args.source_distance
    offset_u = -0.15 * spacing_u
    cone = ConeBeamGeometry.from_helix(
        (args.image_size, args.image_size, args.axial_size), args.views_per_turn * args.turns,
        (args.detectors, args.rows), detector_spacing=(spacing_u, args.row_spacing),
        source_distance=args.source_distance, detector_distance=args.detector_distance,
        axial_travel_per_turn=args.travel_per_turn, angle_range=(0.19, 0.19 + args.turns * math.tau),
        detector_offset=(offset_u, 0.2 * args.row_spacing), volume_center=center,
    )
    image = (args.image_size, args.image_size)
    count = args.detectors - 2
    fan = FanBeamGeometry(
        image, args.views_per_turn, count, args.source_distance, args.detector_distance,
        detector_spacing=spacing_u, detector_offset=0.15 * spacing_u, image_center=center[:2],
    )
    panel_half_width = (0.5 * (args.detectors - 1) - 1.5) * spacing_u
    parallel_half_width = args.source_distance * panel_half_width / math.hypot(total_distance, panel_half_width)
    parallel = ParallelBeamGeometry(
        image, args.views_per_turn // 2, count, detector_spacing=2.0 * parallel_half_width / (count - 1),
        image_center=center[:2],
    )
    return cone, {"fan": fan, "parallel": parallel}


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(operation, device):
    _synchronize(device)
    start = time.perf_counter_ns()
    result = operation()
    _synchronize(device)
    return (time.perf_counter_ns() - start) / 1e6, result


def _measure(operation, device, repeats):
    first_ms, result = _timed(operation, device)
    operation()
    steady_ms = [_timed(operation, device)[0] for _ in range(repeats)]
    return result, {"first_call_ms": first_ms, "warm_median_ms": statistics.median(steady_ms)}


def _errors(estimate, truth, support):
    delta = (estimate - truth)[support]
    if delta.numel() == 0:
        return None
    return {
        "relative_l2": float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(truth[support])),
        "rmse": float(delta.square().mean().sqrt()),
        "maximum_absolute_error": float(delta.abs().max()),
    }


def _compare(name, source, target, projections, components, z, axial_index, args, device):
    rebin = ct_tools.helical_to_fan_slice if name == "fan" else ct_tools.helical_to_parallel_slice
    direct_methods = (*_BASE_DIRECT_METHODS, *args.extra_method)
    operations = {
        method: partial(
            rebin, projections, source.geometry, target.geometry, z=z, method=method, fill_value=0.0, return_mask=True,
        )
        for method in direct_methods
    }
    operations["reproject"] = partial(ct_tools.reproject, projections, source, target, axial_slice=axial_index)
    order = (args.first, *(method for method in operations if method != args.first))
    results, timings = {}, {}
    for method in order:
        repeats = args.repeats if method == "reproject" else args.direct_repeats
        results[method], timings[method] = _measure(operations[method], device, repeats)

    reference = _planar_reference(target.geometry, components, z, device)
    all_rays = torch.ones_like(reference, dtype=torch.bool)
    common_support = all_rays.clone()
    for method in direct_methods:
        common_support &= results[method][1]
    results["reproject"] = results["reproject"], all_rays
    common_valid_rays = int(common_support.sum())
    comparison = {
        "target_shape_au": list(reference.shape),
        "common_coverage_fraction": common_valid_rays / common_support.numel(),
        "common_valid_rays": common_valid_rays,
    }
    for method in operations:
        estimate, support = results[method]
        comparison[method] = {
            **timings[method],
            "coverage_fraction": int(support.sum()) / support.numel(),
            "common_support_error": _errors(estimate, reference, common_support),
            "available_support_error": _errors(estimate, reference, support),
        }
        if method != "reproject":
            comparison[method]["warm_speedup_vs_reproject"] = (
                timings["reproject"]["warm_median_ms"] / timings[method]["warm_median_ms"]
            )
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target", choices=("fan", "parallel", "both"), default="both")
    parser.add_argument("--extra-method", action="append", default=[], metavar="METHOD",
                        help="Compare an additional direct rebin method. May be specified more than once.")
    parser.add_argument("--first", default="180li", metavar="METHOD",
                        help="Method to time first. Choose 180li, 360li, reproject, or an added method.")
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--axial-size", type=int, default=65)
    parser.add_argument("--axial-index", type=int)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--views-per-turn", type=int, default=180)
    parser.add_argument("--detectors", type=int, default=128)
    parser.add_argument("--rows", type=int, default=40)
    parser.add_argument("--row-spacing", type=float, default=1.4)
    parser.add_argument("--source-distance", type=float, default=160.0)
    parser.add_argument("--detector-distance", type=float, default=100.0)
    parser.add_argument("--travel-per-turn", type=float, default=18.0)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--subsets", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3, help="OS-SART plus projection latency repeats.")
    parser.add_argument("--direct-repeats", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    methods = (*_BASE_DIRECT_METHODS, "reproject", *args.extra_method)
    if len(set(methods)) != len(methods):
        parser.error("Each --extra-method must be distinct from the baseline methods and other additions.")
    if args.first not in methods:
        parser.error(f"--first must name one of {', '.join(methods)}.")
    axial_index = args.axial_size // 2 if args.axial_index is None else args.axial_index
    if not 0 <= axial_index < args.axial_size:
        parser.error("--axial-index must be within the volume.")
    if min(args.turns, args.repeats, args.direct_repeats, args.threads) < 1:
        parser.error("Turns, timing repeats, and threads must be positive.")
    if args.views_per_turn < 4 or args.detectors < 5:
        parser.error("At least four views per turn and five detector columns are required.")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    cone, targets = _geometries(args)
    z = cone.volume_center[2] + (axial_index - (cone.volume_size[2] - 1) / 2) * cone.voxel_size[2]
    execution = ExecutionConfig(device=device)
    reconstruction = OSSARTConfig(
        max_iterations=args.iterations, n_subsets=args.subsets, tolerance=0, shuffle_subsets=False, nonnegative=True,
    )
    source = CTSimulator(cone, layout="XYZ", execution=execution, reconstruction=reconstruction)
    report = {
        "settings": vars(args),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if device.type == "cuda" else None,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "source_shape_auv": [cone.n_views, *cone.detector_size],
        "volume_shape_xyz": list(cone.volume_size),
        "slice_index": axial_index,
        "slice_world_z_mm": z,
    }
    with torch.inference_mode():
        components = _phantom(cone, device)
        projections = _cone_projections(cone, components, device)
        for name, geometry in targets.items():
            if args.target in (name, "both"):
                target = CTSimulator(geometry, layout="HW", execution=execution)
                report[name] = _compare(name, source, target, projections, components, z, axial_index, args, device)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
