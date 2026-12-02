"""Run this script in separate processes with the old and new src/ on PYTHONPATH."""

import argparse
import inspect
import json
import math
import statistics
import time
from importlib import import_module

import torch


def load_ct(implementation):
    if implementation != "legacy":
        try:
            ct = import_module("tactomo.ct")
        except ModuleNotFoundError as exc:
            if implementation != "auto" or exc.name != "tactomo.ct":
                raise
        else:
            return ct, import_module("tactomo").ExecutionConfig
    return import_module("tactomo"), None


def make_case(ct, execution_config, kind, size, views, device, truncated_fov):
    # Allow for the object's diagonal and greater magnification near the source.
    detector_scale = 1.65 if truncated_fov else 2.0 if kind == "parallel" else 3.3
    count_u = math.ceil(detector_scale * size)
    spacing = 0.75
    sod, odd = 2.5 * size, 1.5 * size
    radius = 0.27 * size
    transverse = torch.arange(size, device=device, dtype=torch.float32) - (size - 1) / 2
    radial2 = transverse[:, None].square() + transverse[None, :].square()
    u = (torch.arange(count_u, device=device, dtype=torch.float32) - (count_u - 1) / 2) * spacing
    if kind == "cone":
        depth = max(size // 2, 16)
        z = torch.arange(depth, device=device, dtype=torch.float32) - (depth - 1) / 2
        radial2 = radial2[..., None] + z.square()
        count_v = math.ceil(depth * (1.9 if truncated_fov else 3.05))
        v = (torch.arange(count_v, device=device, dtype=torch.float32) - (count_v - 1) / 2) * spacing
        geo = ct.ConeBeamGeometry(
            (size, size, depth), views, (count_u, count_v), (spacing, spacing), sod, odd
        )
        detector_radius2 = u[:, None].square() + v[None, :].square()
        detector_radius2 = sod**2 * detector_radius2 / ((sod + odd) ** 2 + detector_radius2)
    elif kind == "fan":
        geo = ct.FanBeamGeometry(size, views, count_u, sod, odd, spacing)
        detector_radius2 = sod**2 * u.square() / ((sod + odd) ** 2 + u.square())
    else:
        # Keep legacy π endpoint sampling for direct comparisons.
        parameters = inspect.signature(ct.ParallelBeamGeometry).parameters
        options = {"angle_endpoint": True} if "angle_endpoint" in parameters else {}
        geo = ct.ParallelBeamGeometry(size, views, count_u, spacing, **options)
        detector_radius2 = u.square()
    if kind == "cone":
        radius = min(radius, 0.36 * depth)
    phantom = (radial2 <= radius**2).float()
    core = radial2 <= (radius * 0.5) ** 2
    data = 2 * (radius**2 - detector_radius2).clamp_min(0).sqrt()
    data = data.expand(views, *data.shape).contiguous()
    if execution_config is not None:
        layout = "XYZ" if kind == "cone" else "HW"
        simulator = ct.CTSimulator(geo, layout=layout, execution=execution_config(device=device))
    else:
        simulator = ct.CTSimulator(geo, device=device)
    return simulator, phantom, data, core


def measure(operation, argument, repeat, *, copy_input=False):
    # Keep reset cost outside the timer for the old FDK's in-place filtering.
    for _ in range(3):
        operation(argument.clone() if copy_input else argument)
    torch.cuda.synchronize()
    elapsed = []
    peak = 0
    for _ in range(repeat):
        sample = argument.clone() if copy_input else argument
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        output = operation(sample)
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        peak = max(peak, torch.cuda.max_memory_allocated() - base)
        del output, sample
    return {"median_ms": statistics.median(elapsed), "torch_peak_extra_mib": peak / 2**20}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=("parallel", "fan", "cone"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--views", type=int, default=180)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--implementation", choices=("auto", "native", "legacy"), default="auto")
    parser.add_argument("--truncated-fov", action="store_true", help="Use a narrower detector")
    args = parser.parse_args()
    if min(args.size, args.views, args.repeat) < 1:
        parser.error("size, views and repeat must be positive")
    ct, execution_config = load_ct(args.implementation)
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.inference_mode():
        sim, phantom, ideal_projection, core = make_case(
            ct, execution_config, args.geometry, args.size, args.views, device, args.truncated_fov
        )
        measured = {
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "geometry": args.geometry,
            "input_shape": list(phantom.shape),
            "projection_shape": list(ideal_projection.shape),
            "forward": measure(sim.forward, phantom, args.repeat),
            "reconstruction": measure(sim.reconstruct, ideal_projection, args.repeat, copy_input=True),
        }
        recon = sim.reconstruct(ideal_projection.clone())
        measured["core_mean"] = recon[core].mean().item()
        measured["rmse"] = (recon - phantom).square().mean().sqrt().item()
    print(json.dumps(measured, ensure_ascii=False))


if __name__ == "__main__":
    main()
