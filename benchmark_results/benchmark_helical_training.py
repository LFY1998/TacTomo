"""Compare construction, forward and input gradient costs for a fixed helical slice.

Run this same script with PYTHONPATH set to another checkout's src directory
to reproduce the original one-shot timings on the same seeded input.
"""

import argparse
import json
import statistics
from types import SimpleNamespace

import torch

from benchmark_helical_rebin import _cone_projections, _geometries, _phantom, _planar_reference, _timed
from tactomo.ct import tools


def _measure(operation, device, repeats):
    # Keep only the last result, so the peak includes one output or gradient.
    first_ms, result = _timed(operation, device)
    del result
    times = []
    peak = 0
    for iteration in range(repeats):
        if device.type == "cuda":
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        duration, result = _timed(operation, device)
        times.append(duration)
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device) - baseline)
        if iteration < repeats - 1:
            del result
    return result, {
        "first_ms": first_ms,
        "median_ms": statistics.median(times),
        "extra_peak_mib": peak / 2**20 if device.type == "cuda" else None,
    }


def _geometry(case):
    settings = dict(turns=4)
    if case == "scale":
        settings.update(
            source_distance=450, detector_distance=300, image_size=256, axial_size=65, views_per_turn=300,
            detectors=912, rows=32, row_spacing=1.8, travel_per_turn=18,
        )
        z = 5.0
    else:
        settings.update(
            source_distance=100, detector_distance=50, image_size=96, axial_size=89, views_per_turn=180,
            detectors=128, rows=40, row_spacing=2.8, travel_per_turn=100,
        )
        z = 12.0
    source, targets = _geometries(SimpleNamespace(**settings))
    return source, targets["fan"], z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--case", choices=("scale", "stress"), default="scale")
    parser.add_argument("--method", choices=("180li", "360li", "cone-linear", "cone-consistency"), default="cone-linear")
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    source, target, z = _geometry(args.case)
    phantom = _phantom(source, device)
    data = _cone_projections(source, phantom, device).requires_grad_()
    truth = _planar_reference(target, phantom, z, device)
    probe = torch.randn(truth.shape, device=device, generator=torch.Generator(device=device).manual_seed(43))
    options = dict(z=z, method=args.method, ray_chunk_size=args.chunk_size)
    report = dict(settings=vars(args), torch=torch.__version__, shape_auv=list(data.shape))
    if device.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name(device)

    def direct(values):
        return tools.helical_to_fan_slice(values, source, target, fill_value=0, **options)

    def measure(rebin):
        def train():
            return torch.autograd.grad(rebin(data), data, probe)[0]

        output, forward = _measure(lambda: rebin(data.detach()), device, args.repeats)
        gradient, forward_backward = _measure(train, device, args.repeats)
        error = float((output - truth).norm() / truth.norm())
        return output, gradient, dict(forward=forward, forward_backward=forward_backward, relative_l2=error)

    output, gradient, report["direct"] = measure(direct)
    if hasattr(tools, "HelicalRebinPlan"):
        baseline = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
        setup_ms, plan = _timed(lambda: tools.HelicalRebinPlan(source, target, device=device, **options), device)
        resident = (torch.cuda.memory_allocated(device) - baseline) / 2**20 if baseline is not None else None
        cached, grad, report["plan"] = measure(lambda values: plan(values, fill_value=0))
        report["plan"].update(
            setup_ms=setup_ms, resident_mib=resident,
            output_relative_difference=float((output - cached).norm() / output.norm()),
            gradient_relative_difference=float((gradient - grad).norm() / gradient.norm()),
        )
        torch.testing.assert_close(cached, output)
        torch.testing.assert_close(grad, gradient, rtol=1e-4, atol=1e-6)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
