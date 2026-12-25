"""Measure one-shot and reusable CT rebinning for fixed acquisition grids.

Run with TacTomo v0.2.0 and then a current checkout in separate Python
processes. The older version reports only the one-shot timings. The same
arguments on the same device produce comparable output checksums.
"""

import argparse
from functools import partial
import hashlib
import json
import math
import statistics
import time

import torch

from tactomo.ct import FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct import tools as ct_tools


def _timed(operation, device):
    start = time.perf_counter_ns()
    result = operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter_ns() - start) / 1e6, result


def _measure(operation, device, repeats):
    for _ in range(3):
        _timed(operation, device)
    return statistics.median(_timed(operation, device)[0] for _ in range(repeats))


def _benchmark_direction(source, target, rebin, data, args):
    device = data.device
    one_shot = partial(rebin, data, source, target)
    expected, mask = rebin(data, source, target, return_mask=True)
    result = {
        "source_shape": list(data.shape),
        "target_shape": list(expected.shape),
        "covered": int(mask.sum()),
        "checksum": hashlib.sha256(expected.cpu().numpy().tobytes()).hexdigest(),
        "one_shot_median_ms": _measure(one_shot, device, args.repeats),
    }
    plan_type = getattr(ct_tools, "PlanarRebinPlan", None)
    if plan_type is not None:
        plan_device = torch.device(args.plan_device or "cpu")
        options = {} if args.plan_device is None else {"device": plan_device}
        prepare_ms, plan = _timed(lambda: plan_type(source, target, **options), plan_device)
        prepared = partial(plan, data)
        first_ms, estimate = _timed(prepared, device)
        tolerance = {"rtol": 0, "atol": 0} if plan_device.type == "cpu" else {}
        torch.testing.assert_close(estimate, expected, **tolerance)
        estimate, estimate_mask = plan(data, return_mask=True)
        torch.testing.assert_close(estimate, expected, **tolerance)
        torch.testing.assert_close(estimate_mask, mask)
        planned = _measure(prepared, device, args.repeats)
        result.update(
            plan_geometry_device=str(plan_device), plan_geometry_ms=prepare_ms, plan_first_apply_ms=first_ms,
            plan_reuse_median_ms=planned, speedup=result["one_shot_median_ms"] / planned,
            plan_max_abs_difference=float((estimate - expected).abs().max()),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Torch device, such as cpu or cuda:0.")
    parser.add_argument("--plan-device", help="Optional device for preparing the reusable geometry stencil.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--views", type=int, default=1200, help="Views per full fan rotation.")
    parser.add_argument("--detectors", type=int, default=912)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.batch, args.repeats, args.threads) < 1 or args.detectors < 2 or args.views < 4:
        parser.error("Require positive batch, repeats and threads, at least 2 detectors and 4 views.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    fan = FanBeamGeometry((512, 512), args.views, args.detectors, 600.0, 400.0, detector_spacing=1.0)
    half_width = fan.detector_center * fan.detector_spacing
    half_support = fan.source_distance * math.sin(math.atan(half_width / (fan.source_distance + fan.detector_distance)))
    parallel = ParallelBeamGeometry(
        fan.image_size, args.views // 2, args.detectors, detector_spacing=half_support / fan.detector_center,
    )
    generator = torch.Generator().manual_seed(375)
    report = {"device": str(device), "torch": torch.__version__, "threads": args.threads, "repeats": args.repeats}
    with torch.no_grad():
        for name, (source, target, rebin) in {
            "fan_to_parallel": (fan, parallel, ct_tools.fan_to_parallel),
            "parallel_to_fan": (parallel, fan, ct_tools.parallel_to_fan),
        }.items():
            data = torch.randn((args.batch, source.n_views, source.n_detectors), generator=generator).to(device)
            report[name] = _benchmark_direction(source, target, rebin, data, args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
