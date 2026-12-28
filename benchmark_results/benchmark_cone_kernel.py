"""Time FDK and its backprojection on the same circular cone-beam acquisition."""

import argparse
import hashlib
import json
import statistics
import time

import torch

from tactomo import ExecutionConfig
from tactomo.ct import ConeBeamGeometry, CTSimulator, FDKConfig


def measure(operation, data, repeat, *, checksum=True):
    for _ in range(3):
        operation(data)
    elapsed = []
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeat):
        start = time.perf_counter_ns()
        volume = operation(data)
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        del volume
    peak = torch.cuda.max_memory_allocated() - baseline
    output = operation(data)
    stats = {
        "median_ms": statistics.median(elapsed),
        "peak_extra_mib": peak / 2**20,
    }
    if checksum:
        stats["sha256"] = hashlib.sha256(output.detach().cpu().numpy()).hexdigest()
    return stats, output


def evaluate(case, repeat):
    size, views, nu, nv = case
    depth = size // 2
    radius = 0.36 * depth
    sod, odd = 2.5 * size, 1.5 * size
    spacing = 0.75
    geometry = ConeBeamGeometry((size, size, depth), views, (nu, nv), (spacing, spacing), sod, odd)
    sim = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device="cuda", differentiable=True),
        reconstruction=FDKConfig(memory_mode="full"),
    )

    def axis(count):
        return torch.arange(count, device="cuda", dtype=torch.float32) - (count - 1) / 2

    # Sphere projections are exact chord lengths, independent of the projector.
    radial = (axis(nu) * spacing)[:, None].square() + (axis(nv) * spacing).square()
    radial = sod**2 * radial / ((sod + odd) ** 2 + radial)
    data = (2 * (radius**2 - radial).clamp_min(0).sqrt()).expand(views, nu, nv).contiguous()
    fdk, volume = measure(sim.reconstruct, data, repeat)
    r2 = axis(size)[:, None, None].square() + axis(size)[None, :, None].square() + axis(depth).square()
    fdk["rmse"] = (volume - (r2 <= radius**2).float()).square().mean().sqrt().item()
    del volume, r2
    filtered = sim.reconstructor.filter(data[None, None], geometry, return_torch=True)[0, 0].contiguous()
    gather, volume = measure(sim.projector.filtered_backproject, filtered, repeat)
    if gather["sha256"] != fdk["sha256"] or not bool(torch.isfinite(volume).all()):
        raise ArithmeticError("Backprojection disagrees with full FDK or returned a nonfinite volume")
    del volume
    # Atomic accumulation is nondeterministic. Check the transpose with
    # a dot product instead of comparing checksums of its output.
    filtered.requires_grad_()
    output = sim.projector.filtered_backproject(filtered)
    probe = torch.rand(output.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(105))

    def backward(gradient):
        return torch.autograd.grad(output, filtered, gradient, retain_graph=True)[0]

    transpose, grad = measure(backward, probe, repeat, checksum=False)
    lhs = (probe * output).sum(dtype=torch.float64)
    rhs = (grad * filtered).sum(dtype=torch.float64)
    error = float(((lhs - rhs) / lhs).abs().detach())
    if not error < 2e-5:
        raise ArithmeticError(f"Adjoint error {error} is too large")
    transpose["relative_dot_error"] = error
    return {
        "shape": geometry.volume_size, "projection": list(data.shape), "backprojection": gather,
        "transpose": transpose, "fdk": fdk,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--case", nargs=4, type=int, metavar=("SIZE", "VIEWS", "NU", "NV"), action="append")
    args = parser.parse_args()
    cases = args.case or [(64, 120, 212, 98), (192, 240, 634, 293), (256, 300, 512, 250), (320, 480, 640, 384)]
    if args.repeat <= 0 or any(min(case) < 2 for case in cases):
        parser.error("Use a positive repeat count and case dimensions of at least two")
    print(json.dumps({
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "repeats": args.repeat,
        "cases": [evaluate(case, args.repeat) for case in cases],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
