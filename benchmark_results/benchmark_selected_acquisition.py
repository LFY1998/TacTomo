"""Time the same selected CT and MRI measurements before and after full encoding."""

import argparse
import json
import statistics
import time

import torch

from benchmark_mri_noncartesian import _phantom, _trajectory
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import NonCartesianMRI
from tactomo.operators import select_measurements


def _cases(execution, layout):
    ct = CTSimulator(
        FanBeamGeometry(512, 1200, 912, 600, 400, detector_spacing=1.2),
        layout=layout, execution=execution,
    )
    yield "fan", ct, "A", 60
    for backend, size, spokes, readout, count in (
        ("direct", 64, 64, 64, 256),
        ("nufft", 128, 128, 512, 4096),
    ):
        _, maps = _phantom(size, 4)
        model = NonCartesianMRI(
            (size, size), _trajectory(spokes, readout), layout=layout, coil_sensitivities=maps,
            execution=execution, backend=backend,
        )
        yield backend, model, "N", count


def _measure(operation, device, repeats):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run():
        synchronize()
        start = time.perf_counter()
        result = operation()
        synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        del result
        return elapsed

    for _ in range(3):
        run()
    times, peak = [], 0
    for _ in range(repeats):
        if device.type == "cuda":
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        times.append(run())
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device) - baseline)
    return {"median_ms": statistics.median(times), "peak_mib": peak / 2**20 if device.type == "cuda" else None}


def _compare(model, axis, count, repeats, batch):
    device = model.device
    rng = torch.Generator().manual_seed(105)
    dimension = model.measurement_layout.index(axis)
    length = model.measurement_spec.full_shape(batch)[dimension]
    indices = torch.randperm(length, generator=rng)[:count].to(device)
    selected = select_measurements(model, indices, axis=axis)
    dtype = model.compute_dtype(torch.float32)
    image = torch.randn(model.image_spec.full_shape(batch), dtype=dtype, generator=rng).to(device).requires_grad_()
    probe = torch.randn(selected.measurement_spec.full_shape(batch), dtype=dtype, generator=rng).to(device)

    def full(x):
        return model(x).index_select(dimension, indices)

    def train(operation):
        values = operation(image)
        gradient, = torch.autograd.grad(values, image, probe)
        return values.detach(), gradient

    baseline, partial = train(full), train(selected)
    errors = {}
    for name, reference, value in zip(("forward", "gradient"), baseline, partial):
        delta = (reference - value).abs().double()
        relative = float(delta.norm() / reference.abs().double().norm())
        if not relative < 1e-4:
            raise RuntimeError(f"Unexpected {name} error {relative}")
        errors[name] = relative
    return {
        "axis": axis, "shape": model.measurement_spec.full_shape(batch), "selected": count, "dtype": str(dtype),
        "relative_l2": errors,
        "full_then_gather": _measure(lambda: train(full), device, repeats),
        "selected_only": _measure(lambda: train(selected), device, repeats),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.repeats <= 0 or args.batch_size <= 0:
        parser.error("--repeats and --batch-size must be positive")
    torch.set_num_threads(4)
    execution = ExecutionConfig(device=args.device, differentiable=True)
    batch = () if args.batch_size == 1 else (args.batch_size, 1)
    results = {
        name: _compare(model, axis, count, args.repeats, batch)
        for name, model, axis, count in _cases(execution, "BCHW" if batch else "HW")
    }
    print(json.dumps({
        "device": args.device, "torch": torch.__version__, "repeats": args.repeats,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None, "results": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
