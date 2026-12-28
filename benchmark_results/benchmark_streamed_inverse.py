"""Time real file reads, CT adjoint and TV-PDHG under a CUDA allocator cap."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from tactomo import BlockSource, ExecutionConfig
from tactomo.acceleration import partition
from tactomo.ct import CTSimulator, ConeBeamGeometry
from tactomo.solvers import PDHG, TV, solve


class Acquisition:
    def __init__(self, path, shape):
        self.path, self.shape = path, shape
        self.reads = []

    def __call__(self, key):
        views, u, v = key
        size = int(np.prod(self.shape[1:])) * 4
        array = np.memmap(self.path, mode="r", offset=size * views.start, dtype="<f4",
                          shape=(views.stop - views.start, *self.shape[1:]))
        block = array[:, u, v]
        self.reads.append(block.nbytes)
        return block


@torch.no_grad()
def measure(args, path):
    cards = [torch.device("cuda", i) for i in range(args.gpus)]
    if not 1 <= len(cards) <= torch.cuda.device_count():
        raise ValueError("Choose available CUDA devices.")
    for d in cards:
        total = torch.cuda.get_device_properties(d).total_memory
        torch.cuda.set_per_process_memory_fraction((args.allocator_mib << 20) / total, d)
    side, size = args.side, args.detector
    scanner = CTSimulator(
        ConeBeamGeometry((side,) * 3, args.views, (size, size), (2.8 * side / size,) * 2, 3 * side, 2 * side),
        layout="XYZ", execution=ExecutionConfig(device=cards[0]),
    )
    axis = torch.linspace(-1, 1, side, device=cards[0])
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    truth = (((x + 0.1).square() + y.square() + z.square() < 0.64).float() * 0.02
             + ((x - 0.3).square() + (y + 0.1).square() + z.square() < 0.06).float() * 0.03)
    options = dict(axis="A", chunk_size=args.chunk, workspace_bytes=args.workspace_mib << 20)
    op = partition(scanner, **options)
    with path.open("xb") as out:
        for _, block in op.iter_forward(truth):
            block.cpu().numpy().astype("<f4", copy=False).tofile(out)
            del block
    expected_bytes = int(np.prod(scanner.projection_shape)) * 4
    if path.stat().st_size != expected_bytes:
        raise OSError("Incomplete file")
    reader = Acquisition(path, scanner.projection_shape)
    source = BlockSource(scanner.projection_shape, reader)
    # Fixed conservative scale for this synthetic geometry and all schedules.
    # The estimate is verified on the actual update directions by solve().
    algorithm = PDHG(args.iterations, operator_norm=2 * size * (args.views / side) ** 0.5, nonnegative=True)
    results = {}
    references = {}

    def run(model, operation, devices):
        reader.reads.clear()
        for d in devices:
            torch.cuda.synchronize(d)
            torch.cuda.reset_peak_memory_stats(d)
        start = perf_counter()
        if operation == "adjoint":
            image = model.adjoint(source)
        else:
            image = solve(model, source, algorithm=algorithm, regularizer=TV(0.5))
        for d in devices:
            torch.cuda.synchronize(d)
        seconds = perf_counter() - start
        peak = [torch.cuda.max_memory_allocated(d) / 2**20 for d in devices]
        reserved = [torch.cuda.max_memory_reserved(d) / 2**20 for d in devices]
        if sum(reader.reads) != expected_bytes:
            raise ArithmeticError("Expected exactly one pass over the observations.")
        if operation not in references:
            references[operation] = image.cpu()
        reference = references[operation]
        error = float((image.cpu() - reference).norm() / reference.norm())
        if not 0 <= error < 1e-4:
            raise ArithmeticError(f"Invalid result for {operation}: {error}")
        return dict(ms=seconds * 1000, peak_mib=peak, reserved_mib=reserved, relative_l2=error,
                    reads=len(reader.reads), max_read_mib=max(reader.reads) / 2**20)

    for count in sorted({1, len(cards)}):
        devices = cards[:count]
        plans = [partition(scanner, devices=devices, prefetch=flag, **options) for flag in (False, True)]
        for operation in ("adjoint", "solve"):
            for plan in plans:
                run(plan, operation, devices)
            for i in range(args.repeat):
                for plan in plans[::1 if i % 2 == 0 else -1]:
                    key = f"{operation}.{count}gpu.{'prefetch' if plan.prefetch else 'sync'}"
                    results.setdefault(key, []).append(run(plan, operation, devices))
        del plans
    accuracy = None
    if args.accuracy_steps:
        # Separate the fixed-work throughput experiment from an actual
        # reconstruction with power iteration and a longer solve.
        plan = partition(scanner, devices=cards, prefetch=True, **options)
        reader.reads.clear()
        for d in cards:
            torch.cuda.synchronize(d)
            torch.cuda.reset_peak_memory_stats(d)
        start = perf_counter()
        image = solve(plan, source, algorithm=PDHG(args.accuracy_steps, nonnegative=True),
                      regularizer=TV(0.5))
        for d in cards:
            torch.cuda.synchronize(d)
        accuracy = dict(seconds=perf_counter() - start, steps=args.accuracy_steps,
                        reads=len(reader.reads), prefetch=plan.prefetch,
                        peak_mib=[torch.cuda.max_memory_allocated(d) / 2**20 for d in cards],
                        relative_l2=float((image - truth).norm() / truth.norm()))
        if sum(reader.reads) != expected_bytes or not 0 <= accuracy["relative_l2"] < 1:
            raise ArithmeticError("Invalid longer solve or repeated observation reads.")
    return dict(accuracy=accuracy, torch=torch.__version__, gpus=[torch.cuda.get_device_name(d) for d in cards],
                file_mib=expected_bytes / 2**20, image=scanner.image_shape, projection=scanner.projection_shape,
                allocator_mib=args.allocator_mib, workspace_mib=args.workspace_mib, iterations=args.iterations,
                chunk_size=args.chunk, operator_norm=algorithm.operator_norm,
                reconstruction_relative_l2=float((references["solve"] - truth.cpu()).norm() / truth.cpu().norm()),
                median_ms={k: median(row["ms"] for row in rows) for k, rows in results.items()}, samples=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=64)
    parser.add_argument("--detector", type=int, default=256)
    parser.add_argument("--views", type=int, default=384)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--workspace-mib", type=int, default=128)
    parser.add_argument("--allocator-mib", type=int, default=384)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--accuracy-steps", type=int, default=0, help="Separate TV solve with automatic step size")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive.")
    with TemporaryDirectory(dir=args.directory) as tmp:
        print(json.dumps(measure(args, Path(tmp) / "measurements.raw"), indent=2, allow_nan=False))
