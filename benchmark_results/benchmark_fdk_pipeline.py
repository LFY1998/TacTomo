"""Measure complete CPU-input, CPU-output FDK slab iteration, including transfers."""

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, iter_fdk


# XYZ, AUV, default workspace in MiB. All cases use a fixed synthetic acquisition.
CASES = {
    "small": ((256, 256, 128), (128, 512, 251), 32),
    "medium": ((288, 288, 345), (236, 672, 672), 64),
    "dense": ((512, 512, 256), (600, 960, 576), 128),
    "sparse": ((512, 512, 512), (32, 256, 256), 128),
    "large": ((1024, 1024, 1024), (32, 256, 256), 256),
}


def run(case, args):
    volume, shape, mib = CASES[case]
    views, nu, nv = shape
    distances = 3 * volume[0], 2 * volume[0]
    spacing = (3.2 * volume[0] / nu, 3.2 * volume[-1] / nv)
    geometry = ConeBeamGeometry(volume, views, (nu, nv), spacing, *distances, detector_offset=(-0.44, 0.92))
    scanner = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"))
    devices = [torch.device("cuda", i) for i in range(args.gpus)]
    data = torch.randn(shape, generator=torch.Generator().manual_seed(122))
    if args.lazy:
        from tactomo.core import BlockSource
        data = BlockSource.from_array(data)

    def slabs():
        return iter_fdk(scanner, data, devices=devices, slab_depth=args.depth, workspace_bytes=mib << 20)

    def traverse():
        consumed, count = 0, 0
        for part, value in slabs():
            if part.start != consumed or value.shape != (*volume[:2], part.stop - part.start):
                raise RuntimeError("Missing or overlapping output slab")
            consumed = part.stop
            count += 1
            del value
        if consumed != volume[-1]:
            raise RuntimeError("Incomplete reconstruction")
        for device in devices:
            torch.cuda.synchronize(device)
        return count

    for _ in range(args.warmup):
        traverse()
    initial = [torch.cuda.memory_allocated(d) for d in devices]
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    reserved = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        count = traverse()
        samples.append((time.perf_counter() - start) * 1000)
        if args.memory_trace:
            reserved.append([torch.cuda.memory_reserved(d) / 2**20 for d in devices])
    peak = [(torch.cuda.max_memory_allocated(d) - base) / 2**20 for d, base in zip(devices, initial)]
    stats = dict(case=case, volume=volume, projections=shape, workspace_mib=mib,
                 depth_limit=args.depth, gpus=args.gpus, blocks=count, peak_mib=peak,
                 input_mib=4 * math.prod(shape) / 2**20, output_mib=4 * math.prod(volume) / 2**20,
                 median_ms=statistics.median(samples), samples_ms=samples, lazy=args.lazy)

    if reserved:
        stats["reserved_mib"] = reserved

    # Compare every voxel in a separate pass. Neither disk I/O nor reductions
    # are included in the time spent computing and delivering CPU slabs.
    if args.write_reference or args.compare_reference:
        if args.write_reference:
            args.write_reference.mkdir(parents=True, exist_ok=True)
            path = args.write_reference / f"{case}.npy"
            if path.exists():
                raise FileExistsError(path)
            reference = np.lib.format.open_memmap(path, mode="w+", shape=volume, dtype="float32")
        else:
            reference = np.load(args.compare_reference / f"{case}.npy", mmap_mode="r")
            if reference.shape != volume:
                raise ValueError("Different reference shape")
        total, error, maximum = 0.0, 0.0, 0.0
        for part, value in slabs():
            if not bool(value.isfinite().all()):
                raise ArithmeticError("Nonfinite slab")
            if args.write_reference:
                reference[..., part] = value.numpy()
            else:
                target = torch.tensor(reference[..., part], dtype=torch.float64)
                diff = value - target
                total += target.square().sum().item()
                error += diff.square().sum().item()
                maximum = max(maximum, diff.abs().max().item())
                del target, diff
            del value
        if args.write_reference:
            reference.flush()
        else:
            stats.update(relative_l2=math.sqrt(error / total), max_abs=maximum)
            if not stats["relative_l2"] < 1e-5:
                raise ArithmeticError(stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--memory-trace", action="store_true", help="Record per-card reserved MiB after each call")
    parser.add_argument("--lazy", action="store_true", help="Access CPU data through BlockSource")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-reference", type=Path)
    group.add_argument("--compare-reference", type=Path)
    args = parser.parse_args()
    if args.gpus < 1 or args.gpus > torch.cuda.device_count() or args.warmup < 0 or args.repeat < 1:
        parser.error("Choose available GPUs, nonnegative warmup and positive repetitions")
    print(json.dumps(dict(torch=torch.__version__, gpu=[torch.cuda.get_device_name(i) for i in range(args.gpus)])))
    for case in args.case or ("small", "medium", "sparse"):
        print(json.dumps(run(case, args), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
