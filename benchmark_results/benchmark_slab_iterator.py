"""Consume Z slabs of a large FDK without staging the whole volume on GPU or CPU."""

import argparse
import itertools
import json
import time

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig, iter_fdk


@torch.no_grad()
def run(args):
    devices = [torch.device(f"cuda:{i}") for i in range(args.gpus)]
    if not devices or len(devices) > torch.cuda.device_count():
        raise ValueError("Select one or more available CUDA devices.")
    if args.allocator_mib:
        for d in devices:
            total = torch.cuda.get_device_properties(d).total_memory
            torch.cuda.set_per_process_memory_fraction(args.allocator_mib * 2**20 / total, d)
    side = args.side
    geometry = ConeBeamGeometry((side,) * 3, args.views, (256, 256), (side / 80, side / 80), 3 * side, 2 * side)
    scanner = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"),
                           reconstruction=FDKConfig())
    data = torch.randn(scanner.projection_shape, generator=torch.Generator().manual_seed(1908))
    options = dict(devices=devices, slab_depth=args.depth, workspace_bytes=args.mib * 2**20)
    # Warm all compute devices with one wave before measuring the complete iterator.
    for pair in itertools.islice(iter_fdk(scanner, data, **options), len(devices)):
        del pair
    for d in devices:
        torch.cuda.synchronize(d)
        torch.cuda.reset_peak_memory_stats(d)
    initial = [torch.cuda.memory_allocated(d) for d in devices]
    start = time.perf_counter()
    blocks, consumed, checksum = 0, 0, 0.0
    iterator = iter_fdk(scanner, data, **options)
    for part, slab in itertools.islice(iterator, args.blocks):
        if part.start != consumed or slab.shape != (side, side, part.stop - part.start):
            raise ArithmeticError("Gap or overlap between slabs")
        checksum += slab.sum(dtype=torch.float64).item()
        blocks += 1
        consumed = part.stop
        del slab
    iterator.close()
    for d in devices:
        torch.cuda.synchronize(d)
    elapsed = time.perf_counter() - start
    if args.blocks is None and consumed != side:
        raise ArithmeticError("Incomplete volume")
    peak = [(torch.cuda.max_memory_allocated(d) - base) / 2**20 for d, base in zip(devices, initial)]
    return dict(torch=torch.__version__, devices=[torch.cuda.get_device_name(d) for d in devices],
                volume=scanner.image_shape, projections=data.shape, workspace_mib=args.mib, blocks=blocks,
                allocator_mib=args.allocator_mib, depth_limit=args.depth, slices_consumed=consumed, extra_peak_mib=peak,
                volume_gib=4 * side ** 3 / 2**30, checksum=checksum, seconds=elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--views", type=int, default=32)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--allocator-mib", type=int, help="Cap this process's PyTorch allocator per card")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--blocks", type=int, help="Stop after this many slabs for a partial stress test")
    args = parser.parse_args()
    if args.blocks is not None and args.blocks < 1:
        parser.error("--blocks must be positive")
    print(json.dumps(run(args), indent=2, allow_nan=False))
