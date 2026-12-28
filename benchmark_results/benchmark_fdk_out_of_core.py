"""File-backed FDK and transpose under a per-process CUDA memory cap."""

import argparse
import json
from math import prod
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np
import torch

from tactomo import BlockSource, ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, iter_fdk, iter_fdk_adjoint


class DetectorFile:
    """Map only the requested views. BlockSource copies the requested read-only subregion."""

    def __init__(self, path, shape):
        self.path = path
        self.shape = shape
        self.reads = 0
        self.largest = 0
        self.total = 0

    def __call__(self, index):
        angles, u, v = index
        frame_bytes = 4 * prod(self.shape[1:])
        mapping = np.memmap(self.path, dtype="<f4", mode="r", offset=angles.start * frame_bytes,
                            shape=(angles.stop - angles.start, *self.shape[1:]))
        block = mapping[:, u, v]
        self.reads += 1
        self.largest = max(self.largest, block.nbytes)
        self.total += block.nbytes
        return block


def write_projections(path, geometry):
    # A centered uniform sphere is rotationally invariant. Write every view
    # separately, without relying on broadcast or sparse file holes.
    nu, nv = geometry.detector_size
    du, dv = geometry.detector_spacing
    sod = geometry.source_distance
    sdd = sod + geometry.detector_distance
    radius = 0.32 * geometry.volume_size[0]
    u = (np.arange(nu) - (nu - 1) * 0.5) * du
    v = (np.arange(nv) - (nv - 1) * 0.5) * dv
    rho2 = u[:, None] ** 2 + v[None, :] ** 2
    distance2 = sod ** 2 * rho2 / (sdd ** 2 + rho2)
    view = (0.04 * np.sqrt(np.maximum(0, radius ** 2 - distance2))).astype("<f4")
    with path.open("xb") as out:
        for _ in range(geometry.n_angles):
            view.tofile(out)


@torch.no_grad()
def run(args, path):
    side, size = args.side, args.detector
    devices = [torch.device("cuda", i) for i in range(args.gpus)]
    if not 1 <= len(devices) <= torch.cuda.device_count():
        raise ValueError("Choose available CUDA devices.")
    for device in devices:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction((args.allocator_mib << 20) / total, device)
    geometry = ConeBeamGeometry((side,) * 3, args.views, (size,) * 2,
                                (2.8 * side / size,) * 2, 3 * side, 2 * side)
    scanner = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"))
    nbytes = prod(scanner.projection_shape) * 4
    if shutil.disk_usage(path.parent).free < nbytes + 2**30:
        raise RuntimeError("Not enough space for the temporary projection file.")
    write_projections(path, geometry)
    if path.stat().st_size != nbytes:
        raise IOError("Incomplete acquisition")
    read = DetectorFile(path, scanner.projection_shape)
    data = BlockSource(scanner.projection_shape, read)
    options = dict(devices=devices, workspace_bytes=args.workspace_mib << 20)

    def start():
        for d in devices:
            torch.cuda.synchronize(d)
            torch.cuda.reset_peak_memory_stats(d)
        return perf_counter()

    def stats(t):
        for d in devices:
            torch.cuda.synchronize(d)
        return dict(seconds=perf_counter() - t,
                    peak_mib=[torch.cuda.max_memory_allocated(d) / 2**20 for d in devices],
                    reserved_mib=[torch.cuda.max_memory_reserved(d) / 2**20 for d in devices])

    t = start()
    consumed, lhs, center = 0, 0.0, None
    for z, slab in iter_fdk(scanner, data, **options):
        if z.start != consumed or z.stop - z.start != slab.size(-1):
            raise ArithmeticError("Missing or repeated Z slabs")
        consumed = z.stop
        lhs += slab.sum(dtype=torch.float64).item()
        mid = side // 2
        if z.start <= mid < z.stop:
            center = float(slab[mid, mid, mid - z.start])
        del slab
    if consumed != side or center is None or not np.isfinite(lhs):
        raise ArithmeticError("Incomplete or invalid volume")
    result = dict(torch=torch.__version__, devices=[torch.cuda.get_device_name(d) for d in devices],
                  shape=scanner.image_shape, measurement=scanner.projection_shape, file_gib=nbytes / 2**30,
                  workspace_mib=args.workspace_mib, allocator_mib=args.allocator_mib,
                  forward=stats(t), block_reads=read.reads, largest_read_mib=read.largest / 2**20,
                  logical_read_gib=read.total / 2**30, center=center, volume_sum=lhs)
    if args.check_adjoint:
        # <F y, 1> = <y, F* 1>. Neither side requires all views or all slices.
        def ones(key):
            return torch.ones(tuple(k.stop - k.start for k in key))

        probe = BlockSource(scanner.image_shape, ones)
        t = start()
        count, rhs = 0, 0.0
        for a, gradient in iter_fdk_adjoint(scanner, probe, **options):
            if a.start != count or gradient.size(0) != a.stop - a.start:
                raise ArithmeticError("Missing or repeated views")
            rhs += (data[a] * gradient).sum(dtype=torch.float64).item()
            count = a.stop
            del gradient
        error = abs(lhs - rhs) / max(1e-12, abs(lhs), abs(rhs))
        result.update(adjoint=stats(t), adjoint_dot=rhs, relative_dot_error=error)
        if count != args.views or not error < 1e-4:
            raise ArithmeticError(f"Invalid transpose: {count} views, relative error {error}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--views", type=int, default=120)
    parser.add_argument("--detector", type=int, default=512)
    parser.add_argument("--workspace-mib", type=int, default=64)
    parser.add_argument("--allocator-mib", type=int, default=512)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--directory", type=Path, default=None)
    parser.add_argument("--check-adjoint", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.directory) as directory:
        print(json.dumps(run(args, Path(directory) / "sphere.raw"), indent=2, allow_nan=False))
