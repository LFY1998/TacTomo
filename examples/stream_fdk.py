"""Write a reconstructed volume to a .npy file one physical Z slab at a time."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, iter_fdk


@torch.no_grad()
def write_volume(path, scanner, measurements, devices, depth):
    # The example declares layout XYZ. Only the current CPU slab is materialized.
    result = np.lib.format.open_memmap(path, mode="w+", shape=scanner.image_shape, dtype=np.float32)
    for z, slab in iter_fdk(scanner, measurements, devices=devices, slab_depth=depth):
        result[..., z] = slab.numpy()
    result.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--devices", nargs="+", default=["cpu"])
    parser.add_argument("--depth", type=int, default=7)
    args = parser.parse_args()
    if args.path.exists():
        parser.error("Choose a new output path")
    geometry = ConeBeamGeometry((48, 52, 24), 72, (128, 61), (1.1, 1.0), 300, 100)
    scanner = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"))
    volume = torch.zeros(scanner.image_shape)
    volume[8:27, 20:36, 6:20] = 1
    data = scanner(volume)
    write_volume(args.path, scanner, data, args.devices, args.depth)
    # This small demo can also be reconstructed in memory for validation.
    check = np.load(args.path, mmap_mode="r")
    np.testing.assert_allclose(check, scanner.reconstruct(data).numpy(), rtol=2e-4, atol=2e-5)
    print(f"Verified {check.shape} {check.dtype} volume in {args.path}")


if __name__ == "__main__":
    main()
