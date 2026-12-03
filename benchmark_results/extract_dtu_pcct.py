"""Extract selected detector channels from the original DTU spectral CT files."""

import argparse
from pathlib import Path

import h5py
import numpy as np


SCAN_NAME = "HER_acq19-02-13-16-01-00.h5"
FLAT_NAME = "HER_acq19-02-13-16-00-40.h5"


def extract(directory: Path, channels: list[int], output: Path) -> None:
    if not channels or len(set(channels)) != len(channels) or any(
        channel < 1 or channel > 128 for channel in channels
    ):
        raise ValueError("channels must be distinct indices in [1, 128]")
    with h5py.File(directory / SCAN_NAME, "r") as scan, h5py.File(directory / FLAT_NAME, "r") as flat:
        keys = [f"Bin_{channel:03d}" for channel in channels]
        for key in keys:
            if scan[key].shape != (3700, 640) or flat[key].shape != (100, 640):
                raise ValueError(f"Unexpected shape for {key} in the DTU source files")
        np.savez_compressed(
            output,
            channels=np.asarray(channels, dtype=np.int64),
            scan=np.stack([scan[key][:] for key in keys]).astype(np.float64, copy=False),
            flat=np.stack([flat[key][:] for key in keys]).astype(np.float64, copy=False),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the two official HDF5 files")
    parser.add_argument("output", type=Path, help="Selected raw channels as an NPZ file")
    parser.add_argument("--channels", nargs="+", type=int, required=True, help="One-based HDF5 bin IDs")
    args = parser.parse_args()
    extract(args.source, args.channels, args.output)


if __name__ == "__main__":
    main()
