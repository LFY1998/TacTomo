"""Compare resident and file-backed TV-PDHG on 2DeteCT slice 4531."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from tactomo import BlockSource, ExecutionConfig
from tactomo.acceleration import partition
from tactomo.ct import CTSimulator
from tactomo.solvers import PDHG, TV, WeightedLeastSquares, solve
from validate_2detect_inverse import relative_error
from validate_2detect_raw import (
    ARCHIVE_SHA256, PROJECTIONS, align_reference, calibrate, geometry, heldout_metrics, image_metrics, read_case,
)


def disk_source(path, values):
    np.save(path, values)
    data = np.load(path, mmap_mode="r")
    reads = []

    def read(key):
        selection = data[key]
        if selection.shape[0] > 7:
            raise ArithmeticError("Read exceeded the requested view chunk size.")
        reads.append(selection.nbytes)
        return selection

    return BlockSource(data.shape, read, dtype=torch.from_numpy(np.empty((), dtype=data.dtype)).dtype), reads


def run(archive, device, directory):
    side, views = 192, 60
    stride = PROJECTIONS // views
    raw, published = read_case(archive)
    low, high = calibrate(raw["low_dose"]), calibrate(raw["high_dose"])
    train = np.arange(0, PROJECTIONS, stride)
    test = train + stride // 2
    reference, roi = align_reference(published, side)
    valid = low["valid"][train]
    data = np.where(valid, low["line"][train], np.nan)
    source, observed_reads = disk_source(directory / "lines.npy", data)
    mask, mask_reads = disk_source(directory / "mask.npy", valid)
    execution = ExecutionConfig(device=device, differentiable=True)
    scanner = CTSimulator(geometry(side, views, 0), layout="HW", execution=execution)
    check = CTSimulator(geometry(side, views, stride // 2), layout="HW", execution=execution)
    op = partition(scanner, axis="A", chunk_size=7, prefetch=True)
    initial = torch.zeros(scanner.image_shape, device=device, requires_grad=True)

    def evaluate(model, observations, weights):
        start = perf_counter()
        image, info = solve(
            model, observations, algorithm=PDHG(iterations=80, nonnegative=True), regularizer=TV(0.5),
            initial=initial, fidelity=WeightedLeastSquares(weights), checkpoint_interval=10, return_info=True,
        )
        forward_reads = (len(observed_reads), len(mask_reads))
        gradient, = torch.autograd.grad(image.square().mean(), initial)
        if image.is_cuda:
            torch.cuda.synchronize(image.device)
        seconds = perf_counter() - start
        if not bool(gradient.norm() > 0):
            raise ArithmeticError("No initial-image gradient.")
        array = image.detach().cpu().numpy()
        result = {
            "seconds_including_backward": seconds, "objective": info.objective.item(),
            "initial_gradient_norm": float(gradient.norm()), "published_image": image_metrics(array, reference, roi),
            "heldout": heldout_metrics(check(image.detach()).cpu().numpy(), high, test),
            "forward_reads": dict(observations=forward_reads[0], mask=forward_reads[1]),
            "backward_reads": dict(observations=len(observed_reads) - forward_reads[0],
                                   mask=len(mask_reads) - forward_reads[1]),
        }
        return result, image.detach(), gradient

    dense, image, gradient = evaluate(scanner, torch.from_numpy(data).to(device), torch.from_numpy(valid).to(device))
    streamed, actual, derivative = evaluate(op, source, mask)
    relative = dict(image=relative_error(actual, image), gradient=relative_error(derivative, gradient))
    if len(observed_reads) != 2 * len(op.plan()):
        raise ArithmeticError("Expected one measurement read per block and one extra pass for diagnostics.")
    if not (relative["image"] < 1e-4 and relative["gradient"] < 1e-2):
        raise ArithmeticError(f"Unexpected discrepancy: {relative}")
    return {
        "archive_sha256": ARCHIVE_SHA256, "device": str(scanner.device), "torch": torch.__version__,
        "image_size": side, "training_views": len(train), "test_views": len(test), "iterations": 80,
        "view_chunk_size": 7, "measurement_reads": len(observed_reads), "mask_reads": len(mask_reads),
        "largest_measurement_bytes": max(observed_reads), "largest_mask_bytes": max(mask_reads),
        "relative_error": relative, "dense": dense, "streamed": streamed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="2DeteCT slice 4531 ZIP")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=args.directory) as tmp:
        print(json.dumps(run(args.archive, args.device, Path(tmp)), indent=2, allow_nan=False))
