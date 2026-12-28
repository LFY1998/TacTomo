"""Regularized sparse CT and streamed data consistency on pinned 2DeteCT slice 4531."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tactomo import BlockSource, ExecutionConfig
from tactomo.acceleration import partition
from tactomo.ct import CTSimulator
from tactomo.solvers import FISTA, L1, PDHG, TV, WeightedLeastSquares, cgls, solve
from validate_2detect_raw import (
    ARCHIVE_SHA256, PROJECTIONS, align_reference, calibrate, geometry, heldout_metrics,
    image_metrics, read_case,
)


def relative_error(actual, reference):
    return float((actual - reference).norm() / reference.norm().clamp_min(1e-12))


def compare_loss(scanner, x, data, weights):
    # Compare a single pass over fixed measured blocks to a resident tensor.
    image = x.detach().requires_grad_()
    residual = torch.where(weights, scanner(image) - data, 0)
    reference = residual.square().sum() / 2
    expected, = torch.autograd.grad(reference, image)
    source = BlockSource.from_array(data.cpu())
    mask = BlockSource.from_array(weights.cpu())
    system = partition(scanner, axis="A", chunk_size=7)
    streamed = system.data_loss(image, source, weights=mask)
    actual, = torch.autograd.grad(streamed, image)
    errors = dict(loss=relative_error(streamed.detach(), reference.detach()),
                  gradient=relative_error(actual, expected))
    if not max(errors.values()) < 5e-5:
        raise ArithmeticError(f"Streamed data fidelity mismatch: {errors}")
    return errors


def run(archive, device, iterations):
    side, views = 192, 60
    stride = PROJECTIONS // views
    files, published = read_case(archive)
    low = calibrate(files["low_dose"])
    high = calibrate(files["high_dose"])
    train = np.arange(0, PROJECTIONS, stride)
    holdout = train + stride // 2
    reference, roi = align_reference(published, side)
    execution = ExecutionConfig(device=device, differentiable=True)
    scanner = CTSimulator(geometry(side, views, 0), layout="HW", execution=execution)
    check = CTSimulator(geometry(side, views, stride // 2), layout="HW", execution=execution)
    y = torch.from_numpy(low["line"][train]).to(device)
    mask = torch.from_numpy(low["valid"][train]).to(device)
    y = y.masked_fill(~mask, torch.nan)
    fidelity = WeightedLeastSquares(mask)

    def evaluate(algorithm, penalty):
        return solve(scanner, y, algorithm=algorithm, regularizer=penalty, fidelity=fidelity)

    pdhg = PDHG(iterations=iterations, nonnegative=True)
    fista = FISTA(iterations=iterations, nonnegative=True)
    cases = {
        "cgls_32": lambda: cgls(scanner, y, max_iterations=32, weights=mask, regularization=0.05),
        "pdhg": lambda: evaluate(pdhg, None),
        "pdhg_tv_0.5": lambda: evaluate(pdhg, TV(0.5)),
        "pdhg_tv_5": lambda: evaluate(pdhg, TV(5.0)),
        "fista": lambda: evaluate(fista, None),
        "fista_l1_0.01": lambda: evaluate(fista, L1(0.01)),
    }
    results = {}
    for label, operation in cases.items():
        start = perf_counter()
        image = operation()
        array = image.cpu().numpy()
        elapsed = perf_counter() - start
        result = {"seconds": elapsed, "published_image": image_metrics(array, reference, roi),
                  "heldout": heldout_metrics(check(image).cpu().numpy(), high, holdout)}
        if label == "pdhg_tv_0.5":
            result["streamed_relative_error"] = compare_loss(scanner, image, y, mask)
        results[label] = result
    return dict(archive_sha256=ARCHIVE_SHA256, device=str(scanner.device), torch=torch.__version__,
                image_size=side, stride=stride, training_views=len(train), heldout_views=len(holdout),
                iterations=iterations, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="2DeteCT slice 4531 ZIP")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", default=80, type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(run(args.archive, args.device, args.iterations), indent=2, allow_nan=False))
