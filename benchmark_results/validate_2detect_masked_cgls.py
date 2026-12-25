"""Compare CT reconstruction with a detector gap on the 2DeteCT slice 4531."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CGLSConfig, CTSimulator

from validate_2detect_raw import align_reference, calibrate, geometry, heldout_metrics, image_metrics, read_case


def evaluate(archive, device):
    image_size, views, stride = 192, 360, 10
    first_missing, last_missing = 360, 464
    files, published = read_case(archive)
    low = calibrate(files["low_dose"])
    high = calibrate(files["high_dose"])
    training = np.arange(0, views * stride, stride)
    heldout = training + stride // 2
    reference, roi = align_reference(published, image_size)

    config = CGLSConfig(max_iterations=32, regularization=0.05)
    execution = ExecutionConfig(device=device)
    scan = CTSimulator(geometry(image_size, views, 0), layout="HW", reconstruction=config, execution=execution)
    check = CTSimulator(geometry(image_size, views, stride // 2), layout="HW", execution=execution)
    observations = torch.from_numpy(low["line"][training]).to(device)
    mask = torch.from_numpy(low["valid"][training]).to(device)
    mask[:, first_missing:last_missing] = False
    data = observations.masked_fill(~mask, float("nan"))

    results = {}
    for name, values, weights in (("zero_filled", data.nan_to_num(), None), ("masked", data, mask)):
        image = scan.reconstruct(values, weights=weights)
        results[name] = {
            "published_image": image_metrics(image.cpu().numpy(), reference, roi),
            "heldout_high_dose_rays": heldout_metrics(check.project(image).cpu().numpy(), high, heldout),
        }
    return {
        "device": str(scan.device),
        "image_size": image_size,
        "views_per_split": views,
        "acquisition_stride": stride,
        "missing_detector_slice": [first_missing, last_missing],
        "valid_input_fraction": float(mask.float().mean()),
        "max_iterations": config.max_iterations,
        "regularization": config.regularization,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Pinned 2DeteCT slice 4531 ZIP.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be a positive integer.")
    torch.set_num_threads(args.threads)
    with torch.no_grad():
        report = evaluate(args.archive, torch.device(args.device))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
