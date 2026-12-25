"""Compare density-compensated and uniform adjoints on the Bonn 7 T spiral scan."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI, estimate_coil_sensitivities
from tactomo.mri.tools import estimate_density_compensation

from validate_mri_bonn_spiral import (
    REVISION,
    input_files,
    load_acquisition,
    orient_reference,
    relative_l2,
)


def evaluate(directory, device, coils, iterations, download):
    shape, acs, acquisitions, reference, metadata = load_acquisition(input_files(directory, download), coils)
    reference, orientation = orient_reference(acs, shape, reference)
    reference = torch.from_numpy(reference).to(device)
    points, signal = acquisitions["girf"]
    training = np.arange(len(points)) % 5 != 4
    maps = estimate_coil_sensitivities(torch.from_numpy(acs).to(device), image_shape=shape, calibration_radius=0.12)
    execution = ExecutionConfig(device=device)

    def acquisition(selected):
        coordinates = torch.tensor(points[selected].reshape(-1, 2), device=device)
        samples = torch.tensor(signal[selected].transpose(1, 0, 2).reshape(signal.shape[1], -1), device=device)
        model = NonCartesianMRI(
            shape, coordinates, layout="HW", backend="nufft", coil_sensitivities=maps, execution=execution,
        )
        return coordinates, samples, model

    coordinates, observed, model = acquisition(training)
    _, heldout, heldout_model = acquisition(~training)
    weights = estimate_density_compensation(coordinates, shape, iterations=iterations)
    results = {}
    for name, samples in (("uniform", observed), ("density_compensated", observed * weights)):
        estimate = model.adjoint(samples)
        prediction = model.simulate(estimate)
        measurement_scale = torch.vdot(prediction.flatten(), observed.flatten()) / prediction.abs().square().sum()
        amplitude = estimate.abs()
        image_scale = (amplitude * reference).sum() / amplitude.square().sum()
        results[name] = {
            "bart_magnitude_relative_l2_after_global_scale": relative_l2(amplitude * image_scale, reference),
            "heldout_complex_relative_l2_after_training_scale": relative_l2(
                heldout_model.simulate(estimate * measurement_scale), heldout,
            ),
        }
    return {
        "source_revision": REVISION,
        "device": str(device),
        "acquisition": metadata,
        "bart_reference_orientation": orientation,
        "heldout_zero_based_interleaves": np.flatnonzero(~training).tolist(),
        "density_iterations": iterations,
        "density_weight_sum": float(weights.sum()),
        "adjoint_comparison": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if min(args.threads, args.iterations) < 1 or not 1 <= args.coils <= 32:
        parser.error("Use positive threads and iterations, and one to 32 coils.")
    torch.set_num_threads(args.threads)
    with torch.no_grad():
        report = evaluate(args.directory, torch.device(args.device), args.coils, args.iterations, args.download)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
