"""Fit small axis-dependent timing corrections on disjoint Bonn 7 T spiral arms."""

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI, encode_with_trajectory, estimate_coil_sensitivities
from validate_mri_bonn_spiral import (
    REVISION, gradient_transform, input_files, load_acquisition, relative_l2,
)


def evaluate(directory, device):
    paths = input_files(directory, download=False)
    shape, acs, acquisitions, _, metadata = load_acquisition(paths, coils=8)
    maps = estimate_coil_sensitivities(torch.from_numpy(acs).to(device), image_shape=shape, calibration_radius=0.12)
    arms = metadata["interleaves"]
    # Convert the logical FOV offset of each spiral arm to image pixels (y, x).
    with h5py.File(paths["raw"], "r") as source:
        offsets = np.stack([gradient_transform(a)[1][:2] for a in source["dataset/data"][-arms:]])
    pixels = np.array(shape[::-1]) / metadata["field_of_view_mm_xy"]
    offsets = torch.tensor((pixels * offsets)[:, ::-1].copy(), device=device, dtype=torch.float32)
    train = torch.arange(arms, device=device) % 5 != 4
    results = {}
    for name, (kspace, signal) in acquisitions.items():
        trajectory = torch.from_numpy(kspace).to(device)
        observed = torch.from_numpy(signal).to(device)
        velocity, = torch.gradient(trajectory, dim=1)

        def corrected(delay, mask, stride=1):
            # Linearize k(t - delay) along each readout. Undo the phase
            # associated with the old FOV offset before comparing residuals.
            shift = -delay * velocity[mask, ::stride]
            phase = (shift * offsets[mask, None]).sum(-1)
            measured = observed[mask, :, ::stride] * torch.exp((-2j * math.pi) * phase[:, None])
            coordinates = trajectory[mask, ::stride] + shift
            return coordinates.flatten(0, 1), measured.transpose(0, 1).flatten(1)

        def scanner(points):
            return NonCartesianMRI(
                shape, points, coil_sensitivities=maps, layout="HW", backend="nufft",
                execution=ExecutionConfig(device=device),
            )

        def reconstruct(delay):
            points, y = corrected(delay, train)
            return scanner(points).reconstruct(y, iterations=15, regularization=0.005)

        delay_parameter = torch.nn.Parameter(trajectory.new_zeros(2))
        with torch.no_grad():
            image = reconstruct(delay_parameter)

        def objective():
            points, y = corrected(2 * delay_parameter.tanh(), train, 8)
            prediction = encode_with_trajectory(
                image, points, coil_sensitivities=maps, layout="HW", backend="nufft",
            )
            return (prediction - y).abs().square().sum() / y.abs().square().sum()

        optimizer = torch.optim.LBFGS([delay_parameter], max_iter=12, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            loss.backward()
            return loss

        start = optimizer.step(closure).item()
        with torch.no_grad():
            end = objective().item()
            delay = 2 * delay_parameter.tanh()
            if not 0 <= end <= start or not torch.isfinite(delay).all():
                raise ArithmeticError("Invalid fitted delays or objective.")
            updated = reconstruct(delay)
            points, y = corrected(torch.zeros_like(delay), ~train)
            original_error = relative_l2(scanner(points)(image), y)
            points, y = corrected(delay, ~train)
            updated_error = relative_l2(scanner(points)(updated), y)
            results[name] = dict(
                delay_yx_us=(delay * metadata["adc_dwell_us"]).tolist(),
                train_before=start**0.5, train_after=end**0.5,
                heldout_before=original_error, heldout_after=updated_error,
            )
    return dict(revision=REVISION, device=device, torch=torch.__version__,
                heldout_interleaves=torch.where(~train)[0].tolist(), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(evaluate(args.directory, args.device), indent=2, allow_nan=False))
