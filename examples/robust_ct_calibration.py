"""Synthetic CT calibration with corrupted detector channels and independent test views."""

import argparse
import json
import math

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, fit_ct_poses


def compare(device):
    geometry = FanBeamGeometry(
        (40, 48), 24, 88, 143.0, 80.0, angle_range=(0.13, 0.13 + math.tau), angle_endpoint=False,
    )
    execution = ExecutionConfig(device=device)
    base = torch.tensor(geometry.view_vectors, device=device, dtype=torch.float64)
    source, panel, u = base.split(2, dim=-1)
    sine = torch.tensor(geometry.angles, device=device, dtype=torch.float64).sin()

    def poses(p):
        offset = p[0] + p[1] * sine
        return torch.cat((source, panel + offset[:, None] * u, u), dim=1)

    y, x = torch.meshgrid(torch.arange(40, device=device), torch.arange(48, device=device), indexing="ij")
    image = torch.exp(-((x - 25).square() + (y - 18).square()) / 99)
    image += 0.8 * torch.exp(-((x - 14).square() + (y - 24).square()) / 27)

    def native(vectors):
        calibrated = FanBeamGeometry.from_vectors(geometry.img_size_2d, geometry.n_detectors, vectors.cpu().numpy())
        return CTSimulator(calibrated, layout="HW", execution=execution)(image)

    truth = base.new_tensor((0.31, -0.24))
    clean = native(poses(truth))
    test = torch.arange(geometry.n_views, device=device) % 4 == 0
    train = torch.arange(clean.numel(), device=device).view_as(clean)[~test].flatten()
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(734))
    observed = clean + 0.002 * noise.to(device)
    # Persistent positive errors on three adjacent channels in training only.
    observed[~test, 58:61] += 5
    observed[test] = torch.nan
    initial = torch.zeros_like(truth)

    def evaluate(delta):
        result = fit_ct_poses(
            image, geometry, observed, initial, poses, layout="HW", ray_indices=train,
            ray_chunk_size=512, huber_delta=delta,
        )
        error = native(result.view_vectors)[test] - clean[test]
        return {
            "fit_pixels": result.parameters.tolist(), "status": result.status,
            "max_error_pixels": float((result.parameters - truth).abs().max()),
            "heldout_relative_l2": float(error.norm() / clean[test].norm()),
        }

    return {
        "synthetic": True, "device": str(image.device), "truth_pixels": truth.tolist(),
        "training_rays": train.numel(), "corrupted_rays": int((~test).sum()) * 3, "heldout_views": int(test.sum()),
        "squared": evaluate(None), "huber_0.03": evaluate(0.03),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    results = compare(args.device)
    print(json.dumps(results, indent=2, allow_nan=False))
    robust, squared = results["huber_0.03"], results["squared"]
    if args.verify and not (robust["max_error_pixels"] < 0.01
                            and robust["heldout_relative_l2"] < 0.1 * squared["heldout_relative_l2"]):
        raise ArithmeticError("Robust pose fit failed the synthetic calibration check.")
