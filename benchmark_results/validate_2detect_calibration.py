"""Refine detector alignment on 2DeteCT 4531, with disjoint low-dose test views."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tactomo.ct import fit_ct_poses, project_with_poses
from validate_2detect_raw import (
    ARCHIVE_SHA256, BINNED_DETECTOR_PITCH_MM, DETECTORS, PROJECTIONS,
    align_reference, calibrate, geometry, heldout_metrics, read_case,
)


def pose_model(scan, device):
    vectors = torch.tensor(scan.view_vectors, device=device, dtype=torch.float64)
    source, center, u = vectors.split(2, dim=-1)
    angle = torch.tensor(scan.angles, device=device, dtype=torch.float64)
    basis = torch.stack((torch.ones_like(angle), angle.sin(), angle.cos()), dim=1)

    def poses(parameters):
        offset = basis @ parameters
        return torch.cat((source, center + offset[:, None] * u, u), dim=1)

    return poses


def run(archive, device):
    # All model choices and the training set are fixed before evaluating held-out views.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    side, views = 384, 60
    stride = PROJECTIONS // views
    train = np.arange(0, PROJECTIONS, stride)
    test = train + stride // 2
    files, published = read_case(archive)
    low = calibrate(files["low_dose"])
    reference, _ = align_reference(published, side)
    image = torch.from_numpy(reference).to(device)
    scanner = geometry(side, views, 0)
    model = pose_model(scanner, image.device)
    ids = torch.arange(views * DETECTORS, device=image.device).view(views, -1)[:, 3::8].reshape(-1)
    observations = torch.from_numpy(low["line"][train])
    valid = torch.from_numpy(low["valid"][train])
    baseline = torch.zeros(3, device=image.device, dtype=torch.float64)
    injected = baseline.new_tensor((1.5, -0.8, 0.6))
    chunk = 2048 if image.is_cuda else 512

    def fit(initial):
        start = perf_counter()
        report = fit_ct_poses(
            image, scanner, observations, initial, model, layout="HW", ray_indices=ids,
            weights=valid, ray_chunk_size=chunk, huber_delta=0.05, max_iterations=12,
        )
        params = report.parameters.tolist()
        return {
            "seconds": perf_counter() - start, "status": report.status,
            "training_huber_cost": report.loss_history, "jacobian_rank": report.jacobian_rank,
            "offsets_pixels": params,
        }

    nominal = fit(baseline)
    perturbed = fit(injected)
    test_scan = geometry(side, views, stride // 2)
    test_model = pose_model(test_scan, image.device)

    def evaluate(parameters):
        prediction = project_with_poses(
            image, test_scan, test_model(parameters), layout="HW", ray_chunk_size=chunk,
        )
        return heldout_metrics(prediction.cpu().numpy(), low, test)

    fit_a = baseline.new_tensor(nominal["offsets_pixels"])
    fit_b = baseline.new_tensor(perturbed["offsets_pixels"])
    return {
        "archive_sha256": ARCHIVE_SHA256, "torch": torch.__version__, "device": str(image.device),
        "reference": "published high-dose reconstruction", "reference_size": side,
        "training_views": views, "training_rays": ids.numel(), "heldout_views": len(test),
        "u_pitch_mm": BINNED_DETECTOR_PITCH_MM, "injected_pixels": injected.tolist(),
        "nominal_start": nominal, "perturbed_start": perturbed,
        "max_fit_difference_pixels": float((fit_a - fit_b).abs().max()),
        "heldout_low_dose": {
            "nominal": evaluate(baseline), "nominal_fit": evaluate(fit_a),
            "perturbed": evaluate(injected), "perturbed_fit": evaluate(fit_b),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="2DeteCT slice 4531 ZIP")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.device), indent=2, allow_nan=False))
