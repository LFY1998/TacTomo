"""Validate explicit view tables on measured fan and parallel CT projections."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, OSSARTConfig, ParallelBeamGeometry, intensity_to_line_integrals


PARALLEL_SOURCE = (
    "https://raw.githubusercontent.com/DiamondLightSource/httomo/"
    "affb6bf8101dcdb647aa2c16436d4e93f4922987/tests/test_data/tomo_standard.nxs"
)
PARALLEL_SHA256 = "f44b0cb6135532d51c09869fc77b6337c69bd80b0d6df2d8866c144825b22e09"


def heldout_reprojection(geometry, measurements, valid, device):
    # Keep two views and hold out two views per group. The fit views have
    # uneven gaps even when the original acquisition is uniform.
    fit = np.arange(len(measurements)) % 4 < 2
    score = ~fit
    execution = ExecutionConfig(device=device)
    heldout = CTSimulator(geometry(score), layout="HW", execution=execution)
    input_data = torch.as_tensor(measurements[fit], device=device)
    reference = torch.as_tensor(measurements[score][valid[score]], device=device)
    mask = torch.as_tensor(valid[score], device=device)
    results = {}
    for iterations in (1, 8):
        scanner = CTSimulator(
            geometry(fit), layout="HW", execution=execution,
            reconstruction=OSSARTConfig(
                max_iterations=iterations, n_subsets=8, tolerance=0, shuffle_subsets=False, nonnegative=True,
            ),
        )
        predicted = heldout.project(scanner.reconstruct(input_data))[mask]
        results[str(iterations)] = {
            "line_integral_relative_l2": float((predicted - reference).norm() / reference.norm()),
            "transmission_rmse_pp": float(100 * ((-predicted).exp() - (-reference).exp()).square().mean().sqrt()),
        }
    return {
        "fit_views": int(fit.sum()), "heldout_views": int(score.sum()), "heldout_rays": int(mask.sum()),
        "heldout_metrics_by_iterations": results,
    }


def validate_parallel(path, device):
    import h5py

    if hashlib.sha256(path.read_bytes()).hexdigest() != PARALLEL_SHA256:
        raise ValueError("Unexpected HTTomo NeXus checksum.")
    row = 64
    with h5py.File(path) as file:
        scan = file["entry1/tomo_entry"]
        key = scan["instrument/detector/image_key"][:]
        values = scan["instrument/detector/data"][:, row, :].astype(np.float32)
        angles = np.deg2rad(scan["sample/rotation_angle"][:][key == 0])
    raw = values[key == 0]
    flat, dark = (values[key == label].mean(0) for label in (1, 2))
    projections = intensity_to_line_integrals(raw, flat=flat, dark=dark)
    detectors = raw.shape[-1]
    cos, sin = np.cos(angles), np.sin(angles)
    fit = np.arange(len(angles)) % 4 < 2
    # The first moment of a complete parallel sinogram is a constant plus
    # a sinusoid. Fit the index of the axis using only the training views.
    positive = np.maximum(0, projections[fit])
    centroid = positive @ np.arange(detectors) / positive.sum(-1)
    basis = np.column_stack((np.ones(fit.sum()), cos[fit], sin[fit]))
    axis = float(np.linalg.lstsq(basis, centroid, rcond=None)[0][0])
    step = np.column_stack((cos, sin))
    centers = ((detectors - 1) / 2 - axis) * step
    vectors = np.column_stack((sin, -cos, centers, step))

    def geometry(select):
        return ParallelBeamGeometry.from_vectors(detectors, detectors, vectors[select], unit="normalized")

    return {
        "source": PARALLEL_SOURCE, "detector_row": row, "axis_detector_index_fitted_on_training_views": axis,
        **heldout_reprojection(geometry, projections, raw > dark, device),
    }


def validate_fan(cache, device):
    from validate_walnut_hap import (
        DETECTOR_BIN, IMAGE_SIZE, PIXEL_MM, PROJECTION_SHAPE, TRIM, VIEWS, load_acquisition, prepare_detector,
    )

    info, raw, flat, bad = load_acquisition(cache)
    counts, air, valid, _, _ = prepare_detector(raw, flat, bad)
    # Score the measured high energy window only. Angle values and the fixed
    # source distances, bin pitch and U center come from the published scan.
    measured = intensity_to_line_integrals(counts[1], flat=air[1]).astype(np.float32)
    angles = np.unwrap(info["objViewAngle"][VIEWS - 1])
    radial = np.column_stack((np.cos(angles), np.sin(angles)))
    tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
    source_distance, separation, pitch = (float(info[key]) for key in ("SID", "SDD", "fDetU"))
    u_center = (np.arange(PROJECTION_SHAPE[-1])[TRIM].mean() - (float(info["U0"]) - 1)) * pitch
    u_step = DETECTOR_BIN * pitch
    centers = (separation - source_distance) * radial + u_center * tangent
    vectors = np.column_stack((-source_distance * radial, centers, u_step * tangent))
    detectors = measured.shape[-1]
    coordinate = (np.arange(detectors) - (detectors - 1) / 2) * u_step + u_center
    uniform_offset = angles - 2 * np.pi * np.arange(len(angles)) / len(angles)

    def geometry(select):
        return FanBeamGeometry.from_vectors(IMAGE_SIZE, detectors, vectors[select], pixel_size=PIXEL_MM)

    return {
        "source": "https://doi.org/10.5281/zenodo.17328375",
        "angle_encoder_peak_deviation_from_uniform_deg": float(np.rad2deg(abs(uniform_offset - uniform_offset.mean()).max())),
        "detector_object_band_half_width_mm": 65,
        **heldout_reprojection(geometry, measured, valid[1] & (abs(coordinate) < 65), device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel-nexus", type=Path, help="Path to the pinned HTTomo tomo_standard.nxs")
    parser.add_argument("--fan-cache", type=Path, help="Path prepared by validate_walnut_hap.py")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.parallel_nexus or args.fan_cache):
        parser.error("Choose at least one measurement source.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = {"device": args.device}
    with torch.inference_mode():
        if args.parallel_nexus:
            report["parallel"] = validate_parallel(args.parallel_nexus, args.device)
        if args.fan_cache:
            report["fan"] = validate_fan(args.fan_cache, args.device)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
