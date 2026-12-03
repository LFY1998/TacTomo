"""Reconstruct selected raw DTU photon-counting CT bins and predict held-out views.

The NPZ input contains the official one-based HDF5 bin IDs in `channels`,
their scan frames in `scan` (E, 3700, 640), and air frames in `flat`
(E, 100, 640). Extract the arrays with extract_dtu_pcct.py.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FBPConfig, FanBeamGeometry, OSSARTConfig
from tactomo.ct.preprocessing import intensity_to_line_integrals


DATASET = "https://doi.org/10.5281/zenodo.4482071"
SCAN_FRAMES = 3700
FLAT_FRAMES = 100
VIEWS = 360
FRAMES_PER_DEGREE = 10
MODULE_PIXELS = 128
MEASURED_PIXELS = 5 * MODULE_PIXELS
GAP_FRACTIONS = np.array([0.25, 0.4, 0.6, 0.75], dtype=np.float64)
PADDED_PIXELS = MEASURED_PIXELS + 4 * GAP_FRACTIONS.size
SOURCE_TO_AXIS_MM = 81.66
SOURCE_TO_DETECTOR_MM = 114.19
DETECTOR_PITCH_MM = 0.08025
DETECTOR_OFFSET_MM = 4.41 * DETECTOR_PITCH_MM
PUBLISHED_FOV_MM = PADDED_PIXELS * DETECTOR_PITCH_MM * SOURCE_TO_AXIS_MM / SOURCE_TO_DETECTOR_MM


def read_counts(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        channels, scan, flat = (arrays[key] for key in ("channels", "scan", "flat"))
    if (
        channels.ndim != 1 or not channels.size or channels.dtype.kind not in "iu"
        or np.unique(channels).size != channels.size or np.any((channels < 1) | (channels > 128))
    ):
        raise ValueError("channels must contain distinct one-based DTU bin IDs from 1 to 128")
    for name, counts, frames in (("scan", scan, SCAN_FRAMES), ("flat", flat, FLAT_FRAMES)):
        if counts.shape != (channels.size, frames, MEASURED_PIXELS):
            raise ValueError(f"{name} must have shape ({channels.size}, {frames}, {MEASURED_PIXELS})")
        if counts.dtype.kind not in "fiu" or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError(f"{name} must contain finite nonnegative counts")
    return channels, scan, flat


def insert_detector_gaps(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the publisher's count-domain module seam interpolation."""
    modules = np.split(counts, MEASURED_PIXELS // MODULE_PIXELS, axis=-1)
    blocks = [modules[0]]
    measured = [np.ones(MODULE_PIXELS, dtype=bool)]
    for left, right in zip(modules, modules[1:]):
        blocks.extend((left[..., -1:] * (1 - GAP_FRACTIONS) + right[..., :1] * GAP_FRACTIONS, right))
        measured.extend((np.zeros(GAP_FRACTIONS.size, dtype=bool), measured[0]))
    return np.concatenate(blocks, axis=-1), np.concatenate(measured)


def prepare_projections(
    scan: np.ndarray, flat: np.ndarray, *, publisher_overlap: bool, insert_gaps: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return signed log projections, valid positive-count rays, and native-pixel mask."""
    # Publisher MATLAB uses inclusive 1-based frames 6 through 16 at view zero.
    # The 9-frame interior retains the same center without sharing boundary frames.
    first_frame, window = (5, 11) if publisher_overlap else (6, 9)
    windows = np.lib.stride_tricks.sliding_window_view(scan, window, axis=1)
    counts = windows[:, first_frame:first_frame + VIEWS * FRAMES_PER_DEGREE:FRAMES_PER_DEGREE].mean(
        axis=-1, dtype=np.float64
    )
    flats = flat.mean(axis=1, keepdims=True, dtype=np.float64)
    if insert_gaps:
        counts, measured = insert_detector_gaps(counts)
        flats, _ = insert_detector_gaps(flats)
    else:
        measured = np.ones(MEASURED_PIXELS, dtype=bool)

    valid = (counts > 0) & (flats > 0)
    line_integrals = intensity_to_line_integrals(
        counts, flat=np.where(flats > 0, flats, 1), minimum_transmission=np.finfo(counts.dtype).tiny
    )
    line_integrals[~valid] = np.nan
    # ASTRA's positive detector vector is the negative TacTomo tangent.
    return line_integrals[..., ::-1].copy(), valid[..., ::-1].copy(), measured[::-1].copy()


def fill_missing_views(projections: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate unusable rays within each training angle independently."""
    filled = projections.copy()
    detector = np.arange(projections.shape[-1])
    for energy, view in np.argwhere(~valid.all(axis=-1)):
        good = valid[energy, view]
        if not good.any():
            raise ValueError(f"No positive detector measurements for energy index {energy}, training view {view}")
        row = filled[energy, view]
        row[~good] = np.interp(detector[~good], detector[good], row[good])
    return filled


def geometry(image_size: int, n_detectors: int, views: int) -> FanBeamGeometry:
    # ASTRA source at angle a is (S sin(a), -S cos(a)); TacTomo starts on -x.
    angle_start = math.pi / 2
    return FanBeamGeometry(
        image_size=image_size,
        n_angles=views,
        n_detectors=n_detectors,
        source_distance=SOURCE_TO_AXIS_MM,
        detector_distance=SOURCE_TO_DETECTOR_MM - SOURCE_TO_AXIS_MM,
        detector_spacing=DETECTOR_PITCH_MM,
        detector_offset=DETECTOR_OFFSET_MM,
        pixel_size=PUBLISHED_FOV_MM / image_size,
        angle_range=(angle_start, angle_start + math.tau),
        angle_endpoint=False,
    )


def ray_errors(predicted: np.ndarray, observed: np.ndarray, valid: np.ndarray) -> dict:
    predicted = predicted[valid].astype(np.float64)
    observed = observed[valid]
    if not observed.size or not np.isfinite(predicted).all():
        raise ValueError("Reprojection requires usable measurements and finite predictions")
    residual = predicted - observed
    norm = np.linalg.norm(observed)
    return {
        "measured_ray_count": int(observed.size),
        "log_rmse": float(np.sqrt(np.mean(residual**2))),
        "log_mae": float(np.mean(np.abs(residual))),
        "log_bias": float(np.mean(residual)),
        "log_abs_error_p95": float(np.percentile(np.abs(residual), 95)),
        "relative_l2_error": float(np.linalg.norm(residual) / norm) if norm > 0 else None,
    }


def validate(
    channels: np.ndarray, scan: np.ndarray, flat: np.ndarray, args: argparse.Namespace
) -> tuple[dict, dict[str, np.ndarray]]:
    observed, valid, measured = prepare_projections(
        scan, flat, publisher_overlap=args.publisher_overlap, insert_gaps=not args.compact_detector
    )
    train = slice(0, None, 2)
    holdout = slice(1, None, 2)
    measured_valid = valid & measured
    training_valid = valid[:, train]
    inputs = fill_missing_views(observed[:, train], training_valid)
    train_geometry = geometry(args.image_size, measured.size, VIEWS // 2)
    evaluation_geometry = geometry(args.image_size, measured.size, VIEWS)
    execution = ExecutionConfig(device=args.device)
    evaluation_scanner = CTSimulator(evaluation_geometry, layout="BCHW", execution=execution)
    measurements = torch.as_tensor(inputs[None], dtype=torch.float32, device=evaluation_scanner.device)
    configurations = {
        "fbp": FBPConfig(filter_type=args.filter),
        "ossart": OSSARTConfig(
            max_iterations=args.iterations,
            tolerance=0.0,
            n_subsets=args.subsets,
            nonnegative=True,
        ),
    }
    report = {
        "dataset_doi": DATASET,
        "channel_ids": channels.tolist(),
        "device": str(evaluation_scanner.device),
        "source_to_axis_mm": SOURCE_TO_AXIS_MM,
        "source_to_detector_mm": SOURCE_TO_DETECTOR_MM,
        "detector_pitch_mm": DETECTOR_PITCH_MM,
        "detector_offset_mm": DETECTOR_OFFSET_MM,
        "tactomo_angle_offset_rad": math.pi / 2,
        "detector_reversed": True,
        "field_of_view_mm": PUBLISHED_FOV_MM,
        "image_size": args.image_size,
        "pixel_size_mm": train_geometry.pixel_size,
        "measured_detector_pixels": int(measured.sum()),
        "gap_pixels_interpolated_in_count_domain": int((~measured).sum()),
        "flat_exposures": flat.shape[1],
        "exposures_per_view": 11 if args.publisher_overlap else 9,
        "training_and_holdout_share_boundary_exposures": args.publisher_overlap,
        "training_views": VIEWS // 2,
        "holdout_views": VIEWS // 2,
        "channels": {
            str(channel): {
                "training_native_rays_missing": int((~valid[index, train][:, measured]).sum()),
                "holdout_native_rays_missing": int((~valid[index, holdout][:, measured]).sum()),
                "training_rays_interpolated_for_zero_counts": int((~training_valid[index]).sum()),
            }
            for index, channel in enumerate(channels)
        },
        "methods": {},
    }
    arrays = {}
    if args.save_arrays is not None:
        arrays.update(
            channels=channels,
            view_angles_rad=evaluation_geometry.angles,
            training_view_indices=np.arange(0, VIEWS, 2),
            holdout_view_indices=np.arange(1, VIEWS, 2),
            pixel_size_mm=np.asarray(train_geometry.pixel_size),
            observed_line_integrals=observed,
            measured_valid=measured_valid,
        )
    with torch.inference_mode():
        for method in args.methods:
            scanner = CTSimulator(
                train_geometry, layout="BCHW", execution=execution, reconstruction=configurations[method]
            )
            start = perf_counter()
            image = scanner.reconstruct(measurements)
            reconstruction = image[0].cpu().numpy()
            elapsed = perf_counter() - start
            predicted = evaluation_scanner.project(image)[0].cpu().numpy()
            report["methods"][method] = {
                "configuration": (
                    {"filter": args.filter} if method == "fbp"
                    else {"iterations": args.iterations, "subsets": args.subsets, "nonnegative": True}
                ),
                "reconstruction_wall_seconds": elapsed,
                "channels": {
                    str(channel): {
                        "training": ray_errors(
                            predicted[index, train], observed[index, train], measured_valid[index, train]
                        ),
                        "holdout": ray_errors(
                            predicted[index, holdout], observed[index, holdout], measured_valid[index, holdout]
                        ),
                    }
                    for index, channel in enumerate(channels)
                },
            }
            if args.save_arrays is not None:
                arrays[f"{method}_reconstruction_mm_inv"] = reconstruction
                arrays[f"{method}_predicted_line_integrals"] = predicted
    return report, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ containing channels, scan and flat arrays")
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this path")
    parser.add_argument("--save-arrays", type=Path, help="Save measured rays, masks and reconstructions as an NPZ")
    parser.add_argument("--device", default="cpu", help="PyTorch device such as cpu or cuda:0")
    parser.add_argument("--image-size", type=int, default=256, help="Reconstruction pixels per axis at fixed FOV")
    parser.add_argument("--methods", nargs="+", choices=("fbp", "ossart"), default=("fbp",))
    parser.add_argument("--filter", choices=("ramp", "shepp-logan", "cosine", "hamming", "hann"), default="ramp")
    parser.add_argument("--iterations", type=int, default=8, help="OS-SART outer iterations")
    parser.add_argument("--subsets", type=int, default=6, help="OS-SART ordered subsets")
    parser.add_argument(
        "--publisher-overlap", action="store_true", help="Use the exact MATLAB windows with shared exposures"
    )
    parser.add_argument(
        "--compact-detector", action="store_true", help="Treat detector modules as adjacent without physical gaps"
    )
    args = parser.parse_args()
    if args.image_size < 2 or args.iterations < 1 or not 1 <= args.subsets <= VIEWS // 2:
        parser.error("Require image size ≥ 2, positive iterations, and subsets between 1 and 180")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Reconstruction methods must be unique")
    try:
        device = torch.device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    try:
        channels, scan, flat = read_counts(args.input)
        report, arrays = validate(channels, scan, flat, args)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.save_arrays is not None:
        np.savez_compressed(args.save_arrays, **arrays)
    print(serialized)


if __name__ == "__main__":
    main()
