"""Validate direct spectral CT reconstruction on measured Zhou HAP projections.

Stage the HAP cache and slab standards with validate_walnut_hap.py. This
comparison shares its independently acquired PMMA/aluminum slab calibration,
detector pooling, nominal geometry and fixed image ROIs. Regularization is
selected on even acquisition positions only. Odd positions are untouched.
The dataset supplies nominal rod concentrations and lacks spatial rod labels,
independent dark frames, and independent scatter measurements.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tactomo.ct import FlatFieldCalibration

from validate_walnut_hap import (
    AIR_BINS, DATASET, IMAGE_SIZE, NOMINAL_MG_CM3, PIXEL_MM, PMMA_CONTROL, ROD_CENTERS, VIEWS,
    calibrated_scans, geometry, load_acquisition, prepare_detector, scanner, stage,
)


def support_mask(device):
    coordinate = torch.arange(IMAGE_SIZE, device=device) - (IMAGE_SIZE - 1) / 2
    return (coordinate[:, None].square() + coordinate[None, :].square()) <= (15.5 / PIXEL_MM) ** 2


def measure_projections(operator, image, observed, reference, valid, center):
    transmission = operator.simulate(image)[0, 0] / operator.air_scan()[0, 0]
    raw = transmission * reference

    def rmse(error, mask):
        return [float(e[m].square().mean().sqrt()) for e, m in zip(error, mask)]

    residual = transmission - observed / reference
    mask = valid & center
    return {
        "transmission_rmse_pp_in_object_band": [100 * value for value in rmse(residual, mask)],
        "raw_rmse_counts_in_object_band": rmse(raw - observed, mask),
        "transmission_rmse_pp_all_valid": [100 * value for value in rmse(residual, valid)],
        "counts_by_bin_in_object_band": mask.sum(dim=(-2, -1)).tolist(),
    }


def roi_metrics(image, rod_order):
    rows, columns = torch.meshgrid(*(torch.arange(IMAGE_SIZE, device=image.device) for _ in range(2)), indexing="ij")

    def summarize(center):
        mask = (rows - center[0]).square() + (columns - center[1]).square() <= 8**2
        pmma, hap = image[0, :, mask]
        return {
            "center_row_column": list(center),
            "pmma_equivalent_mean": float(pmma.mean()),
            "hap_mean_mg_cm3": 1000 * float(hap.mean()),
            "hap_spatial_std_mg_cm3": 1000 * float(hap.std(unbiased=False)),
        }

    rods = [summarize(center) for center in rod_order]
    for rod, nominal in zip(rods, NOMINAL_MG_CM3):
        rod["rank_proxy_nominal_mg_cm3"] = int(nominal)
        rod["rank_proxy_bias_mg_cm3"] = rod["hap_mean_mg_cm3"] - nominal
    return {
        "rods": rods,
        "rank_proxy_mean_absolute_bias_mg_cm3": float(np.mean([abs(r["rank_proxy_bias_mg_cm3"]) for r in rods])),
        "pmma_holder_control": summarize(PMMA_CONTROL),
    }


def validate(cache, slab_source, device, iterations, smoothness, ray_iterations):
    info, raw, flat, bad = load_acquisition(cache)
    counts, air, valid, drift, native_fraction = prepare_detector(raw, flat, bad)
    energies, attenuation, spectral_fits = calibrated_scans(cache, slab_source)
    views, detectors = counts.shape[1:]
    indices = {
        "pilot": np.arange(0, views, 4), "tune": np.arange(2, views, 4),
        "fit": np.arange(0, views, 2), "heldout": np.arange(1, views, 2),
    }
    acquisitions = {name: geometry(info, select, detectors) for name, select in indices.items()}
    model_name = "effective_polychromatic"
    operators = {
        name: scanner(acquisition, energies, attenuation, spectral_fits[model_name], device)
        for name, (acquisition, _) in acquisitions.items()
    }
    mono_fit = scanner(acquisitions["fit"][0], energies, attenuation, spectral_fits["monoenergy"], device)
    mono_test = scanner(acquisitions["heldout"][0], energies, attenuation, spectral_fits["monoenergy"], device)
    data = {
        name: tuple(torch.as_tensor(values[:, idx].copy(), device=device, dtype=dtype)
                    for values, dtype in ((counts, torch.float32), (air, torch.float32), (valid, torch.bool)))
        for name, idx in indices.items()
    }
    geo = acquisitions["fit"][0]
    column = torch.arange(detectors, device=device)
    u = (column - (detectors - 1) / 2) * geo.detector_spacing + geo.detector_offset
    monitor = (column < AIR_BINS) | (column >= detectors - AIR_BINS)
    center = (u.abs() < 65.0) & ~monitor
    support = support_mask(device)

    def clip(image):
        return image.clamp_min(0) * support

    def raywise(operator, partition):
        observed, reference, _ = data[partition]
        return clip(operator.reconstruct_materials(
            observed[None, None], calibration=FlatFieldCalibration(flat=reference[None]), iterations=ray_iterations,
        ))

    def direct(partition, initial, regularization):
        observed, reference, usable = data[partition]
        return clip(operators[partition].reconstruct_materials_joint(
            observed[None, None], initial=initial, calibration=FlatFieldCalibration(flat=reference[None]),
            weights=(usable & ~monitor)[None, None], smoothness=regularization, iterations=iterations,
        ))

    started = perf_counter()
    pilot = raywise(operators["pilot"], "pilot")
    candidates = []
    if len(smoothness) > 1:
        for regularization in smoothness:
            fitted = direct("pilot", pilot, regularization)
            metrics = measure_projections(operators["tune"], fitted, *data["tune"], center)
            score = float(np.mean(np.square(metrics["transmission_rmse_pp_in_object_band"])))
            candidates.append({"smoothness": regularization, "selection_score_mse_pp2": score, **metrics})
    selected = min(candidates, key=lambda item: item["selection_score_mse_pp2"])["smoothness"] if candidates else smoothness[0]
    effective = raywise(operators["fit"], "fit")
    mono = raywise(mono_fit, "fit")
    joint = direct("fit", effective, selected)
    pilot_rods = roi_metrics(pilot, ROD_CENTERS)["rods"]
    rod_order = [value["center_row_column"] for value in sorted(pilot_rods, key=lambda value: value["hap_mean_mg_cm3"])]

    results = {}
    images = {"mono_raywise": mono, "effective_raywise": effective, "effective_joint": joint}
    for name, image in images.items():
        train_operator = mono_fit if name == "mono_raywise" else operators["fit"]
        test_operator = mono_test if name == "mono_raywise" else operators["heldout"]
        results[name] = {
            "fit": measure_projections(train_operator, image, *data["fit"], center),
            "heldout": measure_projections(test_operator, image, *data["heldout"], center),
            **roi_metrics(image, rod_order),
        }
    report = {
        "source": DATASET,
        "device": str(device),
        "selected_source_view_numbers_one_based": {name: VIEWS[part].tolist() for name, part in indices.items()},
        "encoder_max_absolute_angle_error_deg": {name: error for name, (_, error) in acquisitions.items()},
        "raywise_iterations": ray_iterations,
        "joint_iterations": iterations,
        "joint_smoothness_candidates": list(smoothness),
        "selected_joint_smoothness": selected,
        "regularization_tuning": candidates,
        "projection_geometry": {k: float(info[k]) for k in ("SID", "SDD", "fDetU", "fDetV", "U0", "V0")},
        "geometry_image_size": IMAGE_SIZE,
        "pixel_mm": PIXEL_MM,
        "usable_native_cells_fraction": native_fraction,
        "per_angle_air_drift_median": np.median(drift, axis=1).tolist(),
        "outboard_air_monitor_bins_per_side": AIR_BINS,
        "reference_policy": (
            "The published air flat is adjusted per angle from the outboard air monitor. "
            "Joint fitting and the primary object-band scores exclude the monitor pixels."
        ),
        "joint_objective": "Equal flat-normalized residual weights on measured non-monitor bins",
        "region_policy": "Every reconstructed map is clipped to nonnegative values and to a fixed 15.5 mm disk before scoring",
        "rod_reference": "ROI concentrations follow the pilot reconstruction's apparent HAP ranking, fixed across methods. Published nominal concentrations have no spatial labels.",
        "methods": results,
        "reconstruction_and_evaluation_seconds": perf_counter() - started,
    }
    return report, {name: image.cpu().numpy()[0] for name, image in images.items()}


def write_figure(path, images):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.5, 6.5), layout="constrained")
    axes = figure.subplots(2, 3)
    titles = ("Monoenergy raywise + FBP", "Polychromatic raywise + FBP", "Polychromatic joint")
    extent = IMAGE_SIZE * PIXEL_MM / 2
    for col, ((_, image), title) in enumerate(zip(images.items(), titles)):
        axes[0, col].set_title(title)
        for row, (scale, high) in enumerate(((1, 1.4), (1000, 220))):
            view = axes[row, col].imshow(scale * image[row], extent=(-extent, extent, -extent, extent),
                                         cmap="magma", vmin=0, vmax=high)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 2:
                figure.colorbar(view, ax=axes[row], label="PMMA equivalent" if row == 0 else "HAP (mg/cm³)")
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Extracted HAP cache from validate_walnut_hap.py")
    parser.add_argument("--slab-source", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--phantom-archive", type=Path)
    parser.add_argument("--table-archive", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--ray-iterations", type=int, default=12)
    parser.add_argument("--smoothness", type=float, nargs="+", default=(0.0, 1e-5, 1e-4))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if min(args.iterations, args.ray_iterations, args.torch_threads) < 1:
        parser.error("Iterations and threads must be positive.")
    if any(not math.isfinite(value) or value < 0 for value in args.smoothness):
        parser.error("Smoothness candidates must be finite and nonnegative.")
    torch.set_num_threads(args.torch_threads)
    if args.download or args.phantom_archive or args.table_archive:
        stage(args.cache, args.phantom_archive, args.table_archive)
    report, images = validate(args.cache, args.slab_source, torch.device(args.device),
                              args.iterations, args.smoothness, args.ray_iterations)
    if args.figure:
        write_figure(args.figure, images)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
