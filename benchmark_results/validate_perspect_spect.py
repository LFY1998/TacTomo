"""Compare TacTomo SPECT to the PERSPECT/GATE ideal-collimator Jaszczak scan.

    python benchmark_results/validate_perspect_spect.py --dataset /path/to/PERSPECT

Supply a local upstream checkout; this benchmark does not distribute the data.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.spect import ParallelHoleGeometry, ParallelHoleSPECT


COMMIT = "29e64364f3c6aa8ad85e41d56de50a34024843a5"
ENTRY = Path("docs/database2D/entries/07_JSIC")
SHA256 = {
    "JSICg.mac": "2e991ea701724efd9330785def371916cbdb920a0832fc93985894aba1f21b69",
    "JSIC_182x128.sin": "38653addd50d763fe311318865bfc29ba4b3ad2ba0353c0f65f110e35d1f76f0",
}
DATABASE = "https://leontiou.github.io/PERSPECT/database2D/"
WATER = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html"


def upstream_file(root, name):
    contents = (root / ENTRY / name).read_bytes()
    if hashlib.sha256(contents).hexdigest() != SHA256[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}; use the PERSPECT files from commit {COMMIT}.")
    return contents


def macro_arguments(macro, command, units):
    arguments = macro[command]
    if arguments[-1] != units:
        raise ValueError(f"Expected {command} in {units}, received {arguments}.")
    return tuple(float(value) for value in arguments[:-1])


def inputs(root):
    macro = {}
    for line in upstream_file(root, "JSICg.mac").decode().splitlines():
        parts = line.partition("#")[0].split()
        if parts:
            macro[parts[0]] = parts[1:]
    pattern = re.compile(r"/gate/source/(Src\d+a)/setActivity")
    names = sorted(match[1] for key in macro if (match := pattern.fullmatch(key)))
    disks = []
    for name in names:
        source = f"/gate/source/{name}"
        (activity,) = macro_arguments(macro, f"{source}/setActivity", "Bq")
        (radius,) = macro_arguments(macro, f"{source}/gps/pos/radius", "mm")
        x, y, _ = macro_arguments(macro, f"{source}/gps/pos/centre", "mm")
        disks.append((x, y, radius, activity))
    x, y, _ = macro_arguments(macro, "/gate/ColdR/placement/setTranslation", "mm")
    (radius,) = macro_arguments(macro, "/gate/ColdR/geometry/setRmax", "mm")
    cold = (x, y, radius)
    (energy,) = macro_arguments(macro, "/gate/source/Src0a/gps/energy", "keV")
    _, detector_y, _ = macro_arguments(macro, "/gate/Det/placement/setTranslation", "mm")
    _, crystal_y, _ = macro_arguments(macro, "/gate/Abs/placement/setTranslation", "mm")
    (crystal_thickness,) = macro_arguments(macro, "/gate/Abs/geometry/setYLength", "mm")
    orbit = abs(detector_y + crystal_y) - crystal_thickness / 2
    measured = np.loadtxt(io.BytesIO(upstream_file(root, "JSIC_182x128.sin")))
    if measured.shape != (128, 182) or measured.sum() != 147_605_293:
        raise ValueError("Unexpected JSIC sinogram dimensions or total counts.")
    return disks, cold, energy, orbit, measured


def phantom(disks, cold, spacing, image_size):
    coordinates = (np.arange(image_size) + 0.5 - image_size / 2) * spacing
    x, y = coordinates[None, :], coordinates[:, None]
    # Fractional areas keep the small sources reproducible when pixel boundaries cross disks.
    offsets = ((np.arange(12) + 0.5) / 12 - 0.5) * spacing

    def area_fraction(cx, cy, radius):
        dx = x - cx + offsets[:, None, None, None]
        dy = y - cy + offsets[None, :, None, None]
        return (dx**2 + dy**2 <= radius**2).mean(axis=(0, 1))

    water = area_fraction(*disks[0][:3])
    cold_fraction = area_fraction(*cold)
    background_fraction = np.maximum(water - cold_fraction, 0)
    activity = disks[0][3] * background_fraction / background_fraction.sum()
    for cx, cy, radius, intensity in disks[1:]:
        weights = area_fraction(cx, cy, radius)
        activity += intensity * weights / weights.sum()
    return activity, water, (x, y)


def analytic_primary(disks, cold, mu, angles, centers, spacing):
    """Integrate homogeneous disks along exact chords before bin averaging."""
    axis_x, axis_y = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    samples = 64
    offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * spacing
    u = centers[None, :, None] + offsets
    container_radius = disks[0][2]
    water_exit = np.sqrt(np.maximum(container_radius**2 - u**2, 0))
    background_density = disks[0][3] / (np.pi * (container_radius**2 - cold[2] ** 2))
    sources = [(*disks[0][:3], background_density), (*cold, -background_density)]
    sources.extend((x, y, r, activity / (np.pi * r**2)) for x, y, r, activity in disks[1:])
    rays = np.zeros((len(angles), len(centers), samples))
    for x, y, r, density in sources:
        center_u = -axis_y * x + axis_x * y
        center_t = axis_x * x + axis_y * y
        half_chord = np.sqrt(np.maximum(r**2 - (u - center_u) ** 2, 0))
        path = 2 * half_chord
        if mu:
            exit_to_water_edge = np.maximum(water_exit - (center_t + half_chord), 0)
            path = -np.expm1(-mu * path) / mu * np.exp(-mu * exit_to_water_edge)
        rays += density * path
    return rays.mean(axis=-1) * spacing


def relative_l2(prediction, reference):
    return float(100 * np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def fit_gain(prediction, observed):
    """Least-squares scalar gain with a fixed pedestal already removed."""
    return float(np.sum(prediction * observed) / np.sum(prediction**2))


def layout_fit(prediction, observed, train, core):
    # The .sin text omits poses. Fit only discrete serialization choices and
    # a scalar gain on the declared training rows. Both heads enter training.
    indices = np.arange(len(observed))
    families = {
        "angle_sorted": indices,
        "paired_heads": indices // 2 + (indices % 2) * (len(indices) // 2),
    }
    target = observed[train][:, core]
    best = math.inf
    for layout, rows in families.items():
        for direction in (1, -1):
            for shift in indices:
                order = (direction * rows + shift) % len(rows)
                for flip, oriented in ((False, prediction), (True, prediction[:, ::-1])):
                    selected = oriented[order[train]][:, core]
                    gain = fit_gain(selected, target)
                    error = relative_l2(gain * selected, target)
                    if error < best:
                        best = error
                        result = (order, flip, layout, direction, int(shift), error)
    return result


def roi_statistics(image, truth, coordinates, disks, cold):
    x, y = coordinates
    background = x**2 + y**2 < (0.85 * disks[0][2]) ** 2
    for cx, cy, radius, *_ in [*disks[1:], cold]:
        background &= (x - cx) ** 2 + (y - cy) ** 2 >= (radius + 3) ** 2
    centers = {"cold": cold, "largest_hot": disks[-1][:3]}
    statistics = {"background_mean_photons_per_s_per_pixel": float(image[background].mean())}
    for name, (cx, cy, radius) in centers.items():
        roi = (x - cx) ** 2 + (y - cy) ** 2 < (0.6 * radius) ** 2
        statistics[f"{name}_to_background_ratio"] = float(image[roi].mean() / image[background].mean())
    statistics["image_relative_l2_pct"] = relative_l2(image, truth)
    return statistics


@torch.no_grad()
def validate(dataset, device, iterations):
    disks, cold, energy, orbit, observed = inputs(dataset)
    views, detector_bins = observed.shape
    image_size = 128
    spacing = 2 * disks[0][2] / image_size
    angles = np.arange(views) * (2 * np.pi / views)
    geometry = ParallelHoleGeometry(
        (image_size, image_size), detector_bins, spacing, angles,
        pixel_spacing=(spacing, spacing), rays_per_bin=3, orbit_radius_mm=orbit,
    )
    truth, water, coordinates = phantom(disks, cold, spacing, image_size)
    truth_tensor = torch.as_tensor(truth, dtype=torch.float32, device=device)
    centers = (np.arange(detector_bins) + 0.5 - detector_bins / 2) * spacing
    core = np.abs(centers) < 95
    outside = np.abs(centers) > 110
    train = np.arange(views) % 5 == 0
    pedestal = float(observed[train][:, outside].mean())
    # NIST totals in cm²/g at 150 and 200 keV, with unit water density, converted to mm⁻¹.
    water_mu = float(np.exp(np.interp(np.log(energy), np.log([150, 200]), np.log([0.1505, 0.137]))) / 10)
    metrics = {}
    for model, mu in (("water", water_mu), ("no_attenuation", 0.0)):
        scanner = ParallelHoleSPECT(
            geometry, layout="HW", attenuation=mu * water if mu else None, execution=ExecutionConfig(device=device),
        )
        prediction = scanner.simulate(truth_tensor).cpu().numpy().astype(np.float64)
        analytic = analytic_primary(disks, cold, mu, angles, centers, spacing)
        if model == "water":
            order, flip, layout, direction, shift, fit_error = layout_fit(prediction, observed - pedestal, train, core)
        replay = (prediction[:, ::-1] if flip else prediction)[order]
        gain = fit_gain(replay[train][:, core], observed[train][:, core] - pedestal)
        calibrated = gain * replay + pedestal
        model_metrics = {
            "gain": gain,
            "raster_projection_vs_analytic_primary_relative_l2_pct": relative_l2(prediction, analytic),
            "heldout_all_bins_relative_l2_pct": relative_l2(calibrated[~train], observed[~train]),
            "heldout_abs_u_lt_95mm_relative_l2_pct": relative_l2(calibrated[~train][:, core], observed[~train][:, core]),
        }
        native_observed = observed[np.argsort(order)]
        if flip:
            native_observed = native_observed[:, ::-1]
        counts = torch.as_tensor(native_observed.copy() / gain, dtype=torch.float32, device=device)
        initial = torch.as_tensor((water > 0).astype(np.float32), device=device)
        reconstruction = scanner.reconstruct(counts, iterations=iterations, initial=initial, background=pedestal / gain)
        model_metrics["mlem_all_views"] = roi_statistics(reconstruction.cpu().numpy(), truth, coordinates, disks, cold)
        metrics[model] = model_metrics
        del scanner
    return {
        "dataset": "PERSPECT 07_JSIC, GATE ideal-collimator Jaszczak phantom",
        "source_commit": COMMIT,
        "source_database": DATABASE,
        "source_data_license": "No explicit license in the pinned upstream repository; local inputs only.",
        "water_attenuation_source": WATER,
        "device": str(device),
        "energy_kev": energy,
        "orbit_radius_mm": orbit,
        "water_attenuation_mm_inv": water_mu,
        "detector_spacing_mm_inferred_from_phantom_grid": spacing,
        "sinogram_shape": [views, detector_bins],
        "sinogram_count": int(observed.sum()),
        "nominal_first_view_angle_deg_from_macro": -90.0,
        "training_zero_based_rows": np.flatnonzero(train).tolist(),
        "heldout_view_count": int((~train).sum()),
        "angle_layout_fit": {"family": layout, "direction": direction, "shift_bins": shift,
                             "reverse_detector_bins": flip, "training_relative_l2_pct": fit_error},
        "uniform_pedestal_counts_per_bin_fit_outside_110mm": pedestal,
        "heldout_counts_outside_110mm_pct": float(100 * observed[~train][:, outside].sum() / observed[~train].sum()),
        "mlem_iterations": iterations,
        "scope": "Simulated transport. Uses a primary-only model plus a uniform fitted pedestal. "
                 "The GATE singles include scatter and NaI interactions. ML-EM uses all views.",
        "macro_activity_truth": roi_statistics(truth, truth, coordinates, disks, cold),
        "models": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local PERSPECT checkout root.")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda:0.")
    parser.add_argument("--iterations", type=int, default=20, help="ML-EM iterations for each reconstruction.")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report.")
    args = parser.parse_args()
    result = json.dumps(validate(args.dataset, torch.device(args.device), args.iterations), indent=2)
    if args.output is not None:
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
