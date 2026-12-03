#!/usr/bin/env python3
"""Validate calibrated raw counts against the separate Zhou PCCT water phantom.

Stage a small subset of the public ZIPs with --download. Local ZIPs can also
be supplied. The optional --slab-source accepts the extracted PMMA/Al standards
from validate_walnut_transmission.py. Dependencies: scipy and h5py. Matplotlib
is needed only for --figure.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares, minimize_scalar
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FBPConfig, FanBeamGeometry, FlatFieldCalibration, PhotonCountingDetector, SpectralCT, XRaySpectrum,
)
from validate_walnut_hap import (
    ACTIVE_ROWS, DETECTOR_BIN, ROWS, TABLE_ARCHIVE, TABLE_BYTES, TRIM, prepare_detector, stage_archive,
)
from validate_walnut_transmission import (
    ARCHIVE, ARCHIVE_BYTES, BEAM_CENTER_ROW_COLUMN, DATASET, PROJECTION_SHAPE, SLABS,
    fit_weights, material_table, read_slab,
)


PAPER = "https://doi.org/10.1038/s41597-025-06246-4"
WATER_DIRECTORY = "CalibrationPhantomData/Water_Phantom"
VIEWS = np.arange(1, 1441, 45)
WATER_DENSITY_G_CM3 = 1.0
SPECTRUM_KNOTS_MM = np.arange(-85.0, 86.0, 17.0)
SLAB_SOURCE_DETECTOR_MM = 324.5356
CENTRAL_ROWS = np.array(ACTIVE_ROWS) + ROWS.start
RECON_PIXEL_MM = 0.27
DENSITY_ROI_RADIUS_MM = 20.0


def stage(cache, phantom_archive, table_archive):
    cache.mkdir(parents=True, exist_ok=True)
    phantom = {}
    for label in ("High", "Total"):
        directory = f"{WATER_DIRECTORY}/{label}"
        phantom[f"{directory}/AcqPara.mat"] = f"{label}_AcqPara.mat"
        for view in VIEWS:
            stem = f"proj_{view:05d}"
            phantom[f"{directory}/{stem}.raw"] = f"{label}_{stem}.npy"
    table_entries = (
        "air_table_high.raw", "air_table_total.raw", "badchannelIndexAll.data", "H2O_massAttenuationCoeff.mat",
    )
    stage_archive(cache, ARCHIVE, ARCHIVE_BYTES, phantom, phantom_archive)
    stage_archive(cache, TABLE_ARCHIVE, TABLE_BYTES, {f"CalibrationTable/{name}": name for name in table_entries}, table_archive)


def load_water(cache):
    metadata = [
        loadmat(cache / f"{label}_AcqPara.mat", simplify_cells=True)["AcqPara"] for label in ("High", "Total")
    ]
    geometry_fields = ("SID", "SDD", "fDetU", "fDetV", "U0", "V0", "InpRot", "objViewAngle")
    if any(not np.array_equal(metadata[0][key], metadata[1][key]) for key in geometry_fields):
        raise ValueError("The registered threshold streams must share detector geometry and encoder angles")
    raw = np.stack([
        np.stack([np.load(cache / f"{label}_proj_{view:05d}.npy", allow_pickle=False) for view in VIEWS])
        for label in ("High", "Total")
    ]).astype(np.int32)[..., ACTIVE_ROWS, :]
    flat = np.stack([
        np.fromfile(cache / f"air_table_{label}.raw", "<u2").reshape(PROJECTION_SHAPE)[CENTRAL_ROWS]
        for label in ("high", "total")
    ]).astype(np.int32)
    bad = np.zeros(np.prod(PROJECTION_SHAPE), dtype=bool)
    bad[np.fromfile(cache / "badchannelIndexAll.data", "<f4").astype(int) - 1] = True
    return metadata[0], raw, flat, bad.reshape(PROJECTION_SHAPE)[CENTRAL_ROWS]


def slab_calibration(source, detector_coordinates):
    with ThreadPoolExecutor(max_workers=4) as workers:
        roi = (CENTRAL_ROWS, slice(None))
        slab = np.stack(list(workers.map(lambda row: read_slab(row, source, roi), SLABS)))
    paths = torch.tensor([row[:2] for row in SLABS], dtype=torch.float64)
    energies = torch.arange(15.0, 81.0, dtype=torch.float64)
    attenuation = material_table(energies.numpy())
    raw_valid = ((slab > 5) & (slab < 4090)).all(axis=1)
    training_pixels = raw_valid[:7].all(axis=0)
    beam_axis_column = BEAM_CENTER_ROW_COLUMN[1]
    slab_positions = (np.arange(PROJECTION_SHAPE[-1]) - beam_axis_column) * 0.1

    def fit_at(center, half_width):
        select = training_pixels & (np.abs(slab_positions - center) <= half_width)[None]
        if not select.any():
            raise ValueError(f"No unsaturated PMMA/Al standard pixels near u={center:.1f} mm")
        air = slab[0][:, select].mean(axis=-1)
        values = torch.from_numpy(slab[:7, :2][:, :, select].mean(axis=-1))
        transmissions = values / torch.from_numpy(air[:2])
        secant = np.hypot(1, center / SLAB_SOURCE_DETECTOR_MM)
        angular_paths = paths * secant
        weights = fit_weights(
            energies, angular_paths[1:7], attenuation, transmissions[1:7], "effective_polychromatic",
        )
        holdout = []
        for view_counts, valid_pixels in zip(slab[7:], raw_valid[7:]):
            use = select & valid_pixels
            if not use.any():
                raise ValueError("A held-out mixture has no usable pixels in its slab calibration patch")
            holdout.append(view_counts[:2, use].mean(axis=-1) / slab[0][:2, use].mean(axis=-1))
        expected = torch.exp(-(angular_paths[7:] @ attenuation))
        return weights, expected.numpy(), np.stack(holdout)

    central, _, _ = fit_at(0.0, 1.65)
    local = [fit_at(center, 3.0) for center in SPECTRUM_KNOTS_MM]
    weights, designs, heldout = (np.stack(component) for component in zip(*local))
    profile = np.stack([
        np.stack([np.interp(detector_coordinates, SPECTRUM_KNOTS_MM, weights[:, band, energy])
                  for energy in range(energies.numel())], axis=-1)
        for band in range(2)
    ])
    profile_fit = np.einsum("kme,kbe->kmb", designs, weights)
    central_fit = designs @ central.numpy().T
    rmse = lambda expected: (100 * np.sqrt(np.mean((expected - heldout) ** 2, axis=(0, 1)))).tolist()
    return energies, attenuation[0].numpy(), central, profile, {
        "central_mean_energy_kev_low_high": (central @ energies).tolist(),
        "u_mm": SPECTRUM_KNOTS_MM.tolist(),
        "position_mean_energy_kev_low_high": (weights @ energies.numpy()).tolist(),
        "heldout_mixture_rmse_pp_low_high": {"shared": rmse(central_fit), "spatial": rmse(profile_fit)},
    }


def ray_distance(center, angles, coordinates, info):
    radial = np.cos(angles) * center[0] + np.sin(angles) * center[1]
    tangent = -np.sin(angles) * center[0] + np.cos(angles) * center[1]
    sid, sdd = info["SID"], info["SDD"]
    return ((radial[:, None] - sid) * coordinates + tangent[:, None] * sdd) / np.hypot(sdd, coordinates)


def fit_silhouette(high_transmission, angles, coordinates, info):
    cutoff = 0.93
    edges = []
    for row in high_transmission:
        hit = row < cutoff
        sustained = hit & (np.r_[False, hit[:-1]] | np.r_[hit[1:], False])
        indices = np.flatnonzero(sustained)
        if indices.size < 2 or indices[0] == 0 or indices[-1] == coordinates.size - 1:
            raise ValueError("Cannot identify both vessel edges in a training high-band view")
        crossings = []
        for inner, outer in ((indices[0], indices[0] - 1), (indices[-1], indices[-1] + 1)):
            fraction = (cutoff - row[inner]) / (row[outer] - row[inner])
            crossings.append(coordinates[inner] + fraction * (coordinates[outer] - coordinates[inner]))
        edges.append(crossings)

    def residual(parameters):
        distance = ray_distance(parameters[:2], angles, np.asarray(edges), info)
        return (distance * [1, -1] - parameters[2]).ravel()

    initial_radius = 0.5 * np.mean(np.diff(edges, axis=1)) * info["SID"] / info["SDD"]
    fit = least_squares(residual, (0.0, 0.0, initial_radius), loss="soft_l1", f_scale=0.1)
    if not fit.success or fit.x[2] <= 0:
        raise ValueError("Failed to fit the effective water-phantom silhouette")
    return fit.x, float(np.sqrt(np.mean(fit.fun**2)))


def cylinder_prediction(distance, radius, water, pmma, weights, wall):
    outer_chord = 2 * np.sqrt(np.maximum(radius**2 - distance**2, 0))
    water_chord = 2 * np.sqrt(np.maximum((radius - wall)**2 - distance**2, 0))
    wall_chord = outer_chord - water_chord
    spectral_transmission = np.exp(
        -water_chord[..., None] * (WATER_DENSITY_G_CM3 * water) - wall_chord[..., None] * pmma
    )
    return np.einsum("aue,kue->kau", spectral_transmission, weights)


def reconstruct_density(counts, air, angles, position, info, energies, central, water, device):
    # The symmetric central ROI is well inside the cylinder across the
    # approximate fan geometry, independently of its estimated pose.
    side = 256
    angle_step = 2 * np.pi / len(angles)
    angle_start = float(np.mean(np.unwrap(angles) - np.arange(len(angles)) * angle_step))
    acquisition = FanBeamGeometry(
        image_size=side, n_angles=len(angles), n_detectors=len(position), source_distance=info["SID"],
        detector_distance=info["SDD"] - info["SID"], detector_spacing=DETECTOR_BIN * info["fDetU"],
        detector_offset=float(position.mean()), pixel_size=RECON_PIXEL_MM,
        angle_range=(angle_start, angle_start + 2 * np.pi),
    )
    flux = central.sum(dim=0)
    efficiency = central / torch.where(flux > 0, flux, 1)
    scanner = SpectralCT(
        acquisition, spectrum=XRaySpectrum(energy_kev=energies, photons=flux[None]),
        attenuation_mm_inv=water[None], detector=PhotonCountingDetector(response=efficiency),
        reconstruction=FBPConfig(filter_type="hann"), execution=ExecutionConfig(device=device),
    )
    reconstructed = scanner.reconstruct_materials(
        torch.from_numpy(counts[None, None].astype(np.float32)),
        calibration=FlatFieldCalibration(flat=air[None]), iterations=20,
    )[0, 0].cpu().numpy()
    grid = (np.arange(side) - (side - 1) / 2) * RECON_PIXEL_MM
    roi = reconstructed[np.hypot(grid[:, None], grid[None, :]) < DENSITY_ROI_RADIUS_MM]
    return {
        "mean_g_cm3": float(roi.mean()), "spatial_sd_g_cm3": float(roi.std()), "roi_radius_mm": DENSITY_ROI_RADIUS_MM,
    }, reconstructed


@torch.inference_mode()
def validate(cache, slab_source, device):
    info, raw, flat, bad = load_water(cache)
    counts, air, valid, drift, valid_native = prepare_detector(raw, flat, bad)
    transmission = counts / air
    det_centers = np.arange(PROJECTION_SHAPE[-1])[TRIM].reshape(-1, DETECTOR_BIN).mean(axis=-1)
    positions = (det_centers - (info["U0"] - 1)) * info["fDetU"]
    energies, pmma, central, spatial, slab_results = slab_calibration(slab_source, positions)
    with h5py.File(cache / "H2O_massAttenuationCoeff.mat") as table:
        water = table["H2O_massAttenuationCoeff"][:].reshape(-1)[14:80] / 10  # cm²/g to mm⁻¹ at 1 g/cm³.

    idx = np.arange(len(VIEWS))
    train, test = idx[::2], idx[1::2]
    angles = info["objViewAngle"][VIEWS - 1]
    vessel, edge_rmse = fit_silhouette(transmission[1, train], angles[train], positions, info)
    radius = vessel[2]
    distance = ray_distance(vessel[:2], angles, positions, info)
    support = np.abs(distance) < radius - 0.5
    edge = support & (np.abs(distance) > radius - 4)
    valid = valid.all(axis=0)

    def assess(predicted, views, region):
        use = (region & valid)[views]
        difference = (predicted - transmission)[:, views]
        raw_difference = difference * air[:, views]
        return {
            "transmission_rmse_pp_low_high": (100 * np.sqrt(np.mean(difference[:, use] ** 2, axis=-1))).tolist(),
            "raw_rmse_summed_counts_low_high": np.sqrt(np.mean(raw_difference[:, use] ** 2, axis=-1)).tolist(),
            "measured_rays_per_band": int(use.sum()),
        }

    methods = {}
    arrays = {"detector_u_mm": positions, "transmission": transmission, "train": train, "heldout": test}
    for name, weights in (("shared", central.numpy()[:, None, :]), ("spatial", spatial)):
        pure = cylinder_prediction(distance, radius, water, pmma, weights, 0.0)

        def edge_score(thickness):
            predicted = cylinder_prediction(distance, radius, water, pmma, weights, thickness)
            error = (predicted - transmission)[:, train][:, (edge & valid)[train]]
            return np.mean(error**2)

        wall = float(minimize_scalar(edge_score, bounds=(0, 3), method="bounded").x)
        walled = cylinder_prediction(distance, radius, water, pmma, weights, wall)
        methods[name] = {
            "pure_water": {"train": assess(pure, train, support), "heldout": assess(pure, test, support)},
            "pmma_wall_sensitivity": {
                "effective_wall_thickness_mm": wall,
                "train": assess(walled, train, support), "heldout": assess(walled, test, support),
            },
        }
        arrays[f"{name}_predicted"] = pure
        arrays[f"{name}_wall_predicted"] = walled
    image_metrics, arrays["density_g_cm3"] = reconstruct_density(
        counts[:, train], air[:, train], angles[train], positions, info, energies, central, water, device,
    )
    return {
        "dataset": DATASET, "paper": PAPER,
        "measurement": "raw High and Total, exclusive Low = Total - High, pooled 5 rows x 4 columns",
        "calibration": "detected spectra from separate PMMA/Al slab standards, measured flat with outboard drift",
        "physical_reference": "pure water, nominal 1 g/cm³, published mass attenuation coefficients",
        "scope": "no independent diameter, wall material, dark offset, absorbed flux, or scatter reference",
        "view_numbers_one_based": VIEWS.tolist(),
        "train": VIEWS[train].tolist(), "heldout": VIEWS[test].tolist(),
        "native_measured_cell_fraction": valid_native,
        "air_drift_median_low_high": np.median(drift, axis=1).tolist(),
        "effective_geometry_fit": {
            "center_mm": vessel[:2].tolist(), "radius_mm": float(radius),
            "training_silhouette_rmse_mm": edge_rmse, "high_transmission_silhouette_cutoff": 0.93,
        },
        "slab_spectra": slab_results, "models": methods, "training_fbp_shared_spectrum": image_metrics,
    }, arrays


def save_figure(path, result, arrays):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    figure = Figure(figsize=(12, 4.0), layout="constrained")
    low, high, image_axis = figure.subplots(1, 3, gridspec_kw={"width_ratios": (1, 1, 1.14)})
    view_index = int(arrays["heldout"][0])
    coordinates = arrays["detector_u_mm"]
    for band, (label, axis) in enumerate((("Low window", low), ("High window", high))):
        for key, title, color, style in (
            ("transmission", "Measured", "#20252B", "-"),
            ("shared_predicted", "Shared spectrum", "#B75832", "-"),
            ("spatial_predicted", "Spatial spectra", "#2C6E99", "--"),
        ):
            axis.plot(coordinates, arrays[key][band, view_index], linestyle=style, color=color, linewidth=1.3, label=title)
        axis.set(title=label, xlabel="Detector u (mm)", ylabel="Transmission", ylim=(0, 1.06))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.18)
    low.legend(frameon=False, loc="upper center", fontsize=8)
    density = arrays["density_g_cm3"]
    extent = density.shape[0] * RECON_PIXEL_MM / 2
    image = image_axis.imshow(density, cmap="viridis", vmin=0, vmax=1.3, extent=(-extent, extent, -extent, extent))
    image_axis.add_patch(Circle((0, 0), DENSITY_ROI_RADIUS_MM, fill=False, color="white", linewidth=0.9, linestyle=":"))
    image_axis.set(title="Hann FBP, 16 training views", xlabel="x (mm)", ylabel="y (mm)")
    figure.colorbar(image, ax=image_axis, shrink=0.82, label="Apparent density (g/cm³)")
    figure.suptitle(f"Zhou PCCT water phantom | measured holdout view {result['heldout'][0]}", fontsize=13)
    figure.savefig(path, dpi=175, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true", help="Stage selected public ZIP member byte ranges")
    parser.add_argument("--phantom-archive", type=Path)
    parser.add_argument("--table-archive", type=Path)
    parser.add_argument("--slab-source", type=Path)
    parser.add_argument("--device", default="cpu", help="Device for the material reconstruction")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-arrays", type=Path)
    parser.add_argument("--figure", type=Path, help="Save measured profiles and reconstructed water density")
    args = parser.parse_args()
    if args.download or args.phantom_archive or args.table_archive:
        stage(args.cache, args.phantom_archive, args.table_archive)
    result, arrays = validate(args.cache, args.slab_source or args.phantom_archive, args.device)
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    if args.save_arrays:
        np.savez_compressed(args.save_arrays, **arrays)
    if args.figure:
        save_figure(args.figure, result, arrays)


if __name__ == "__main__":
    main()
