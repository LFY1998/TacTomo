"""Compare fan CT water corrections with the same spatial flat-field data."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    BowtieFilter, CTSimulator, FanBeamGeometry, FlatFieldCalibration,
    PhotonCountingDetector, SpectralCT, XRayFilter, XRaySpectrum,
)


ENERGY_KEV = (20, 30, 40, 50, 60, 80, 100)
# NIST total mass coefficients in cm²/g at the energy nodes above.
WATER_MASS_ATTENUATION = (0.8096, 0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707)
ALUMINUM_MASS_ATTENUATION = (3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704)
PHOTONS = (3_000, 24_000, 29_000, 21_000, 13_000, 7_000, 3_000)
FILTER_ANGLES_DEG = (-22.0, -16.0, -9.0, 0.0, 8.0, 16.0, 22.0)
FILTER_PATHS_MM = (38.0, 27.0, 12.0, 3.0, 10.0, 23.0, 38.0)


def _disk(geometry, radius, subpixels=8):
    height, width = geometry.img_size_2d
    x = (np.arange(width) - (width - 1) / 2) * geometry.pixel_size
    y = (np.arange(height) - (height - 1) / 2) * geometry.pixel_size
    offsets = ((np.arange(subpixels) + 0.5) / subpixels - 0.5) * geometry.pixel_size
    fractions = np.zeros((height, width), dtype=np.float32)
    for dx in offsets:
        for dy in offsets:
            fractions += (x[None, :] + dx)**2 + (y[:, None] + dy)**2 <= radius**2
    return fractions / subpixels**2, np.hypot(y[:, None], x[None, :])


def _water_chord_and_angle(geometry, radius):
    distance = geometry.source_distance + geometry.detector_distance
    u = (
        np.arange(geometry.n_detectors) - (geometry.n_detectors - 1) / 2
    ) * geometry.detector_spacing + geometry.detector_offset
    impact = geometry.source_distance * u / np.hypot(distance, u)
    chord = 2 * np.sqrt(np.maximum(0.0, radius**2 - impact**2))
    return chord, np.degrees(np.arctan2(u, distance))


def _rmse(delta):
    return float(np.sqrt(np.mean(delta**2)))


def _image_report(image, phantom, radial_distance, radius):
    core = radial_distance <= 0.3 * radius
    annulus = (radial_distance >= 0.7 * radius) & (radial_distance <= 0.9 * radius)
    interior = radial_distance <= 0.9 * radius
    return {
        "interior_rmse": _rmse((image - phantom)[interior]),
        "whole_image_rmse": _rmse(image - phantom),
        "interior_mean": float(np.mean(image[interior])),
        "core_mean": float(np.mean(image[core])),
        "inner_edge_annulus_mean": float(np.mean(image[annulus])),
        "annulus_minus_core": float(np.mean(image[annulus]) - np.mean(image[core])),
    }


@torch.inference_mode()
def validate(device, *, save_arrays=None):
    geometry = FanBeamGeometry(
        image_size=(256, 256), n_angles=360, n_detectors=512, source_distance=580.0,
        detector_distance=420.0, detector_spacing=1.12, detector_offset=4.0, pixel_size=1.0,
    )
    radius_mm = 105.0
    max_path_mm = 231.0
    table_size = 2049
    dark = 12.0
    # Linear attenuation in mm⁻¹ from densities 1.00 and 2.70 g/cm³.
    water = np.asarray(WATER_MASS_ATTENUATION) / 10.0
    aluminum = np.asarray(ALUMINUM_MASS_ATTENUATION) * 2.70 / 10.0
    energy = np.asarray(ENERGY_KEV)
    photons = np.asarray(PHOTONS, dtype=np.float64)
    bowtie = BowtieFilter(FILTER_ANGLES_DEG, FILTER_PATHS_MM, aluminum)
    central_filter = XRayFilter(aluminum, thickness_mm=FILTER_PATHS_MM[FILTER_ANGLES_DEG.index(0.0)])
    execution = ExecutionConfig(device=device, output="torch")
    options = dict(
        layout="BCHW", attenuation_mm_inv=water[None], detector=PhotonCountingDetector(dark_offset=dark),
        execution=execution, ray_chunk_size=65536,
    )
    ct = CTSimulator(geometry, layout="BCHW", execution=execution)
    local = SpectralCT(geometry, spectrum=XRaySpectrum(energy, photons[None], filters=(bowtie,)), **options)
    central = SpectralCT(geometry, spectrum=XRaySpectrum(energy, photons[None], filters=(central_filter,)), **options)

    phantom, radial_distance = _disk(geometry, radius_mm)
    scene = torch.as_tensor(phantom[None, None], device=device)
    geometry_paths = ct.project(scene)
    measurements = local.simulate(scene)
    flat = local.air_scan()
    calibration = FlatFieldCalibration(flat=flat, dark=dark)
    geometric_paths = geometry_paths[0, 0].cpu().numpy().astype(np.float64)
    analytic_paths, fan_angles = _water_chord_and_angle(geometry, radius_mm)

    # Independent spectral sum separates transport agreement from pixelization.
    ray_lengths = np.interp(fan_angles, FILTER_ANGLES_DEG, FILTER_PATHS_MM)
    incident = photons * np.exp(-ray_lengths[:, None] * aluminum)
    expected_flat = dark + incident.sum(axis=-1)
    expected_counts = dark + (np.exp(-geometric_paths[..., None] * water) * incident).sum(-1)
    seen_counts = measurements[0, 0, 0].cpu().numpy()
    seen_flat = flat[0, 0, 0, 0].cpu().numpy()
    np.testing.assert_allclose(seen_flat, expected_flat, atol=6e-3, rtol=3e-6)
    np.testing.assert_allclose(seen_counts, expected_counts, atol=6e-3, rtol=3e-6)

    results = {}
    reconstructed_images = {}
    for name, scanner in (("central_spectrum", central), ("local_spectra", local)):
        paths = scanner.material_equivalent_paths(
            measurements, material_index=0, max_path_mm=max_path_mm, table_size=table_size, calibration=calibration,
        )[:, 0]
        result = paths[0, 0].cpu().numpy().astype(np.float64)
        image = ct.reconstruct(paths)[0, 0].cpu().numpy().astype(np.float64)
        if save_arrays is not None:
            reconstructed_images[name] = image
        results[name] = {
            "path_rmse_mm_vs_voxel_projector": _rmse(result - geometric_paths),
            "path_rmse_mm_vs_analytic_chord": _rmse(result - analytic_paths),
            **_image_report(image, phantom, radial_distance, radius_mm),
        }

    floor = ct.reconstruct(geometry_paths)[0, 0].cpu().numpy().astype(np.float64)
    if save_arrays is not None:
        np.savez_compressed(save_arrays, phantom=phantom, pixel_size_mm=geometry.pixel_size, **reconstructed_images)
    return {
        "device": str(device),
        "torch_version": torch.__version__,
        "setup": (
            "Noiseless synthetic water disk and aluminum bowtie. Both inversion models use the same "
            "pixel-wise open-beam scan and dark offset. The central spectrum uses the filter's ray length "
            "at 0 degrees. Material-equivalent lengths feed the same ramp-filtered backprojection."
        ),
        "reference_data": {
            "water": "https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html",
            "aluminum": "https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z13.html",
        },
        "disk_radius_mm": radius_mm,
        "geometry": asdict(geometry),
        "energy_kev": list(ENERGY_KEV),
        "unfiltered_photons": list(PHOTONS),
        "bowtie_fan_angles_deg": list(FILTER_ANGLES_DEG),
        "bowtie_ray_lengths_mm": list(FILTER_PATHS_MM),
        "dark_offset": dark,
        "look_up_table_samples": table_size,
        "max_water_path_mm": max_path_mm,
        "reconstruction_regions_in_disk_radii": {"core": [0, 0.3], "annulus": [0.7, 0.9], "interior": [0, 0.9]},
        "independent_transport_check": {
            "flat_field_relative_l2": float(np.linalg.norm(seen_flat - expected_flat) / np.linalg.norm(expected_flat)),
            "water_counts_relative_l2": float(np.linalg.norm(seen_counts - expected_counts) / np.linalg.norm(expected_counts)),
        },
        "voxel_projector_reference": {
            "path_rmse_mm_vs_analytic_chord": _rmse(geometric_paths - analytic_paths),
            **_image_report(floor, phantom, radial_distance, radius_mm),
        },
        "reconstruction": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-arrays", type=Path, help="Save the phantom and both reconstructed arrays as NPZ.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    report = json.dumps(validate(torch.device(args.device), save_arrays=args.save_arrays), indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
