"""Replay measured GE Discovery 670 Pro Lu-177 phantom projections.

The OSF research data are CC BY 4.0. Pass a directory and --download to fetch
the original three energy windows and the few CT planes used here. The optional
benchmark dependencies are pydicom and SciPy.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy import ndimage
import torch

from tactomo import ExecutionConfig
from tactomo.spect import ParallelHoleCollimator, ParallelHoleGeometry, ParallelHoleSPECT
from tactomo.spect.tools import triple_energy_window_scatter


SOURCE = "https://osf.io/9qr8x/"
PROTOCOL = "https://osf.io/download/hxyk2/"
COLLIMATOR_SPEC = "https://www.probomedical.com/wp-content/uploads/2024/09/GE-Discovery-670.pdf"
WATER_SOURCE = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html"
CT_BASENAME = "CTStd2.5mmTomoDay0BC_H_1001_CT{:03d}.dcm"
RAW_WINDOWS = ("EM208", "SC181", "SC236")
DATA_FILES = {
    "jasz": {
        "raw/EM208.dcm": ("y26qg", "34c2cd7282f9ae874eeefb668b10ede3025644d077527dcdb9f95b05f366312a"),
        "raw/SC181.dcm": ("tw2ja", "4b12906f6d8af59acf088b7a9ca997a8d529f60c2a1328535fa516d93a011cae"),
        "raw/SC236.dcm": ("65b90cd41a30ef0175c34000", "9f218f2e4c212897c392817962c084d20e275a83908571fd612d25a05880a577"),
        f"ct/{CT_BASENAME.format(82)}": (
            "65b90ca535be200165a504fe", "3c8668518829851b9895baa7fb69f8b9ec3a3e38f4ae0becb377d9bb1c7e95ad",
        ),
    },
    "nema": {
        "raw/EM208.dcm": ("65b90dc3435c450152da7697", "b712ab993792277f6db18fbde4378f1b1c1cfa3e2d8bdd5bbec6ff409d661287"),
        "raw/SC181.dcm": ("6sfkh", "fcb1d0afa326910a207e80da861a4c5d0fabb062dd93564373ee316a089f9169"),
        "raw/SC236.dcm": ("65b90dc5435c450162da73ac", "041fd2d6d1de35ba2ce0cf00bdc23c05176209697560d1515bfeda5ca9c4a6e9"),
        f"ct/{CT_BASENAME.format(68)}": (
            "65b90da335be200165a50610", "05e1cb820a28fa8bae4fdd75e56820f018894fc62aabd723f05d81f6f4e68949",
        ),
        f"ct/{CT_BASENAME.format(60)}": (
            "65b90da235be200165a5060b", "dc7029660198545600337c37a216f5c46a046e206b5d7b3ba204d9063240c9b4",
        ),
    },
}


@dataclass(frozen=True)
class Acquisition:
    counts: np.ndarray
    scatter: np.ndarray
    scatter_variance: np.ndarray
    angles: np.ndarray
    radii: np.ndarray
    center_xy: np.ndarray
    pitch: float
    dwell: float
    z: float
    window_edges: np.ndarray


def load_files(directory, case, download):
    for name, (guid, digest) in DATA_FILES[case].items():
        path = directory / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing {path}. Add --download to fetch the OSF files.")
            with urlopen(f"https://osf.io/download/{guid}/", timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch downloading {name} from OSF.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} does not match the benchmark DICOM file.")


def nm_geometry(ds):
    if ds.Modality != "NM" or "TOMO" not in ds.ImageType or len(ds.DetectorInformationSequence) != 1:
        raise ValueError("Expected the GE merged-head NM TOMO export.")
    rot, det = ds.RotationInformationSequence[0], ds.DetectorInformationSequence[0]
    if rot.RotationDirection != "CC" or det.CollimatorGridName != "MEGP" or det.CollimatorType != "PARA":
        raise ValueError("Unexpected orbit or collimator in this acquisition.")
    order = np.argsort(ds.AngularViewVector)
    views = int(rot.NumberOfFramesInRotation)
    np.testing.assert_array_equal(np.asarray(ds.AngularViewVector)[order], np.arange(1, views + 1))
    # DICOM places angle zero posteriorly (+LPS Y). TacTomo angle zero
    # is +LPS X, with U along +LPS Y and positive rotation toward +LPS Y.
    angles = np.deg2rad(90 - float(rot.StartAngle) - float(rot.AngularStep) * np.arange(views))
    raw_offsets = ds[0x0055, 0x1022][0][0x0013, 0x101E].value
    offsets = np.asarray(raw_offsets).reshape(views, 3)[order]
    np.testing.assert_allclose(offsets[:, :2], 0.0, atol=1e-6)
    radii = float(rot.RadialPosition) + offsets[:, 2]
    row_dir = np.asarray(det.ImageOrientationPatient[:3])
    col_dir = np.asarray(det.ImageOrientationPatient[3:])
    np.testing.assert_allclose(row_dir, [-np.sin(angles[0]), np.cos(angles[0]), 0], atol=2e-5)
    np.testing.assert_allclose(col_dir, [0, 0, -1], atol=2e-5)
    np.testing.assert_allclose(float(det.CenterOfRotationOffset), 0.0, atol=1e-6)
    pitch = float(ds.PixelSpacing[1])
    # In this GE export IPP places the first reconstructed voxel in X/Y
    # and the first detector row in Z. Paired CT uses the same LPS frame.
    ipp = np.asarray(det.ImagePositionPatient)
    center_xy = ipp[:2] + (int(ds.Columns) - 1) * 0.5 * pitch
    return order, angles, radii, center_xy, pitch, float(rot.ActualFrameDuration) / 1e3, ipp[2]


def read_acquisition(directory, case, pydicom):
    spectra = [pydicom.dcmread(directory / "raw" / f"{name}.dcm") for name in RAW_WINDOWS]
    photopeak, *scatter_windows = spectra
    order, angles, radii, center_xy, pitch, dwell, first_z = nm_geometry(photopeak)
    for ds in scatter_windows:
        if ds.FrameOfReferenceUID != photopeak.FrameOfReferenceUID:
            raise ValueError("Photopeak and scatter frames must share a frame of reference.")
        for expected, actual in zip((order, angles, radii, center_xy, pitch, dwell, first_z), nm_geometry(ds), strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    row = 64 if case == "jasz" else 56
    z = first_z - row * float(photopeak.PixelSpacing[0])
    lo, hi = [], []
    for ds in spectra:
        window = ds.EnergyWindowInformationSequence[0].EnergyWindowRangeSequence[0]
        lo.append(float(window.EnergyWindowLowerLimit))
        hi.append(float(window.EnergyWindowUpperLimit))
    widths = np.subtract(hi, lo)
    counts, low, high = (ds.pixel_array[order, row, :].astype(np.float64) for ds in spectra)
    scatter, scatter_variance = triple_energy_window_scatter(
        low, high, lower_width_kev=widths[1], photopeak_width_kev=widths[0], upper_width_kev=widths[2],
        return_variance=True,
    )
    acquisition = Acquisition(
        counts, scatter, scatter_variance, angles, radii, center_xy, pitch, dwell, z, np.stack((lo, hi), axis=1),
    )
    return acquisition, photopeak.FrameOfReferenceUID


def read_ct(directory, index, frame, pydicom):
    ds = pydicom.dcmread(directory / "ct" / CT_BASENAME.format(index))
    if ds.FrameOfReferenceUID != frame:
        raise ValueError("The CT and raw NM data must share a frame of reference.")
    np.testing.assert_allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0], atol=1e-6)
    hu = ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    x0, y0, z = map(float, ds.ImagePositionPatient)
    dy, dx = map(float, ds.PixelSpacing)
    return hu, (x0, y0, z), (dy, dx)


def water_mask(hu):
    water = (hu > -160) & (hu < 60)
    closed = ndimage.binary_closing(water, iterations=2)
    labels, _ = ndimage.label(closed)
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    return ndimage.binary_fill_holes(labels == areas.argmax())


def sphere_centers(hu, origin, spacing):
    """Read the six filling stems in the CT plane above the sphere centers."""
    x0, y0, _ = origin
    dy, dx = spacing
    ys, xs = np.ogrid[:hu.shape[0], :hu.shape[1]]
    within_ring = (x0 + xs * dx)**2 + (y0 + ys * dy)**2 < 100**2
    signal = (hu > 50) & within_ring
    labels, _ = ndimage.label(signal)
    areas = np.bincount(labels.ravel())
    stems = np.flatnonzero((areas > 15) & (areas < 150))
    if len(stems) != 6:
        raise RuntimeError(f"Expected six CT filling stems, found {len(stems)}.")
    rc = np.asarray(ndimage.center_of_mass(signal, labels, stems))
    order = np.argsort(rc[:, 0])
    # For this acquisition the pairs from top to bottom are [17, 13],
    # [22, 10] and [28, 37] mm, identified in the CT wall cross sections.
    pairs = np.array([pair[np.argsort(pair[:, 1])] for pair in rc[order].reshape(3, 2, 2)])
    y, x = pairs.reshape(6, 2).T
    return np.column_stack((x0 + x * dx, y0 + y * dy)), np.array((17, 13, 22, 10, 28, 37))


def make_images(directory, case, acq, frame, pydicom):
    hu, origin, spacing = read_ct(directory, 82 if case == "jasz" else 68, frame, pydicom)
    if abs(acq.z - origin[2]) > 1.25:
        raise ValueError("Selected CT and emission planes are more than half a CT slice apart.")
    width = acq.counts.shape[1]
    offsets = (np.arange(4 * width) + 0.5 - 2 * width) * (acq.pitch / 4)
    rx, ry = np.meshgrid(offsets + acq.center_xy[0], offsets + acq.center_xy[1])
    coordinates = [(ry - origin[1]) / spacing[0], (rx - origin[0]) / spacing[1]]

    def bin_average(image):
        return image.reshape(width, 4, width, 4).mean(axis=(1, 3)).astype(np.float32)

    # A water-equivalent density approximation for this water/acrylic phantom.
    mass_attenuation = np.exp(np.interp(np.log(208.4), np.log([200, 300]), np.log([0.1370, 0.1186])))
    mu_water = mass_attenuation / 10  # g/cm³ × cm²/g converted to mm^-1.
    hu_grid = ndimage.map_coordinates(hu, coordinates, order=1, cval=-1000)
    attenuation = bin_average(mu_water * np.maximum(1 + hu_grid / 1000, 0))
    details = {"ct_plane_lps_z_mm": origin[2], "water_attenuation_mm_inv": float(mu_water)}
    body = ndimage.map_coordinates(water_mask(hu), coordinates, order=0, cval=0)
    regions = None
    if case == "jasz":
        activity = bin_average(body)
        details["measured_fill_activity_mbq_at_assay"] = 441.2
        details["measured_fill_activity_uncertainty_mbq"] = 13.8
    else:
        stems, stem_origin, stem_spacing = read_ct(directory, 60, frame, pydicom)
        centers, diameters = sphere_centers(stems, stem_origin, stem_spacing)
        hot_regions = []
        cold_region = body.copy()
        for (x, y), diameter in zip(centers, diameters, strict=True):
            distance_squared = (rx - x)**2 + (ry - y)**2
            hot_regions.append(bin_average(distance_squared <= (diameter / 2)**2))
            cold_region &= distance_squared > (diameter / 2 + acq.pitch)**2
        hot = np.stack(hot_regions)
        activity = hot.sum(axis=0)
        regions = (hot, bin_average(cold_region))
        details.update(
            stem_xy_lps_mm=centers.tolist(), sphere_diameters_mm=diameters.tolist(),
            sphere_stems_ct_plane_lps_z_mm=stem_origin[2],
            measured_sphere_concentration_mbq_ml_at_assay=2.051,
            measured_sphere_concentration_uncertainty_mbq_ml=0.075,
        )
    details["active_area_mm2"] = float(activity.sum() * acq.pitch**2)
    return torch.from_numpy(activity), torch.from_numpy(attenuation), details, regions


def score(predicted, observed):
    error = predicted - observed
    positive = observed > 0
    log_ratio = observed[positive] * np.log(observed[positive] / np.maximum(predicted[positive], 1e-6))
    return {
        "heldout_relative_l2": float(np.linalg.norm(error) / np.linalg.norm(observed)),
        "heldout_view_total_relative_l2": float(np.linalg.norm(error.sum(1)) / np.linalg.norm(observed.sum(1))),
        "heldout_mean_poisson_deviance_per_bin": float(2 * (error.sum() + log_ratio.sum()) / error.size),
    }


def score_calibrated_signal(unit_signal, measured, scatter, heldout):
    signal, target = unit_signal[~heldout], (measured - scatter)[~heldout]
    gain = max(0.0, float(np.sum(signal * target) / np.sum(signal**2)))
    return {
        "fitted_global_counts_scale": gain,
        **score((gain * unit_signal + scatter)[heldout], measured[heldout]),
    }


def reconstruct_hot_regions(system, geometry, attenuation, collimator, execution, acq, heldout, iterations, regions):
    train = ~heldout
    train_geometry = replace(
        geometry, angles=acq.angles[train], orbit_radius_mm=acq.radii[train], dwell_time=acq.dwell,
    )
    train_model = ParallelHoleSPECT(
        train_geometry, layout="HW", attenuation=attenuation, collimator=collimator, execution=execution,
    )
    estimate = train_model.reconstruct(
        torch.from_numpy(acq.counts[train]), background=torch.from_numpy(acq.scatter[train]), iterations=iterations,
    )
    del train_model
    heldout_counts = system.simulate(estimate).cpu().numpy().astype(np.float64)[heldout] + acq.scatter[heldout]
    image = estimate.cpu().numpy().astype(np.float64)
    hot, cold = regions
    hot_mean = (hot * image).sum(axis=(1, 2)) / hot.sum(axis=(1, 2))
    ratios = hot_mean / hot_mean[-1]
    cold_ratio = ((cold * image).sum() / cold.sum()) / hot_mean[-1]
    return {
        **score(heldout_counts, acq.counts[heldout]),
        "hot_means_relative_to_37mm_sphere": ratios.tolist(),
        "hot_mean_relative_to_37mm_rmse_from_one": float(np.sqrt(np.mean((ratios - 1)**2))),
        "cold_water_mean_relative_to_37mm_sphere": float(cold_ratio),
    }


@torch.inference_mode()
def validate(directory, case, device, with_collimator, iterations):
    import pydicom

    acq, frame = read_acquisition(directory, case, pydicom)
    activity, attenuation, details, regions = make_images(directory, case, acq, frame, pydicom)
    geometry = ParallelHoleGeometry(
        activity.shape, acq.counts.shape[1], acq.pitch, angles=acq.angles,
        pixel_spacing=(acq.pitch, acq.pitch), dwell_time=acq.dwell, orbit_radius_mm=acq.radii,
    )
    # Manufacturer nominal 3/8-inch-crystal MEGP values. The spatial
    # resolution at 208 keV is not independently fitted in this scan.
    psf = ParallelHoleCollimator(3.0, 58.0, intrinsic_fwhm_mm=3.8)
    models = [("ideal", None, None), ("attenuation", attenuation, None)]
    if with_collimator:
        models.append(("attenuation_and_depth_response", attenuation, psf))
    heldout = np.arange(len(acq.angles)) % 4 == 0
    predictions = {}
    reconstructions = {}
    execution = ExecutionConfig(device=device)
    for name, mu, collimator in models:
        system = ParallelHoleSPECT(
            geometry, layout="HW", attenuation=mu, collimator=collimator,
            execution=execution,
        )
        counts = system.simulate(activity).cpu().numpy().astype(np.float64)
        predictions[name] = score_calibrated_signal(counts, acq.counts, acq.scatter, heldout)
        if iterations and regions is not None and mu is not None:
            reconstructions[name] = reconstruct_hot_regions(
                system, geometry, mu, collimator, execution, acq, heldout, iterations, regions,
            )
        del system
    # First-order count noise diagnostic for disjoint Poisson energy windows.
    total_variance = (acq.counts + acq.scatter_variance)[heldout].sum()
    relative_noise = np.sqrt(total_variance) / np.linalg.norm(acq.counts[heldout])
    return {
        "case": case,
        "source": SOURCE,
        "protocol": PROTOCOL,
        "source_license": "CC BY 4.0",
        "attenuation_reference": WATER_SOURCE,
        "collimator_reference": COLLIMATOR_SPEC,
        "device": device,
        "view_count": len(acq.angles),
        "n_calibration_views": int((~heldout).sum()),
        "n_heldout_views": int(heldout.sum()),
        "detector_pitch_mm": acq.pitch,
        "dwell_time_s": acq.dwell,
        "orbit_radius_range_mm": [float(acq.radii.min()), float(acq.radii.max())],
        "scanner_grid_center_lps_xy_mm": acq.center_xy.tolist(),
        "window_edges_kev": acq.window_edges.tolist(),
        "emission_plane_lps_z_mm": acq.z,
        "measured_photopeak_slice_counts": int(acq.counts.sum()),
        "triple_energy_window_scatter_fraction": float(acq.scatter.sum() / acq.counts.sum()),
        "heldout_poisson_count_noise_relative_l2_estimate": float(relative_noise),
        "activity_reference": details,
        "predictions": predictions,
        "mlem": None if not reconstructions else {
            "iterations": iterations,
            "predictions": reconstructions,
            "region_notes": (
                "The CT stem plane defines sphere centers. Nominal diameters define the regions. "
                "Cold water excludes a one-pixel margin around the sphere regions. "
                "The 2D model uses in-plane transport, so axial spill can affect sphere recovery."
            ),
        },
        "scope": (
            "Forward shape comparison on disjoint views, with one scale fitted to the other views. "
            "The TEW estimate is an additive background in the raw photopeak counts. "
            "The Jaszczak water cross section and NEMA sphere centers are measured from CT. "
            "The NEMA model uses nominal sphere sections and in-plane transport. "
            "Reported errors describe projection shape after global count calibration."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory holding the downloaded phantom cases.")
    parser.add_argument("--case", choices=("jasz", "nema", "both"), default="both")
    parser.add_argument("--download", action="store_true", help="Download and check the original public DICOM files.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--no-collimator", action="store_true", help="Skip the depth-dependent response comparison.")
    parser.add_argument("--iterations", type=int, default=0, help="Optional NEMA ML-EM iterations using calibration views.")
    args = parser.parse_args()
    if args.iterations < 0 or (args.iterations and args.case == "jasz"):
        parser.error("Use zero or more iterations with --case nema or --case both.")
    cases = ("jasz", "nema") if args.case == "both" else (args.case,)
    output = []
    for case in cases:
        directory = args.directory / case
        load_files(directory, case, args.download)
        output.append(validate(directory, case, args.device, not args.no_collimator, args.iterations))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
