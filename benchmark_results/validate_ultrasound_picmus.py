"""Beamform measured PICMUS RF and compare to the organizers' published DAS.

    python benchmark_results/validate_ultrasound_picmus.py --archive archive_to_download.zip --phantom resolution
    python benchmark_results/validate_ultrasound_picmus.py --archive archive_to_download.zip --phantom contrast --device cuda

The original 564 MB archive is linked on the PICMUS challenge site. This
benchmark uses h5py and extracts the selected phantom files for each run.
Use --reference-only to check the scoring against the organizers' images and
--figure to save a side-by-side comparison (requires Matplotlib).

Data and baseline from Liebgott et al., IEEE IUS 2016 (PICMUS),
https://doi.org/10.1109/ULTSYM.2016.7728908.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np


ARCHIVE_URL = (
    "https://www.creatis.insa-lyon.fr/Challenge/IEEE_IUS_2016/sites/"
    "www.creatis.insa-lyon.fr.Challenge.IEEE_IUS_2016/files/archive_to_download.zip"
)
GROUP = "/US/US_DATASET0000"
PHANTOMS = {"resolution": "resolution_distorsion", "contrast": "contrast_speckle"}
OFFICIAL_F_NUMBER = 1.75
WIRE_ROI_HALF_WIDTH_M = 1.8e-3


def paths(phantom):
    folder = PHANTOMS[phantom]
    stem = f"{folder}_expe"
    return {
        "rf": f"database/experiments/{folder}/{stem}_dataset_rf.hdf5",
        "grid": f"database/experiments/{folder}/{stem}_scan.hdf5",
        "phantom": f"database/experiments/{folder}/{stem}_phantom.hdf5",
        "reference": f"reconstructed_image/experiments/{folder}/{stem}_img_from_rf.hdf5",
        "scores": f"evaluation/{folder}/{stem}_evaluation_from_rf.txt",
    }


def _scalar(group, key):
    return float(group[key][0])


def load_reference(files, phantom):
    import h5py

    with h5py.File(files["grid"], "r") as source:
        x = source[GROUP]["x_axis"][:].astype(np.float64)
        z = source[GROUP]["z_axis"][:].astype(np.float64)
    with h5py.File(files["reference"], "r") as source:
        group = source[GROUP]
        if not np.array_equal(group["scan/x_axis"], x) or not np.array_equal(group["scan/z_axis"], z):
            raise ValueError("The score grid does not match the RF reference images.")
        counts = group["number_plane_waves"][:].astype(int)
        images = group["data/real"][:].transpose(0, 2, 1)
        if _scalar(group, "receive_f_number") != OFFICIAL_F_NUMBER:
            raise ValueError("The reference software settings differ from the expected receive aperture.")
    with h5py.File(files["phantom"], "r") as source:
        group = source[GROUP]
        if phantom == "resolution":
            coordinates = group["scatterers_positions"][[0, 2], :].T.astype(np.float64)
            targets = [{"x_m": float(a), "z_m": float(b)} for a, b in coordinates]
        else:
            radius = group["phantom_occlusionDiameter"][:] / 2
            lateral = _scalar(group, "phantom_lateralResolution")
            coordinates = zip(group["phantom_occlusionCenterX"][:], group["phantom_occlusionCenterZ"][:], radius)
            targets = [
                {"x_m": float(a), "z_m": float(b), "radius_m": float(r), "roi_padding_m": lateral}
                for a, b, r in coordinates
            ]
    published = {}
    for match in re.finditer(r"^#C(\d+)\s+(.+?)^#END", files["scores"].read_text(), re.M | re.S):
        mean = re.search(r"^Mean .*?: +([^\n]+)", match[2], re.M)
        published[int(match[1])] = [float(value) for value in mean[1].split()]
    return (x, z), targets, dict(zip(counts, images)), published


def bmode(envelope):
    peak = float(np.max(envelope))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Beamformed envelope must have a positive finite peak.")
    return 20 * np.log10(np.maximum(envelope.astype(np.float64) / peak, 1e-12))


def _width_minus_six_db(position, signal):
    # Same upsampling and threshold convention as PICMUS us_resolution.
    fine = np.linspace(position[0], position[-1], len(position) * 10)
    profile = np.interp(fine, position, signal)
    main = fine[profile >= profile.max() - 6]
    return float((main[-1] - main[0]) * 1e3)


def resolution_scores(envelope, x, z, targets):
    image = bmode(envelope)
    rows = []
    for target in targets:
        xc, zc = target["x_m"], target["z_m"]
        ix = np.flatnonzero(abs(x - xc) < WIRE_ROI_HALF_WIDTH_M)
        iz = np.flatnonzero(abs(z - zc) < WIRE_ROI_HALF_WIDTH_M)
        patch = image[np.ix_(iz, ix)]
        pz, px = np.unravel_index(patch.argmax(), patch.shape)
        rows.append({
            "center_mm": [xc * 1e3, zc * 1e3],
            "peak_mm": [float(x[ix[px]] * 1e3), float(z[iz[pz]] * 1e3)],
            "peak_displacement_mm": float(np.hypot(x[ix[px]] - xc, z[iz[pz]] - zc) * 1e3),
            "axial_fwhm_mm": _width_minus_six_db(z[iz], patch[:, px]),
            "lateral_fwhm_mm": _width_minus_six_db(x[ix], patch[pz, :]),
        })
    average = [float(np.mean([row[key] for row in rows])) for key in ("axial_fwhm_mm", "lateral_fwhm_mm")]
    return {"mean_axial_lateral_fwhm_mm": average, "targets": rows}, average


def contrast_scores(envelope, x, z, targets):
    image = bmode(envelope)
    rows = []
    for target in targets:
        xc, zc, radius = target["x_m"], target["z_m"], target["radius_m"]
        distance = np.hypot(x[None, :] - xc, z[:, None] - zc)
        inner = radius - target["roi_padding_m"]
        outer_min = radius + target["roi_padding_m"]
        outer_max = 1.2 * np.hypot(inner, outer_min)
        inside = image[distance <= inner]
        outside = image[(distance >= outer_min) & (distance <= outer_max)]
        # The official metric uses log-envelope values and sample variance.
        cnr = float(20 * np.log10(abs(inside.mean() - outside.mean()) / np.sqrt(
            (inside.var(ddof=1) + outside.var(ddof=1)) / 2,
        )))
        rows.append({
            "center_mm": [xc * 1e3, zc * 1e3],
            "radius_mm": radius * 1e3,
            "inside_pixels": inside.size,
            "outside_pixels": outside.size,
            "cnr_db": cnr,
            "picmus_cnr_db": round(cnr, 1),
        })
    average = float(np.mean([row["picmus_cnr_db"] for row in rows]))
    return {"mean_cnr_db": average, "targets": rows}, [average]


def wave_indices(n_waves, count):
    if count == 1:
        return np.array([n_waves // 2])
    # Original category selection uses MATLAB round, which rounds ties up.
    return np.floor(np.linspace(0, n_waves - 1, count) + 0.5).astype(int)


def beamform(files, grid, categories, device, threads, timing_repeats):
    import h5py
    import torch

    from tactomo import ExecutionConfig
    from tactomo.ultrasound import PlaneWaveGeometry, PlaneWaveUltrasound

    if threads is not None:
        torch.set_num_threads(threads)
    device = torch.device(device)
    x, z = grid
    dx, dz = (x[-1] - x[0]) / (len(x) - 1), (z[-1] - z[0]) / (len(z) - 1)
    with h5py.File(files["rf"], "r") as source, torch.no_grad():
        group = source[GROUP]
        if _scalar(group, "modulation_frequency") != 0:
            raise ValueError("The benchmark requires the original PICMUS RF acquisition.")
        rf = group["data/real"]
        angles = group["angles"][:]
        rx = group["probe_geometry"][[0, 2], :].T
        sample_rate = _scalar(group, "sampling_frequency")
        sound_speed = _scalar(group, "sound_speed")
        time_origin = _scalar(group, "initial_time")
        metadata = {
            "sample_rate_hz": sample_rate,
            "sound_speed_m_per_s": sound_speed,
            "initial_time_s": time_origin,
            "source_shape_trs": list(rf.shape),
            "angle_range_deg": np.rad2deg(angles[[0, -1]].astype(float)).tolist(),
        }
        images = {}
        selected = {}
        timings = {}
        for category in categories:
            indices = wave_indices(len(angles), category)
            geometry = PlaneWaveGeometry(
                image_shape=(len(z), len(x)), pixel_spacing=(dz, dx), image_origin=(x[0], z[0]),
                transmit_angles=angles[indices], receive_positions=rx, sample_rate=sample_rate,
                n_samples=rf.shape[-1], sound_speed=sound_speed, time_origin=time_origin,
            )
            system = PlaneWaveUltrasound(geometry, layout="HW", execution=ExecutionConfig(device=device))
            channels = torch.as_tensor(rf[indices], device=device)
            image = system.beamform(
                channels, receive_f_number=OFFICIAL_F_NUMBER, receive_window="tukey25",
                normalize=False, envelope=True,
            )
            images[category] = image.cpu().numpy()
            del image
            if timing_repeats:
                times = []
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    allocated = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                for _ in range(timing_repeats):
                    start = perf_counter()
                    result = system.beamform(
                        channels, receive_f_number=OFFICIAL_F_NUMBER, receive_window="tukey25",
                        normalize=False, envelope=True,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    times.append((perf_counter() - start) * 1e3)
                    del result
                timing = {"median_ms": float(np.median(times)), "repeats": timing_repeats}
                if device.type == "cuda":
                    timing["peak_extra_mib"] = (torch.cuda.max_memory_allocated(device) - allocated) / 2**20
                timings[str(category)] = timing
            selected[str(category)] = indices.tolist()
            del channels
    metadata["transmit_indices_zero_based"] = selected
    if timings:
        metadata["warmed_beamforming"] = timings
    return images, metadata


def full_field_metrics(envelope, reference):
    observed = reference.astype(np.float64)
    predicted = envelope.astype(np.float64)
    scale = float(np.sum(observed * predicted) / np.sum(predicted**2))
    observed_db = np.maximum(bmode(reference), -60)
    predicted_db = np.maximum(bmode(envelope), -60)
    return {
        "envelope_pearson_r": float(np.corrcoef(predicted.ravel(), observed.ravel())[0, 1]),
        "scale_aligned_envelope_relative_l2_pct": float(100 * np.linalg.norm(scale * predicted - observed) / np.linalg.norm(observed)),
        "fitted_linear_amplitude_scale": scale,
        "display_db_mae_at_60_db_range": float(np.abs(predicted_db - observed_db).mean()),
    }


def save_figure(path, grid, reference, prediction):
    import matplotlib.pyplot as plt

    x, z = [1e3 * axis for axis in grid]
    dx, dz = x[1] - x[0], z[1] - z[0]
    extent = (x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2)
    fig, axes = plt.subplots(2, len(prediction), squeeze=False, sharex=True, sharey=True,
                             figsize=(3.4 * len(prediction), 8.0), layout="constrained")
    for j, category in enumerate(prediction):
        label = "plane wave" if category == 1 else "plane waves"
        axes[0, j].set_title(f"{category} {label}")
        for i, image in enumerate((reference[category], prediction[category])):
            plotted = axes[i, j].imshow(bmode(image), extent=extent, cmap="gray", vmin=-60, vmax=0)
        axes[1, j].set_xlabel("Lateral position (mm)")
    axes[0, 0].set_ylabel("PICMUS DAS depth (mm)")
    axes[1, 0].set_ylabel("TacTomo DAS depth (mm)")
    fig.colorbar(plotted, ax=axes, label="Envelope (dB)", shrink=0.7)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(files, args):
    grid, targets, reference, published = load_reference(files, args.phantom)
    score = resolution_scores if args.phantom == "resolution" else contrast_scores
    prediction, acquisition = ({}, {}) if args.reference_only else beamform(
        files, grid, args.plane_counts, args.device, args.torch_threads, args.timing_repeats,
    )
    results = {}
    for count in args.plane_counts:
        official, average = score(reference[count], *grid, targets)
        results[str(count)] = {
            "organizer_report_mean": published[count],
            "organizer_image_rescored": official,
            "organizer_report_minus_rescored_mean": (np.asarray(published[count]) - average).tolist(),
        }
        if count in prediction:
            results[str(count)]["tactomo"] = score(prediction[count], *grid, targets)[0]
            results[str(count)]["full_field"] = full_field_metrics(prediction[count], reference[count])
    if args.figure:
        save_figure(args.figure, grid, reference, prediction)
    return {
        "source_archive": ARCHIVE_URL,
        "source_paper": "https://doi.org/10.1109/ULTSYM.2016.7728908",
        "data_use_terms": "https://www.creatis.insa-lyon.fr/Challenge/IEEE_IUS_2016/node/48",
        "phantom": args.phantom,
        "grid_zx_shape": [len(grid[1]), len(grid[0])],
        "grid_extent_mm_xz": [(axis[[0, -1]] * 1e3).tolist() for axis in grid],
        "device": args.device,
        "acquisition": acquisition,
        "organizer_processing": "Tukey25 unnormalized RF DAS at f/1.75, cubic spline delays, native-depth Hilbert envelope, linear resampling",
        "tactomo_processing": "Tukey25 unnormalized DAS at f/1.75, linear delays of analytic RF, magnitude on the published grid",
        "results_by_plane_wave_count": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Original PICMUS archive_to_download.zip.")
    source.add_argument("--data-root", type=Path, help="Extracted archive_to_download directory.")
    parser.add_argument("--phantom", choices=PHANTOMS, default="resolution")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--plane-counts", nargs="+", choices=(1, 11, 75), type=int, default=(1, 11, 75))
    parser.add_argument("--torch-threads", type=int, help="Optional PyTorch CPU thread limit.")
    parser.add_argument("--timing-repeats", type=int, default=0, help="Time warmed beamforming with resident RF.")
    parser.add_argument("--reference-only", action="store_true", help="Rescore the supplied organizer images.")
    parser.add_argument("--figure", type=Path, help="Write a reference and prediction comparison image.")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path.")
    args = parser.parse_args()
    if args.reference_only and (args.figure or args.timing_repeats):
        parser.error("--figure and --timing-repeats require a TacTomo reconstruction.")
    if args.torch_threads is not None and args.torch_threads < 1:
        parser.error("--torch-threads must be positive.")
    if args.timing_repeats < 0:
        parser.error("--timing-repeats must be nonnegative.")

    needed = paths(args.phantom)
    if args.reference_only:
        needed.pop("rf")
    if args.archive:
        with TemporaryDirectory(prefix="tactomo-picmus-") as share, ZipFile(args.archive) as archive:
            files = {key: Path(archive.extract(f"archive_to_download/{name}", share)) for key, name in needed.items()}
            report = evaluate(files, args)
    else:
        report = evaluate({key: args.data_root / name for key, name in needed.items()}, args)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
