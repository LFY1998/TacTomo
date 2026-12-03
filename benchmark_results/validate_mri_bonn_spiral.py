"""Validate the Bonn 7 T measured spiral against its published BART image.

    python benchmark_results/validate_mri_bonn_spiral.py /tmp/tactomo-bonn --download

Requires h5py for the authors' ISMRMRD files. Cached inputs work offline.
Veldmann et al., Magnetic Resonance in Medicine, doi:10.1002/mrm.29384.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import h5py
import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.mri import CoilTransform, NonCartesianMRI, estimate_coil_sensitivities, estimate_noise_covariance


REVISION = "cd6e3e3b606d9cc488728e8c2265233b31ea749a"
SERVER_REVISION = "ccec2fcb77d5d89fd646ba03e097270b49f556f5"
BASE = f"https://raw.githubusercontent.com/mrphysics-bonn/python-ismrmrd-reco/{REVISION}"
FILES = {
    "raw": (
        "example_data/scanner/raw_spiralout_gre_fatsat_7T.h5",
        "ed48491b442d33351a5bba57c4bb6919245a6c39622b789b89d41a97ec99e559",
    ),
    "protocol": (
        "dependency/metadata/spiralout_gre_fatsat_7T_15f2a.h5",
        "2a94c3fcf0f08fbce06de7fad4272c376ff157cb44f28d554c3f01c172337803",
    ),
    "girf": (
        "dependency/girf_10us.npy",
        "1f73aab06591e99019e93d9d6ab0c5cafed0a03b08a340513c1a81890ade86b3",
    ),
    "reference": (
        "recon/scanner/spiralout_fatsat_pypulseq_7T.h5",
        "a52b13d9eeb4a340b0b7a8656be57d9ff42aa8112db1ff51820feb05e3f5faa0",
    ),
}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_files(directory, download):
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, (name, digest) in FILES.items():
        path = directory / Path(name).name
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"Missing {path}. Use --download to retrieve the public example.")
            partial = path.with_suffix(".part")
            with urlopen(f"{BASE}/{name}", timeout=30) as response, partial.open("wb") as output:
                for block in iter(lambda: response.read(2**20), b""):
                    output.write(block)
            if checksum(partial) != digest:
                raise ValueError(f"SHA-256 mismatch downloading {name}.")
            partial.replace(path)
        elif checksum(path) != digest:
            raise ValueError(f"SHA-256 mismatch in cached input {path}.")
        paths[key] = path
    return paths


def channels(record):
    h = record["head"]
    return record["data"].view(np.complex64).reshape(h["active_channels"], h["number_of_samples"])


def calibrate(noise_records, acs_records, coils):
    noise = np.concatenate([channels(record) for record in noise_records], axis=-1).astype(np.complex128)
    data = np.stack([channels(record) for record in acs_records], axis=1)
    # The separate Cartesian ACS has 2x read oversampling. Crop in the image
    # domain before padding to the 220-mm spiral calibration grid.
    decentered = np.fft.ifft(data, axis=-1)
    quarter = data.shape[-1] // 4
    central = np.concatenate((decentered[..., :quarter], decentered[..., -quarter:]), axis=-1)
    acs = np.fft.fft(central, axis=-1).astype(np.complex128)
    covariance = estimate_noise_covariance(noise)
    transform = CoilTransform.fit(acs, noise_covariance=covariance, n_coils=coils)
    output_covariance = estimate_noise_covariance(transform(noise))
    identity = torch.eye(coils, dtype=output_covariance.dtype)
    noise_error = float(torch.linalg.matrix_norm(output_covariance - identity) / np.sqrt(coils))
    return transform.matrix.numpy(), transform(acs).numpy(), noise_error


def gradient_transform(acquisition):
    # Bonn's converter reorders the Siemens direction vectors in logical
    # (x,y,z). A head-first supine acquisition flips PCS y and z in device axes.
    h = acquisition["head"]
    orientation = np.round(np.stack((h["read_dir"], -h["phase_dir"], -h["slice_dir"]), axis=1), 6)
    device_orientation = np.diag([1.0, -1.0, -1.0]) @ orientation
    fov_center_mm = np.linalg.solve(orientation, h["position"])
    return device_orientation, fov_center_mm


def trajectory(gradients, girf, scanner_rotation, n_samples, dwell_us, gradient_delay_s):
    """Predict first-order gradients in scanner axes and sample their integrated k-space."""
    raster = 10e-6
    gamma = 42.577e6
    nominal = np.pad(gradients.T.astype(np.float64), ((0, 1), (10, 10)))
    physical = scanner_rotation @ nominal
    padded = np.pad(physical, ((0, 0), (0, girf.shape[-1] - physical.shape[-1])))
    spectrum = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(padded, axes=-1), axis=-1), axes=-1)
    predicted_spectrum = np.einsum("if,ijf->jf", spectrum, girf[:, 1:4])
    response = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(predicted_spectrum, axes=-1), axis=-1), axes=-1)
    predicted = np.linalg.solve(scanner_rotation, response[:, :nominal.shape[-1]]).real
    gradient_time = gradient_delay_s + raster * (np.arange(nominal.shape[-1]) - 9.5)
    adc_time = (np.arange(n_samples) + 0.5) * (dwell_us * 1e-6)

    def integrate(gradient, time):
        cycles_per_meter = np.cumsum(gradient, axis=1) * (gamma * raster)
        return np.stack([np.interp(adc_time, time, row) for row in cycles_per_meter[:2]], axis=-1)

    # The nominal waveform is used to undo the original Siemens FOV phase.
    # The source pipeline uses an extra -8 us in that nominal phase waveform.
    return (integrate(nominal, gradient_time), integrate(predicted, gradient_time),
            integrate(nominal, gradient_time - 8e-6))


def load_acquisition(paths, coils):
    girf = np.load(paths["girf"], allow_pickle=False)
    with h5py.File(paths["raw"], "r") as raw, h5py.File(paths["protocol"], "r") as prot:
        protocol = prot["dataset/data"]
        data = raw["dataset/data"]
        xml = ElementTree.fromstring(prot["dataset/xml"][0])
        params = {
            node.findtext("{*}name"): float(node.findtext("{*}value"))
            for node in xml.findall(".//{*}userParameterDouble")
        }
        nx, ny = (int(xml.findtext(f".//{{*}}reconSpace/{{*}}matrixSize/{{*}}{axis}")) for axis in ("x", "y"))
        fov_xy_mm = np.array([
            float(xml.findtext(f".//{{*}}reconSpace/{{*}}fieldOfView_mm/{{*}}{axis}")) for axis in ("x", "y")
        ])
        dwell_us = params["dwellTime_us"]
        delay = params["traj_delay"]
        discard = int(delay / (dwell_us * 1e-6)) // 2 * 2
        first_spiral = int(np.flatnonzero(protocol["head"]["trajectory_dimensions"] == 2)[0])
        acs_first = int(np.flatnonzero(protocol["head"]["flags"] & np.uint64(1 << 19))[0])
        transform, acs, noise_error = calibrate(data[:acs_first], data[acs_first:first_spiral], coils)
        conditions = {"nominal": ([], []), "girf": ([], [])}
        voxel_xy_m = fov_xy_mm * 1e-3 / np.array([nx, ny])
        for index in range(first_spiral, len(data)):
            measured = data[index]
            signal = channels(measured)
            rotation, offset_mm = gradient_transform(measured)
            gradient = protocol[index]["traj"].reshape(-1, 2)
            nominal, calibrated, unwind = trajectory(gradient, girf, rotation, signal.shape[-1], dwell_us, delay)
            signal = transform @ signal
            for name, coordinates in (("nominal", nominal), ("girf", calibrated)):
                phase = np.exp(2j * np.pi * ((unwind - coordinates) @ (offset_mm[:2] * 1e-3)))
                conditions[name][0].append((coordinates[discard:] * voxel_xy_m)[:, ::-1])
                conditions[name][1].append((signal * phase)[..., discard:])
    with h5py.File(paths["reference"], "r") as reference:
        bart = reference["images/image_1/data"][0, 0, 0].astype(np.float32)
    arrays = {
        name: (np.asarray(points, dtype=np.float32), np.asarray(signal, dtype=np.complex64))
        for name, (points, signal) in conditions.items()
    }
    metadata = {
        "image_shape_yx": (ny, nx), "field_of_view_mm_xy": fov_xy_mm.tolist(),
        "adc_dwell_us": dwell_us, "nominal_gradient_raster_us": 10.0,
        "nominal_gradient_delay_us": delay * 1e6, "discarded_initial_samples": discard,
        "acs_shape_ky_kx": acs.shape[-2:], "source_coils": transform.shape[1], "reconstructed_virtual_coils": coils,
        "interleaves": len(arrays["girf"][0]),
        "samples_per_interleave": arrays["girf"][0].shape[1],
        "trajectory_order_units": "ky,kx in cycles per pixel",
        "girf_trajectory_min": arrays["girf"][0].min(axis=(0, 1)).tolist(),
        "girf_trajectory_max": arrays["girf"][0].max(axis=(0, 1)).tolist(),
        "fitted_noise_covariance_relative_frobenius_error": noise_error,
    }
    return (ny, nx), np.asarray(acs, dtype=np.complex64), arrays, bart, metadata


def orient_reference(acs, shape, reference):
    # FIRE and ISMRMRD array conventions have changed across the authors'
    # software releases. Use independent acquired ACS magnitude to select a
    # discrete axis orientation before looking at any spiral output.
    margins = tuple(((target - current) // 2, (target - current + 1) // 2)
                    for target, current in zip(shape, acs.shape[-2:], strict=True))
    padded = np.pad(acs, ((0, 0), *margins))
    coil_images = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(padded, axes=(-2, -1))), axes=(-2, -1))
    rss = np.linalg.norm(coil_images, axis=0)
    options = []
    for transpose in (False, True):
        oriented = reference.T if transpose else reference
        for row_stride in (1, -1):
            for col_stride in (1, -1):
                candidate = oriented[::row_stride, ::col_stride]
                correlation = float(np.corrcoef(candidate.ravel(), rss.ravel())[0, 1])
                options.append((correlation, transpose, row_stride, col_stride, candidate))
    ranked = sorted(options, key=lambda item: item[0], reverse=True)
    score, transpose, row_stride, col_stride, image = ranked[0]
    return image.copy(), {
        "method": "Discrete orientation chosen by acquired Cartesian ACS RSS, before spiral reconstruction",
        "transposed": transpose, "flipped_rows": row_stride == -1, "flipped_columns": col_stride == -1,
        "acs_pearson_r": score, "next_best_acs_pearson_r": ranked[1][0],
    }


def relative_l2(actual, expected):
    return float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))


def compare(shape, acs, acquisitions, reference, device, iterations, regularization):
    maps = estimate_coil_sensitivities(torch.from_numpy(acs).to(device), image_shape=shape, calibration_radius=0.12)
    execution = ExecutionConfig(device=device)
    reference = torch.from_numpy(reference).to(device)
    predictions = {}
    records = {}
    training_arms = np.arange(len(acquisitions["girf"][0])) % 5 != 4
    for label, (points, signal) in acquisitions.items():
        def build(selected):
            return NonCartesianMRI(
                shape, points[selected].reshape(-1, 2), layout="HW", backend="nufft",
                coil_sensitivities=maps, execution=execution,
            )

        def measurements(selected):
            return torch.from_numpy(signal[selected].transpose(1, 0, 2).reshape(signal.shape[1], -1)).to(device)

        fitted = build(training_arms).reconstruct(
            measurements(training_arms), iterations=iterations, regularization=regularization,
        )
        heldout = measurements(~training_arms)
        predicted = build(~training_arms).simulate(fitted)
        image = fitted.abs()
        # BART's distributed image is 16-bit with arbitrary intensity scale.
        scale = torch.sum(image * reference) / torch.sum(image.square())
        records[label] = {
            "heldout_complex_relative_l2": relative_l2(predicted, heldout),
            "bart_magnitude_relative_l2_after_global_scale": relative_l2(image * scale, reference),
            "bart_magnitude_pearson_r": float(torch.corrcoef(torch.stack((image.flatten(), reference.flatten())))[0, 1]),
        }
        predictions[label] = (image * scale).cpu().numpy()
    return records, predictions, np.flatnonzero(~training_arms).tolist()


def save_figure(path, reference, predictions):
    import matplotlib.pyplot as plt

    images = (reference, predictions["nominal"], predictions["girf"])
    titles = ("Published BART · 15 interleaves", "TacTomo nominal · 12 interleaves", "TacTomo GIRF · 12 interleaves")
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    vmax = float(np.quantile(reference, 0.995))
    for axis, image, title in zip(axes, images, titles, strict=True):
        axis.imshow(image, cmap="gray", vmin=0, vmax=vmax)
        axis.set_title(title, fontsize=10)
        axis.set_axis_off()
    figure.savefig(path, dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing downloaded Bonn files.")
    parser.add_argument("--download", action="store_true", help="Fetch and verify missing files from the pinned source.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--regularization", type=float, default=0.005)
    parser.add_argument("--figure", type=Path, help="Save the aligned comparison image (requires Matplotlib).")
    args = parser.parse_args()
    if not 1 <= args.coils <= 32 or min(args.threads, args.iterations) < 1:
        parser.error("Use 1 to 32 virtual coils, positive threads, and positive iterations.")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    shape, acs, acquisitions, reference, metadata = load_acquisition(input_files(args.directory, args.download), args.coils)
    reference, orientation = orient_reference(acs, shape, reference)
    with torch.no_grad():
        records, images, holdout = compare(shape, acs, acquisitions, reference, device, args.iterations, args.regularization)
    report = {
        "device": str(device), "source_revision": REVISION, "source_server_revision": SERVER_REVISION,
        "acquisition": metadata, "heldout_zero_based_interleaves": holdout,
        "bart_reference_orientation": orientation,
        "reconstruction": {
            "iterations": args.iterations, "regularization": args.regularization,
            "coil_calibration": "Noise-whitened Cartesian ACS with virtual coils and radius 0.12 cycles/pixel",
            "comparison": "Magnitude against BART with one intensity scale per reconstruction; no translation or warping",
        },
        "comparison": records,
    }
    if args.figure is not None:
        save_figure(args.figure, reference, images)
        report["figure"] = str(args.figure.resolve())
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
