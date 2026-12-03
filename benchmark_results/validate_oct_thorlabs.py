"""Compare calibrated TacTomo OCT with a saved independent vendor B-scan.

Use TU Delft's silicadiffusion.oct (17.7 MB) or octbscan.oct (48.1 MB):
https://github.com/KaLKMaNLaB/optical-coherence-tomography/tree/e51b172129fa586ba89dbddb339cd97a93dca054/octprocessingsoftware/datademo

The .oct archive includes raw camera data and the same acquisition processed
by ThorImageOCT. The vendor reference uses proprietary NFFT2 and image field
correction. The repeated scan also uses the vendor B-scan cross-correlation.
TacTomo uses linear k resampling and averages repeated power without shifts.
Neither image is registered to the other. The data do not establish absolute
sample reflectivity, optical carrier phase, or clinical performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import torch

from tactomo.core import ExecutionConfig
from tactomo.oct import OCTCalibration, OCTFFTReconstructor


SOURCE = (
    "https://raw.githubusercontent.com/KaLKMaNLaB/optical-coherence-tomography/"
    "e51b172129fa586ba89dbddb339cd97a93dca054/octprocessingsoftware/datademo/"
)
RELEASED_SCANS = {
    "06426f2c75d5ef6cc65e0519e4971cf96e34e7f1481ec5efd58deac3de9b788a": "silicadiffusion.oct",
    "39fecb7983171ee6654463a776491c6a695ff333e9cff39e319e143b66335087": "octbscan.oct",
}


def read_oct(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    with zipfile.ZipFile(path) as archive:
        names = {name.replace("\\", "/"): name for name in archive.namelist()}
        header = ET.fromstring(archive.read("Header.xml"))
        if (
            header.findtext("MetaInfo/AcquisitionMode") != "Mode2D"
            or header.findtext("Image/AxisOrder") != "ZXYT"
            or header.findtext("Instrument/RawDataIsSigned") != "False"
        ):
            raise ValueError("Expected a 2D unsigned acquisition in Thorlabs ZXYT order.")

        def read_array(name, dtype):
            return np.frombuffer(archive.read(names[name.replace("\\", "/")]), dtype=dtype)

        entries = header.findall("DataFiles/DataFile")
        depth_count = int(header.findtext("Image/SizePixel/SizeZ"))
        line_count = int(header.findtext("Image/SizePixel/SizeX"))
        spacing_depth = float(header.findtext("Image/SizeReal/SizeZ")) / depth_count
        spacing_lateral = float(header.findtext("Image/SizeReal/SizeX")) / line_count
        index = float(header.findtext("Acquisition/RefractiveIndex"))
        central_wavelength_nm = float(header.findtext("Instrument/CentralWavelength"))
        scale = float(header.findtext("Instrument/BinaryToElectronCountScaling"))
        electron_floor = float(header.findtext("Processing/ElectronFloor"))
        chirp = read_array("data/Chirp.data", "<f4").astype(np.float64)
        offset = read_array("data/OffsetErrors.data", "<f4").astype(np.float64)
        saved_reference = read_array("data/ApodizationSpectrum.data", "<f4").astype(np.float64)
        vendor = read_array("data/Intensity.data", "<f4").reshape(line_count, depth_count)

        raw_frames = []
        reference_frames = []
        for entry in entries:
            if entry.get("Type") != "Raw":
                continue
            size = (int(entry.attrib["SizeX"]), int(entry.attrib["SizeZ"]))
            if entry.get("BytesPerPixel") != "2" or size[1] != chirp.size:
                raise ValueError("Expected 16-bit camera data matching the chirp calibration.")
            spectra = read_array(entry.text, "<u2").reshape(size)
            apo_first, apo_last = (int(entry.attrib[f"ApoRegion{edge}0"]) for edge in ("Start", "End"))
            scan_first, scan_last = (int(entry.attrib[f"ScanRegion{edge}0"]) for edge in ("Start", "End"))
            if not (0 <= apo_first < apo_last <= scan_first < scan_last <= size[0]):
                raise ValueError("Expected distinct nonempty reference and sample regions.")
            if scan_last - scan_first != line_count:
                raise ValueError("Raw data and stored reconstruction have different lateral grids.")
            reference_frames.append(spectra[apo_first:apo_last])
            raw_frames.append(spectra[scan_first:scan_last])

        if not raw_frames or chirp.size != 2 * depth_count or not np.all(np.diff(chirp) > 0):
            raise ValueError("Expected at least one frame and an increasing camera-to-k chirp.")
        if (chirp[0], chirp[-1]) != (0, chirp.size - 1):
            raise ValueError("Expected chirp calibrated to integer output nodes spanning the detector.")

    source_name = RELEASED_SCANS.get(digest.hexdigest())
    metadata = {
        "archive_sha256": digest.hexdigest(),
        "archive_source": SOURCE + source_name if source_name else None,
        "instrument": header.findtext("Instrument/Model"),
        "reference_reconstruction_software": header.findtext("MetaInfo/OriginalSoftwareVer"),
        "reference_transform": header.findtext("Processing/FFTType"),
        "reference_image_field_correction": header.findtext("Processing/ImageFieldCorrection") == "True",
        "reference_repeated_scan_correlation": header.findtext("Processing/BScanCrossCorrelation") == "True",
        "reference_dispersion_correction": header.findtext("Processing/DispersionCompensation") == "True",
        "reference_oversampling": float(header.findtext("Processing/FFTOversampling")),
        "central_wavelength_nominal_nm": central_wavelength_nm,
        "refractive_index_header": index,
        "adc_bit_depth": int(header.findtext("Instrument/BitDepth")),
        "count_to_electrons": scale,
        "apodization_electron_floor": electron_floor,
        "a_line_rate_hz": float(header.findtext("Instrument/CameraLineRate")),
        "axial_spacing_mm": spacing_depth,
        "nominal_lateral_spacing_mm": spacing_lateral,
        "raw_frame_count": len(raw_frames),
        "raw_frame_shape_x_k": list(raw_frames[0].shape),
        "camera_reference_lines_per_frame": [len(frame) for frame in reference_frames],
        "vendor_frame_shape_x_z": list(vendor.shape),
        "saved_reference_vs_first_raw_reference_rms_electrons": float(
            np.sqrt(np.mean((saved_reference - reference_frames[0].mean(axis=0) * scale) ** 2))
        ),
    }
    # Chirp identifies relative wavenumber, and the calibrated axial grid sets
    # its scale via z_i = π i / (n N Δk). The optics report only the nominal
    # central wavelength, so the absolute carrier is an explicit convention.
    delta_k = math.pi / (index * chirp.size * spacing_depth)
    center_k = math.tau * 1e6 / central_wavelength_nm
    wavenumbers = center_k + (chirp - (chirp.size - 1) / 2) * delta_k
    return raw_frames, reference_frames, vendor, offset, chirp, wavenumbers, metadata


def reconstruct(path, device, dtype):
    raw, references, vendor, offset, chirp, wavenumbers, metadata = read_oct(path)
    count = chirp.size
    positions = np.arange(count, dtype=np.float64)
    uniform = np.linspace(wavenumbers[0], wavenumbers[-1], count)
    depth = positions[: count // 2] * metadata["axial_spacing_mm"]
    carrier = np.exp(-2j * wavenumbers[0] * metadata["refractive_index_header"] * depth)
    powers = np.zeros((2, *vendor.shape), dtype=np.float64)
    errors = []
    for frame, reference in zip(raw, references):
        scale = metadata["count_to_electrons"]
        spectrum = reference.mean(axis=0) * scale - offset
        signal = frame * scale - offset
        # ThorImageOCT documents this window in detector pixel order.
        # Preweight the measured samples and the measured background alike so
        # the TacTomo k-space stage calls the public API with a boxcar.
        weight = np.hanning(count) / np.maximum(spectrum, metadata["apodization_electron_floor"])
        weighted_signal = torch.as_tensor(signal * weight, device=device, dtype=dtype)
        for i, grid in enumerate((wavenumbers, uniform)):
            calibration = OCTCalibration(grid, background=spectrum * weight,
                                         refractive_index=metadata["refractive_index_header"])
            module = OCTFFTReconstructor(calibration, window="boxcar", execution=ExecutionConfig(device=device))
            image = module.reconstruct(weighted_signal).cpu().numpy()
            if image.shape != vendor.shape:
                raise ValueError(f"Expected reconstruction shape {vendor.shape}, got {image.shape}.")
            if not np.allclose(module.depths_mm.cpu().numpy(), depth, rtol=1e-10, atol=1e-12):
                raise ValueError("TacTomo and the metadata specify different depth grids.")
            powers[i] += np.abs(image.astype(np.complex128)) ** 2
            if i == 0:
                sample = slice(None, None, 16)
                centered = (signal[sample] - spectrum) * weight
                interpolated = np.stack([np.interp(positions, chirp, line) for line in centered])
                oracle = (np.fft.rfft(interpolated)[:, : count // 2] / count) * carrier
                errors.append(float(np.linalg.norm(image[sample] - oracle) / np.linalg.norm(oracle)))

    # Incoherent power averaging is appropriate for repeated OCT magnitude
    # data. The vendor may apply additional repeat alignment before averaging.
    calibrated, linear_pixel = 10 * np.log10(np.maximum(powers / len(raw), 1e-24))
    metadata["wavenumber_step_rad_per_mm"] = float(uniform[1] - uniform[0])
    metadata["oracle_max_complex_relative_l2"] = max(errors)
    return calibrated, linear_pixel, vendor, metadata


def block_mean(image, size):
    x, z = (length // size for length in image.shape)
    return image[: x * size, : z * size].reshape(x, size, z, size).mean(axis=(1, 3))


def compare(image, vendor, spacing):
    start = vendor.shape[1] // 32
    stop = vendor.shape[1] - start
    crop = slice(start, stop)
    image, vendor = image[:, crop].astype(np.float64), vendor[:, crop].astype(np.float64)
    peak_diff_um = (np.argmax(image, axis=1) - np.argmax(vendor, axis=1)) * spacing * 1e3
    coarse = block_mean(image, 9)
    coarse_vendor = block_mean(vendor, 9)
    strong = coarse > np.quantile(coarse, 0.95)
    strong_vendor = coarse_vendor > np.quantile(coarse_vendor, 0.95)
    return {
        "compared_depth_bounds_mm": [start * spacing, (stop - 1) * spacing],
        "compared_pixels": int(image.size),
        "pixelwise_db_correlation": float(np.corrcoef(image.ravel(), vendor.ravel())[0, 1]),
        "nine_pixel_block_mean_db_correlation": float(np.corrcoef(coarse.ravel(), coarse_vendor.ravel())[0, 1]),
        "nine_pixel_block_brightest_5pct_intersection_over_union": float(
            (strong & strong_vendor).sum() / (strong | strong_vendor).sum()
        ),
        "median_signed_dominant_peak_difference_um": float(np.median(peak_diff_um)),
        "median_absolute_dominant_peak_difference_um": float(np.median(np.abs(peak_diff_um))),
        "p95_absolute_dominant_peak_difference_um": float(np.quantile(np.abs(peak_diff_um), 0.95)),
    }


def write_figure(path, calibrated, baseline, vendor, metadata):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True, sharey=True, layout="constrained")
    x, z = vendor.shape
    extent = (0, x * metadata["nominal_lateral_spacing_mm"], z * metadata["axial_spacing_mm"], 0)
    for ax, image, title in zip(axes, (vendor, calibrated, baseline),
                                ("ThorImageOCT reference", "TacTomo, calibrated k", "TacTomo, linear pixel baseline")):
        display_max = np.quantile(image[:, z // 32 : -z // 32], 0.999)
        plot = ax.imshow(image.T - display_max, cmap="gray", vmin=-42, vmax=0, extent=extent, aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("Nominal lateral coordinate (mm)")
    axes[0].set_ylabel("Air-equivalent depth (mm)")
    fig.colorbar(plot, ax=axes, label="dB relative to image 99.9th percentile")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path, help="Vendor .oct archive from the pinned TU Delft release.")
    parser.add_argument("--device", default="cpu", help="TacTomo compute device, e.g. cpu or cuda:0.")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    parser.add_argument("--figure", type=Path, help="Optional reconstruction comparison image.")
    args = parser.parse_args()
    started = time.perf_counter()
    calibrated, linear_pixel, vendor, metadata = reconstruct(args.archive, args.device, getattr(torch, args.dtype))
    spacing = metadata["axial_spacing_mm"]
    report = {
        "acquisition": metadata,
        "device": args.device,
        "dtype": args.dtype,
        "calibrated": compare(calibrated, vendor, spacing),
        "linear_pixel_baseline": compare(linear_pixel, vendor, spacing),
    }
    if args.figure:
        write_figure(args.figure, calibrated, linear_pixel, vendor, metadata)
    report["elapsed_s"] = time.perf_counter() - started
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
