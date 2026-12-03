#!/usr/bin/env python3
"""Measure OCT calibration transfer across held-out real mirror B-scans.

The recorded polygon swept-source data are from Uribe-Patarroyo et al.
A bounded HTTP range retrieves just the first polarization channel. Use
--download to stage its two repeat-group means, or --mat with a local copy
of the authors' Data/Fringes-Polygon.mat. No MATLAB or SciPy is needed.
Install matplotlib to generate the optional --figure output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.oct import OCTCalibration, OCTFFTReconstructor, fit_mirror_calibration


PAPER = "https://doi.org/10.1364/OE.26.009081"
DATA = "https://doi.org/10.6084/m9.figshare.5787840"
SOURCE = (
    "https://www.dropbox.com/scl/fo/9t22miv4mkvrf6m7m16km/AMHY-3QIZ2IzPzAeMiwzXQM"
    "?rlkey=20t8s023bqxr24zn0wmz1rspf&dl=1&preview=Data%2FFringes-Polygon.mat"
)
MAT_BYTES = 284_341_376
PREFIX_BYTES = 142_606_336
RAW_CHANNEL_SHA256 = "f0baf0b60f34e9875646ec29f5aa18832890befdffca41b0cbdc491f2861b59e"
SAMPLES, REPEATS, SCANS = 1536, 128, 301
# These are nominal gauges from the publication's 1290 nm center and 103 nm
# 3 dB bandwidth. The instrument's first and last recorded k were unpublished.
NOMINAL_WAVELENGTH_NM = (1341.5, 1238.5)
FFT_OVERSAMPLING = 8
FFT_SIZE = SAMPLES * FFT_OVERSAMPLING


def reduce_mat_prefix(stream):
    """Extract SHA-verified ch1 from the release's compressed MAT v5 struct."""
    header = stream.read(136)
    if (
        len(header) != 136 or not header.startswith(b"MATLAB 5.0 MAT-file")
        or header[126:128] != b"IM" or struct.unpack_from("<II", header, 128) != (15, 284_341_184)
    ):
        raise ValueError("Unexpected MATLAB format for the pinned Polygon mirror release")
    decoder = zlib.decompressobj()
    buffer = bytearray()
    remaining = PREFIX_BYTES - len(header)

    def take(length):
        nonlocal remaining
        while len(buffer) < length and remaining:
            block = stream.read(min(1 << 20, remaining))
            if not block:
                break
            remaining -= len(block)
            buffer.extend(decoder.decompress(block))
        if len(buffer) < length:
            raise ValueError("The bounded MAT prefix does not contain the complete ch1 array")
        data = bytes(buffer[:length])
        del buffer[:length]
        return data

    metadata = take(144)
    scan_bytes = SAMPLES * REPEATS * 4
    if (
        metadata[48:56] != b"fringes\x00" or metadata[72:80] != b"ch1\x00ch2\x00"
        or struct.unpack_from("<3I", metadata, 112) != (SAMPLES, REPEATS, SCANS)
        or struct.unpack_from("<II", metadata, 136) != (7, SCANS * scan_bytes)
    ):
        raise ValueError("The pinned Polygon mirror data have an unexpected polarization or axis layout")

    means = np.empty((SCANS, 2, SAMPLES))
    digest = hashlib.sha256()
    for scan in range(SCANS):
        block = take(scan_bytes)
        digest.update(block)
        fringes = np.frombuffer(block, "<f4").reshape(REPEATS, SAMPLES)
        means[scan, 0] = fringes[::2].mean(axis=0, dtype=np.float64)
        means[scan, 1] = fringes[1::2].mean(axis=0, dtype=np.float64)
    if digest.hexdigest() != RAW_CHANNEL_SHA256:
        raise ValueError("The raw Polygon mirror ch1 payload does not match the pinned release")
    return means, PREFIX_BYTES - remaining


def stage(cache, local_mat):
    if local_mat is not None:
        with local_mat.open("rb") as stream:
            traces, bytes_read = reduce_mat_prefix(stream)
    else:
        request = Request(SOURCE, headers={
            "Range": f"bytes=0-{PREFIX_BYTES - 1}",
            "User-Agent": "Mozilla/5.0",
        })
        with urlopen(request, timeout=60) as stream:
            expected = f"bytes 0-{PREFIX_BYTES - 1}/{MAT_BYTES}"
            if stream.status != 206 or stream.headers.get("Content-Range") != expected:
                raise OSError("The publisher's file server did not return the bounded MAT byte range")
            traces, bytes_read = reduce_mat_prefix(stream)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(cache.suffix + ".tmp")
    with temporary.open("wb") as destination:
        np.savez_compressed(destination, traces=traces, sha256=RAW_CHANNEL_SHA256, reader_bytes=bytes_read)
    temporary.replace(cache)


def load(cache):
    with np.load(cache, allow_pickle=False) as arrays:
        traces, digest, bytes_read = (arrays[key] for key in ("traces", "sha256", "reader_bytes"))
    if (
        traces.ndim != 3 or traces.shape[0] != SCANS or traces.shape[1] < 2
        or traces.shape[-1] != SAMPLES or not np.isfinite(traces).all()
        or digest.item() != RAW_CHANNEL_SHA256
    ):
        raise ValueError("Expected a reduced trace file from the pinned Polygon mirror source")
    return traces[:, :2], int(bytes_read)


def native_peak_metrics(power):
    """Locate the dominant mirror and interpolate both half-power crossings."""
    guard = 16 * FFT_OVERSAMPLING
    widths = np.empty(len(power))
    peaks = np.empty(len(power))
    for index, row in enumerate(power):
        peak = int(np.argmax(row[guard:-guard])) + guard
        half = row[peak] / 2
        lower = int(np.flatnonzero(row[:peak] <= half)[-1])
        upper = int(np.flatnonzero(row[peak + 1:] <= half)[0]) + peak + 1
        left = lower + (half - row[lower]) / (row[lower + 1] - row[lower])
        right = upper - (half - row[upper]) / (row[upper - 1] - row[upper])
        peaks[index] = peak / FFT_OVERSAMPLING
        widths[index] = (right - left) / FFT_OVERSAMPLING
    return peaks, widths


def bandwidth_reference(spectra, fitted):
    """Conditional transform limit from each held-out measured fringe envelope."""
    analytic_multiplier = np.zeros(SAMPLES)
    analytic_multiplier[0] = analytic_multiplier[SAMPLES // 2] = 1
    analytic_multiplier[1:SAMPLES // 2] = 2
    analytic = np.fft.ifft(np.fft.fft(spectra, axis=-1) * analytic_multiplier, axis=-1)
    k = np.asarray(fitted.wavenumbers)
    even = np.linspace(k[0], k[-1], SAMPLES)
    envelope = np.stack([np.interp(even, k, row) for row in np.abs(analytic)])
    ideal_power = np.abs(np.fft.rfft(envelope, n=FFT_SIZE, axis=-1)) ** 2
    output = np.empty(len(ideal_power))
    for index, row in enumerate(ideal_power):
        half = row[0] / 2
        upper = int(np.flatnonzero(row[1:] <= half)[0]) + 1
        crossing = upper - (half - row[upper]) / (row[upper - 1] - row[upper])
        output[index] = 2 * crossing / FFT_OVERSAMPLING
    return output


def quantiles(values):
    return {key: float(number) for key, number in zip(("p10", "median", "p90"), np.quantile(values, (0.1, 0.5, 0.9)))}


@torch.inference_mode()
def validate(cache, device):
    raw, bytes_read = load(cache)
    indices = np.arange(SCANS)
    train, heldout = indices[indices % 3 == 0], indices[indices % 3 != 0]
    training = raw[train, 0]
    testing = raw[heldout, 1]
    anchors = (2 * np.pi * 1e6) / np.asarray(NOMINAL_WAVELENGTH_NM)
    fitted = fit_mirror_calibration(training, wavenumber_bounds=anchors)
    nominal_k = np.linspace(*anchors, num=SAMPLES)
    curves = {
        "uniform_k": OCTCalibration(nominal_k),
        "fitted_k": OCTCalibration(fitted.wavenumbers),
        "fitted_k_and_dispersion": fitted,
    }
    reference = bandwidth_reference(testing, fitted)
    results = {
        "paper": PAPER,
        "data": DATA,
        "trace_source": "Fringes-Polygon.mat, fringes.ch1, background already subtracted",
        "raw_channel_sha256": RAW_CHANNEL_SHA256,
        "raw_mirror_channel_shape_samples_repeats_bscans": [SAMPLES, REPEATS, SCANS],
        "input_bytes_read": bytes_read,
        "train_bscans": len(train),
        "heldout_bscans": len(heldout),
        "partition": {
            "training": "B-scan indices divisible by 3, even repeat A-lines (zero-based)",
            "heldout": "remaining B-scans, odd repeat A-lines (zero-based)",
        },
        "nominal_anchor_wavelength_nm": list(NOMINAL_WAVELENGTH_NM),
        "depth_units": "native DFT bins, no independent stage depth calibration",
        "carrier_convention": "positive recorded branch with AOM carrier retained, without absolute zero-delay registration",
        "fft_window": "boxcar",
        "fft_oversampling": FFT_OVERSAMPLING,
        "relative_maximum_k_warp": float(np.max(np.abs(fitted.wavenumbers - nominal_k)) / np.ptp(nominal_k)),
        "dispersion_peak_to_peak_rad": float(np.ptp(fitted.dispersion_phase_rad)),
        "conditional_transform_limit_fwhm_bins": quantiles(reference),
        "methods": {},
    }
    arrays = {
        "train_bscan": train, "heldout_bscan": heldout,
        "native_fft_bin": np.arange(FFT_SIZE // 2) / FFT_OVERSAMPLING,
        "identical_envelope_zero_phase_fwhm_bins": reference,
        "relative_k": (np.asarray(fitted.wavenumbers) - anchors[0]) / np.ptp(anchors),
        "dispersion_phase_rad": np.asarray(fitted.dispersion_phase_rad),
    }
    config = ExecutionConfig(device=device)
    for name, calibration in curves.items():
        operator = OCTFFTReconstructor(calibration, fft_size=FFT_SIZE, window="boxcar", execution=config)
        power = operator.reconstruct(testing).abs().square().cpu().numpy()
        centers, widths = native_peak_metrics(power)
        results["methods"][name] = {
            "heldout_fwhm_bins": quantiles(widths),
            "heldout_fwhm_to_transform_limit": quantiles(widths / reference),
            "median_fwhm_bins_by_bscan_tercile": [float(np.median(group)) for group in np.array_split(widths, 3)],
            "peak_bin_range": [float(centers.min()), float(centers.max())],
        }
        arrays[f"{name}_fwhm_bins"] = widths
        arrays[f"{name}_peak_bin"] = centers
        arrays[f"{name}_power"] = (power / power.max(axis=1, keepdims=True)).astype(np.float32)
    return results, arrays


def save_figure(path, arrays):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 4.2), layout="constrained")
    width_axis, profile_axis = figure.subplots(1, 2)
    bscan = 271  # A fixed zero-based holdout position.
    row = np.flatnonzero(arrays["heldout_bscan"] == bscan).item()
    for key, label, color in (
        ("uniform_k", "Uniform k", "#5D6D7E"),
        ("fitted_k", "Fitted k", "#3377A7"),
        ("fitted_k_and_dispersion", "Fitted k + phase", "#CC6A31"),
    ):
        width_axis.plot(
            arrays["heldout_bscan"], arrays[f"{key}_fwhm_bins"],
            color=color, alpha=0.67, linewidth=1.1, label=label,
        )
        offsets = arrays["native_fft_bin"] - arrays[f"{key}_peak_bin"][row]
        visible = np.abs(offsets) <= 22
        power_db = 10 * np.log10(np.maximum(arrays[f"{key}_power"][row, visible], 1e-4))
        profile_axis.plot(offsets[visible], power_db, color=color, linewidth=1.5)

    width_axis.plot(
        arrays["heldout_bscan"], arrays["identical_envelope_zero_phase_fwhm_bins"],
        color="#252525", alpha=0.7, linewidth=1, linestyle="--", label="Same envelope, zero phase",
    )
    width_axis.set(
        xlabel="Held-out B-scan index (acquisition order)", ylabel="Half-power FWHM (native bins)",
        title="Width across held-out mirrors",
    )
    width_axis.legend(frameon=False, fontsize=8, loc="upper left")
    profile_axis.set(
        xlabel="Offset from each peak (native bins)", ylabel="Normalized power (dB)",
        ylim=(-35, 1), title=f"Measured mirror at B-scan {bscan}",
    )
    profile_axis.axhline(10 * np.log10(0.5), color="black", alpha=0.23, linewidth=0.8)
    for axis in (width_axis, profile_axis):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.18)
    figure.suptitle("Polygon swept-source OCT | measured mirror holdout", fontsize=14)
    figure.savefig(path, dpi=175, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Reduced .npz of measured ch1 mirror fringe means")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="Stage the bounded download from CBORT")
    source.add_argument("--mat", type=Path, help="Stage from the authors' original Fringes-Polygon.mat")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="Write JSON summary")
    parser.add_argument("--save-arrays", type=Path, help="Save held-out plots and calibration inputs to NPZ")
    parser.add_argument("--figure", type=Path, help="Save the measured width and point-spread comparison figure")
    args = parser.parse_args()
    if args.download or args.mat is not None:
        stage(args.cache, args.mat)
    result, arrays = validate(args.cache, args.device)
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output is not None:
        args.output.write_text(payload + "\n", encoding="utf-8")
    if args.save_arrays is not None:
        np.savez_compressed(args.save_arrays, **arrays)
    if args.figure is not None:
        save_figure(args.figure, arrays)


if __name__ == "__main__":
    main()
