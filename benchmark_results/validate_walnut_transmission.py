"""Fit spectral CT transmission on pure slabs and validate on held-out mixtures.

The data are the PMMA/aluminum slab pairs from Zhou et al.'s walnut PCCT
release. Supply the local CalibrationPhantomData.zip or the extracted
PMMA_AL_slabs directory. With no input path, fetch the same selected members
using HTTP byte ranges from the pinned release.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FlatFieldCalibration,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
    fit_spectral_response,
)


DATASET = "https://zenodo.org/records/17328375"
ARCHIVE = "CalibrationPhantomData.zip"
ARCHIVE_BYTES = 9_230_791_362
SLAB_DIRECTORY = "CalibrationPhantomData/PMMA_AL_slabs"
PROJECTION_SHAPE = (505, 2063)
PROJECTION_BYTES = 2 * np.prod(PROJECTION_SHAPE)
# Acquisition file U0=982.87115, V0=254.30014 in MATLAB pixel coordinates.
BEAM_CENTER_ROW_COLUMN = (253, 982)
FRAME_BYTES = struct.Struct("<4s5H3I2H")
TRAILER_BYTES = struct.Struct("<4sIII")
# PMMA and aluminum thickness in mm, archive [start, end), and high/total CRC32.
# Order is open beam, six single-material standards, and three held-out mixtures.
SLABS = (
    (0, 0, 4598169903, 4601247470, 0x4E27773D, 0xA2C88FF5),
    (5, 0, 4730138200, 4733179286, 0xFFBB9688, 0xC28EF013),
    (20, 0, 4666904610, 4669817571, 0x6140553C, 0x69934A8B),
    (40, 0, 4710006031, 4712689633, 0x538348A6, 0x9E4C1C4A),
    (0, 0.5, 4601247583, 4604291041, 0xADA95B9F, 0x46D1B89C),
    (0, 2, 4610269175, 4613210767, 0x27D90DD1, 0x485F5C98),
    (0, 5, 4618915079, 4621671225, 0xD6E0142B, 0xF1D49858),
    (10, 1, 4627638150, 4630565490, 0x80E73ADD, 0xB87E34B5),
    (20, 3, 4681072838, 4683759645, 0xCF4A60E4, 0x55F18033),
    (30, 4, 4705094021, 4707587155, 0xFA3D0A4E, 0x039606B5),
)


def read_range(start, stop):
    request = urllib.request.Request(
        f"{DATASET}/files/{ARCHIVE}?download=1",
        headers={"Range": f"bytes={start}-{stop - 1}", "User-Agent": "TacTomo-data-validation"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                expected_range = f"bytes {start}-{stop - 1}/{ARCHIVE_BYTES}"
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise OSError("Zenodo did not serve the selected archive byte range")
                payload = response.read(stop - start + 1)
                if len(payload) != stop - start:
                    raise OSError("Incomplete ZIP byte range")
                return payload
        except (OSError, HTTPException):
            if attempt == 2:
                raise


def decode_frame(payload, offset, name, checksum):
    signature, _, flags, method, _, _, _, _, _, name_size, extra_size = FRAME_BYTES.unpack_from(payload, offset)
    name_start = offset + FRAME_BYTES.size
    name_end = name_start + name_size
    if signature != b"PK\x03\x04" or flags != 8 or method != 8 or payload[name_start:name_end] != name.encode():
        raise ValueError(f"Unexpected header for {name}")
    compressed = payload[name_end + extra_size:]
    decoder = zlib.decompressobj(-15)
    raw = decoder.decompress(compressed, int(PROJECTION_BYTES) + 1)
    if not decoder.eof:
        raise ValueError(f"Invalid deflate member for {name}")
    encoded = len(compressed) - len(decoder.unused_data)
    trailer = TRAILER_BYTES.unpack_from(decoder.unused_data)
    if trailer != (b"PK\x07\x08", checksum, encoded, PROJECTION_BYTES):
        raise ValueError(f"Unexpected ZIP checksum or member size for {name}")
    return raw, name_end + extra_size + encoded + TRAILER_BYTES.size


def read_slab(specification, source, roi):
    pmma, aluminum, start, stop, high_crc, total_crc = specification
    frame_names = [f"PMMA_{pmma}_AL_{aluminum}/proj_{channel}.raw" for channel in ("high", "total")]
    if source is None:
        payload = read_range(start, stop)
        first, offset = decode_frame(payload, 0, f"{SLAB_DIRECTORY}/{frame_names[0]}", high_crc)
        second, offset = decode_frame(payload, offset, f"{SLAB_DIRECTORY}/{frame_names[1]}", total_crc)
        if offset != len(payload):
            raise ValueError("Unexpected bytes after the selected raw pair")
        frames = (first, second)
    elif source.is_dir():
        frames = [(source / name).read_bytes() for name in frame_names]
    else:
        with zipfile.ZipFile(source) as archive:
            frames = [archive.read(f"{SLAB_DIRECTORY}/{name}") for name in frame_names]
    for raw, name, checksum in zip(frames, frame_names, (high_crc, total_crc)):
        if len(raw) != PROJECTION_BYTES or zlib.crc32(raw) != checksum:
            raise ValueError(f"Invalid size or CRC32 for {name}")
    high, total = (
        np.frombuffer(raw, dtype="<u2").reshape(PROJECTION_SHAPE)[roi].astype(np.int32)
        for raw in frames
    )
    return np.stack((total - high, high, total))


def material_table(energies):
    # NIST mass attenuation coefficients in cm²/g and nominal densities in g/cm³.
    knots = (15, 20, 30, 40, 50, 60, 80)
    mass_coefficients = [
        (1.101, 0.5714, 0.3032, 0.2350, 0.2074, 0.1924, 0.1751),
        (7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018),
    ]
    densities = np.array((1.190, 2.699))
    interpolated = np.stack([
        np.exp(np.interp(np.log(energies), np.log(knots), np.log(coefficients)))
        for coefficients in mass_coefficients
    ])
    return torch.from_numpy(interpolated * (densities[:, None] / 10))


def fit_weights(energies, paths, attenuation, observed, model):
    weights = torch.zeros((2, len(energies)), dtype=torch.float64)
    bands = (energies < 30, energies >= 30)
    for channel, supported in enumerate(bands):
        active = torch.ones_like(supported) if model == "effective_polychromatic" else supported
        coefficients = attenuation[:, active]
        if model == "monoenergy":
            design = torch.exp(-(paths @ coefficients))
            winner = (design - observed[:, channel, None]).square().mean(dim=0).argmin()
            weights[channel, active.nonzero().flatten()[winner]] = 1
        else:
            weights[channel, active] = fit_spectral_response(
                paths, coefficients, observed[:, channel], regularization=1e-6, iterations=4000
            )
    return weights


def make_scanner(energies, attenuation, weights, air):
    detected_flux = weights * air[:, None]
    incident = detected_flux.sum(dim=0)
    efficiency = detected_flux / torch.where(incident > 0, incident, 1)
    # One voxel covers each complete uniform material sample path.
    pixel_mm = 50
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 2, 1, pixel_size=pixel_mm),
        spectrum=XRaySpectrum(energy_kev=energies, photons=incident[None]),
        attenuation_mm_inv=attenuation,
        detector=PhotonCountingDetector(response=efficiency),
        execution=ExecutionConfig(device="cpu"),
    )
    return scanner, detected_flux, pixel_mm


def assess_model(energies, attenuation, paths, signals, training, model):
    air = signals[0, :2]
    normalized = signals / signals[0]
    weights = fit_weights(energies, paths[training], attenuation, normalized[training, :2], model)
    scanner, detected_flux, pixel_mm = make_scanner(energies, attenuation, weights, air)
    scene = (paths / pixel_mm).reshape(-1, 2, 1, 1)
    predicted = scanner.simulate(scene)[:, 0, :, 0, 0].to(torch.float64)
    independent = torch.exp(-(paths @ attenuation)) @ detected_flux.T
    torch.testing.assert_close(predicted, independent, rtol=3e-6, atol=1e-7)
    # The total counter is the sum of the two exclusive bins and adds no independent channel.
    all_counts = torch.cat((predicted, predicted.sum(dim=-1, keepdim=True)), dim=-1)
    transmission = all_counts / signals[0]
    residual = transmission - normalized
    heldout = slice(training.stop, None)
    observed_counts = signals[heldout, :2, None, None][:, None].expand(-1, -1, -1, 2, -1)
    recovered = scanner.decompose_material_paths(
        observed_counts, iterations=30, calibration=FlatFieldCalibration(flat=air[:, None, None])
    )[:, :, 0, 0]
    absolute_path_error = (recovered - paths[heldout]).abs()
    jacobian = torch.einsum(
        "ne,ke,me->nkm", torch.exp(-(paths[heldout] @ attenuation)), weights, attenuation
    )
    singular_values = torch.linalg.svdvals(jacobian)
    return {
        "mean_effective_energy_kev_by_exclusive_bin": (weights @ energies).tolist(),
        "fitted_weight_below_30_kev_by_exclusive_bin": weights[:, energies < 30].sum(dim=-1).tolist(),
        "training_transmission_rmse_percentage_points": (100 * residual[training].square().mean(dim=0).sqrt()).tolist(),
        "heldout_transmission_rmse_percentage_points": (100 * residual[heldout].square().mean(dim=0).sqrt()).tolist(),
        "heldout_predicted_transmission": transmission[heldout].tolist(),
        "heldout_recovered_path_lengths_mm": recovered.tolist(),
        "heldout_mae_mm": absolute_path_error.mean(dim=0).tolist(),
        "heldout_transmission_jacobian_condition_number": (singular_values[:, 0] / singular_values[:, 1]).tolist(),
    }


@torch.inference_mode()
def validate(source, roi_side):
    half = roi_side // 2
    roi = tuple(slice(center - half, center + half + 1) for center in BEAM_CENTER_ROW_COLUMN)
    if source is None:
        with ThreadPoolExecutor(max_workers=4) as workers:
            raw_slabs = list(workers.map(lambda slab: read_slab(slab, source, roi), SLABS))
    else:
        raw_slabs = [read_slab(slab, source, roi) for slab in SLABS]
    counters = np.stack(raw_slabs)
    paths = torch.tensor([row[:2] for row in SLABS], dtype=torch.float64)
    first_mixture = 1 + int(((paths[1:] == 0).sum(dim=1) == 1).sum())
    training = slice(1, first_mixture)
    valid = (counters > 5) & (counters < 4090)
    usable = valid[:first_mixture].all(axis=(0, 1))
    if not usable.any() or not valid[first_mixture:, :, usable].all():
        raise ValueError("The training ROI has no common usable measured pixels across the selected standards")
    means = torch.from_numpy(counters[:, :, usable].mean(axis=-1))
    energies = torch.arange(15.0, 81.0, dtype=torch.float64)
    attenuation = material_table(energies.numpy())
    return {
        "dataset": DATASET,
        "archive": ARCHIVE,
        "archive_member_crc32_verified": True,
        "raw_detector_shape": list(PROJECTION_SHAPE),
        "roi_row_col_zero_based_end_exclusive": [[axis.start, axis.stop] for axis in roi],
        "usable_detector_pixels": int(usable.sum()),
        "raw_roi_pixels": roi_side**2,
        "calibration_metadata": {
            "tube_kvp": 80,
            "source_to_detector_mm": 324.5356,
            "photon_count_thresholds_kev": [15, 30],
            "aluminum_filtration_mm": 0.5,
        },
        "material_order": ["PMMA", "aluminum"],
        "counter_order": ["total_minus_high", "high", "total"],
        "open_beam_counts_per_pixel": means[0].tolist(),
        "training_path_lengths_mm": paths[training].tolist(),
        "heldout_path_lengths_mm": paths[first_mixture:].tolist(),
        "heldout_observed_transmission": (means[first_mixture:] / means[0]).tolist(),
        "models": {
            model: assess_model(energies, attenuation, paths, means, training, model)
            for model in ("monoenergy", "nominal_band_polychromatic", "effective_polychromatic")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Local calibration ZIP or PMMA_AL_slabs directory")
    parser.add_argument("--roi-side", type=int, default=65, help="Width of the odd, square central detector region")
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this file")
    args = parser.parse_args()
    if not 1 <= args.roi_side <= 501 or args.roi_side % 2 != 1:
        parser.error("The ROI side must be an odd integer between 1 and 501")
    result = json.dumps(validate(args.source, args.roi_side), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
