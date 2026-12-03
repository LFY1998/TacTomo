#!/usr/bin/env python3
"""Reconstruct the published Walnut PCCT hydroxyapatite calibration rods.

The bounded online extraction uses about 210 MB of the two public ZIPs.
Fitting the source from the separate slab standards downloads about 21 MB more
unless --slab-source points to the extracted PMMA_AL_slabs directory.
Dependencies for reading the publisher's MATLAB tables: scipy and h5py.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import io
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

import h5py
import numpy as np
from scipy.io import loadmat
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FBPConfig, FanBeamGeometry, FlatFieldCalibration, PhotonCountingDetector,
    SpectralCT, XRaySpectrum,
)
from validate_walnut_transmission import (
    ARCHIVE, ARCHIVE_BYTES, BEAM_CENTER_ROW_COLUMN, DATASET, PROJECTION_SHAPE, SLABS,
    fit_weights, material_table, read_slab,
)

TABLE_ARCHIVE = "CalibrationTable.zip"
TABLE_BYTES = 62_505_984
VIEWS = np.rint(np.arange(64) * (1440 / 64)).astype(int) + 1
ROWS = slice(248, 260)
ACTIVE_ROWS = (2, 6, 7, 8, 9)
HAP_DIRECTORY = "CalibrationPhantomData/HAP_Phantom"
TABLE_MEMBERS = (
    "air_table_high.raw", "air_table_total.raw", "badchannelIndexAll.data", "HAP_massAttenuationCoeff.mat",
)
ZIP_HEADER = struct.Struct("<4s5H3I2H")
IMAGE_SIZE = 256
PIXEL_MM = 0.16
DETECTOR_BIN = 4
TRIM = slice(1, -2)
AIR_BINS = 85
# Disks defined on the apparent attenuation image. The publication does not give
# independent position labels for the three nominal concentrations.
ROD_CENTERS = ((75, 146), (125, 183), (178, 147))
PMMA_CONTROL = (126, 111)
NOMINAL_MG_CM3 = np.array([50, 100, 200])


def read_range(archive, size, start, end):
    request = urllib.request.Request(
        f"{DATASET}/files/{archive}?download=1",
        headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "TacTomo-data-validation"},
    )
    expected = f"bytes {start}-{end - 1}/{size}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Zenodo did not return byte range {expected}")
                payload = response.read(end - start + 1)
                if len(payload) != end - start:
                    raise OSError(f"Incomplete archive byte range {expected}")
                return payload
        except (OSError, HTTPException):
            if attempt == 3:
                raise


class RemoteZipTail(io.BytesIO):
    """Expose the bounded end of a ZIP at its original file offset."""

    def __init__(self, archive, size, tail_size):
        self.start = size - tail_size
        super().__init__(read_range(archive, size, self.start, size))

    def tell(self):
        return self.start + super().tell()

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            if offset < self.start:
                raise OSError("Requested data are outside the bounded ZIP directory range")
            offset -= self.start
        return self.start + super().seek(offset, whence)


def stage_archive(cache, archive, size, selection, path):
    with zipfile.ZipFile(path or RemoteZipTail(archive, size, min(size, 1 << 20))) as index:
        members = {entry.filename: entry for entry in index.infolist()}
        # Include the entire selected local header, name, extra field, payload
        # and optional descriptor. Never fetch the space between selected views.
        offsets = sorted([entry.header_offset for entry in members.values()] + [index.start_dir])
        ends = dict(zip(offsets, offsets[1:]))

    def extract(job):
        name, filename = job
        target = cache / filename
        if target.exists():
            return
        info = members[name]
        if path is not None:
            with zipfile.ZipFile(path) as archive_handle:
                data = archive_handle.read(name)
        else:
            payload = read_range(archive, size, info.header_offset, ends[info.header_offset])
            signature, _, flags, method, _, _, _, _, _, name_length, extra_length = ZIP_HEADER.unpack_from(payload)
            filename = payload[ZIP_HEADER.size:ZIP_HEADER.size + name_length].decode()
            if signature != b"PK\x03\x04" or flags & 1 or method not in (0, 8) or filename != name:
                raise ValueError(f"Unexpected local ZIP header for {name}")
            start = ZIP_HEADER.size + name_length + extra_length
            compressed = payload[start:start + info.compress_size]
            data = zlib.decompress(compressed, wbits=-15) if method == 8 else compressed
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                raise ValueError(f"Invalid ZIP size or CRC32 for {name}")
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("wb") as destination:
            if target.suffix == ".npy":
                row_data = np.frombuffer(data, "<u2").reshape(PROJECTION_SHAPE)[ROWS]
                np.save(destination, row_data)
            else:
                destination.write(data)
        temporary.replace(target)

    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(extract, selection.items()))


def stage(cache, phantom_archive, table_archive):
    cache.mkdir(parents=True, exist_ok=True)
    phantom = {}
    for threshold in ("High", "Total"):
        directory = f"{HAP_DIRECTORY}/{threshold}"
        phantom[f"{directory}/AcqPara.mat"] = f"{threshold}_AcqPara.mat"
        for view in VIEWS:
            filename = f"proj_{view:05d}"
            phantom[f"{directory}/{filename}.raw"] = f"{threshold}_{filename}.npy"
    table = {f"CalibrationTable/{name}": name for name in TABLE_MEMBERS}
    stage_archive(cache, ARCHIVE, ARCHIVE_BYTES, phantom, phantom_archive)
    stage_archive(cache, TABLE_ARCHIVE, TABLE_BYTES, table, table_archive)


def load_acquisition(cache):
    info = [loadmat(cache / f"{label}_AcqPara.mat", simplify_cells=True)["AcqPara"] for label in ("High", "Total")]
    fields = ("SID", "SDD", "fDetU", "fDetV", "U0", "V0", "InpRot", "objViewAngle")
    if any(not np.array_equal(info[0][field], info[1][field]) for field in fields):
        raise ValueError("The two threshold streams have different geometry or angle encoders")
    raw = np.stack([
        np.stack([np.load(cache / f"{label}_proj_{view:05d}.npy", allow_pickle=False) for view in VIEWS])
        for label in ("High", "Total")
    ]).astype(np.int32)
    flat = np.stack([
        np.fromfile(cache / f"air_table_{label}.raw", "<u2").reshape(PROJECTION_SHAPE)[ROWS]
        for label in ("high", "total")
    ]).astype(np.int32)
    bad = np.zeros(np.prod(PROJECTION_SHAPE), dtype=bool)
    bad[np.fromfile(cache / "badchannelIndexAll.data", "<f4").astype(int) - 1] = True
    bad = bad.reshape(PROJECTION_SHAPE)[ROWS]
    return info[0], raw[..., ACTIVE_ROWS, :], flat[..., ACTIVE_ROWS, :], bad[list(ACTIVE_ROWS)]


def prepare_detector(raw, flat, bad):
    """Pool valid measured cells in raw counts and the corresponding flat."""
    valid_raw = ((raw > 5) & (raw < 4090)).all(axis=0)
    valid_flat = ((flat > 5) & (flat < 4090)).all(axis=0)
    observed = np.stack((raw[1] - raw[0], raw[0]))
    open_beam = np.stack((flat[1] - flat[0], flat[0]))
    good = (~bad & valid_flat)[None, None] & valid_raw[None]
    good = good & (observed > 5) & (open_beam[:, None] > 5)

    def pool(values):
        cells = values[..., TRIM]
        return cells.reshape(*cells.shape[:-1], -1, DETECTOR_BIN).sum(axis=(-3, -1))

    counts = pool(np.where(good, observed, 0)).astype(np.float64)
    air = pool(np.where(good, open_beam[:, None], 0)).astype(np.float64)
    measured = air > 0
    columns = np.arange(air.shape[-1])
    for bin_index, view in np.argwhere(~measured.all(axis=-1)):
        valid = measured[bin_index, view]
        if valid.sum() < 2:
            raise ValueError("Too few measured detector groups for interpolation")
        for array in (counts, air):
            ray = array[bin_index, view]
            ray[~valid] = np.interp(columns[~valid], columns[valid], ray[valid])
    # The outer bins are outside this phantom; normalize source drift from the
    # air monitor at each angle while retaining the actual measured signal.
    transmission = counts / air
    outboard = np.r_[0:AIR_BINS, air.shape[-1] - AIR_BINS:air.shape[-1]]
    drift = np.nanmedian(np.where(measured[..., outboard], transmission[..., outboard], np.nan), axis=-1)
    if not np.isfinite(drift).all() or (drift <= 0).any():
        raise ValueError("Missing positive open-beam air monitor")
    return counts, air * drift[..., None], measured, drift, float(good.mean())


def calibrated_scans(cache, slab_source):
    standards = SLABS[:7]  # Open beam and six pure-material thicknesses.
    roi = tuple(slice(center - 16, center + 17) for center in BEAM_CENTER_ROW_COLUMN)
    with ThreadPoolExecutor(max_workers=4) as workers:
        counts = np.stack(list(workers.map(lambda slab: read_slab(slab, slab_source, roi), standards)))
    good = ((counts > 5) & (counts < 4090)).all(axis=(0, 1))
    if not good.any():
        raise ValueError("No valid common detector pixels in the slab calibration ROI")
    means = torch.from_numpy(counts[..., good].mean(axis=-1))
    paths = torch.tensor([row[:2] for row in standards[1:]], dtype=torch.float64)
    energy = torch.arange(15.0, 81.0, dtype=torch.float64)
    coefficients = material_table(energy.numpy())
    fits = {
        model: fit_weights(energy, paths, coefficients, (means / means[0])[1:, :2], model)
        for model in ("monoenergy", "effective_polychromatic")
    }
    with h5py.File(cache / "HAP_massAttenuationCoeff.mat") as table:
        hap = table["HA_massAttenuationCoeff"][:].reshape(-1)[14:80]
    attenuation = torch.stack((coefficients[0], torch.from_numpy(hap / 10)))
    return energy, attenuation, fits


def geometry(info, views, detector_count):
    angles = np.unwrap(info["objViewAngle"][VIEWS[views] - 1])
    step = 2 * np.pi / angles.size
    first = float(np.mean(angles - np.arange(angles.size) * step))
    pitch = float(info["fDetU"])
    columns = np.arange(PROJECTION_SHAPE[-1])[TRIM]
    peak_error = np.max(np.abs(angles - (first + np.arange(angles.size) * step)))
    return FanBeamGeometry(
        image_size=IMAGE_SIZE, n_angles=angles.size, n_detectors=detector_count,
        source_distance=info["SID"], detector_distance=info["SDD"] - info["SID"],
        detector_spacing=DETECTOR_BIN * pitch,
        detector_offset=(columns.mean() - (info["U0"] - 1)) * pitch,
        angle_range=(first, first + 2 * np.pi), pixel_size=PIXEL_MM,
    ), float(np.rad2deg(peak_error))


def scanner(acquisition, energy, attenuation, weights, device):
    incident = weights.sum(dim=0)
    return SpectralCT(
        acquisition, spectrum=XRaySpectrum(energy_kev=energy, photons=incident[None]),
        attenuation_mm_inv=attenuation,
        detector=PhotonCountingDetector(response=weights / torch.where(incident > 0, incident, 1)),
        reconstruction=FBPConfig(filter_type="hann"), execution=ExecutionConfig(device=device),
    )


def regions(maps):
    row, column = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]

    def summarize(center):
        mask = (row - center[0]) ** 2 + (column - center[1]) ** 2 <= 8**2
        hap = maps[1, mask] * 1000
        return {
            "center_row_column": list(center),
            "pixels": int(mask.sum()),
            "pmma_equivalent_mean": float(maps[0, mask].mean()),
            "hap_mean_mg_cm3": float(hap.mean()),
            "hap_spatial_sd_mg_cm3": float(hap.std()),
        }

    rods = sorted((summarize(center) for center in ROD_CENTERS), key=lambda rod: rod["hap_mean_mg_cm3"])
    for rod, nominal in zip(rods, NOMINAL_MG_CM3):
        rod["rank_matched_nominal_mg_cm3"] = int(nominal)
        rod["error_mg_cm3"] = rod["hap_mean_mg_cm3"] - nominal
    return {"rods": rods, "pmma_holder_control": summarize(PMMA_CONTROL)}


@torch.inference_mode()
def validate(cache, slab_source, device, iterations):
    info, raw, flat, bad = load_acquisition(cache)
    counts, air, valid, drift, native_cell_fraction = prepare_detector(raw, flat, bad)
    energy, attenuation, fits = calibrated_scans(cache, slab_source)
    n_views, n_detectors = counts.shape[1:]
    full = np.arange(n_views)
    train, test = full[::2], full[1::2]
    acquisitions = [geometry(info, idx, n_detectors) for idx in (full, train, test)]
    output = {
        "dataset": DATASET,
        "view_numbers_one_based": VIEWS.tolist(),
        "training_position": "even zero-based indices in the selected set",
        "heldout_position": "odd zero-based indices in the selected set",
        "encoder_max_absolute_uniform_grid_error_deg": [error for _, error in acquisitions],
        "raw_rows_one_based": [ROWS.start + i + 1 for i in ACTIVE_ROWS],
        "detector_columns_per_bin": DETECTOR_BIN,
        "native_detector_usable_cell_fraction": native_cell_fraction,
        "pooled_detector_usable_ray_fraction": float(valid.mean()),
        "per_view_air_scale_median_by_low_high_bin": np.median(drift, axis=1).tolist(),
        "geometry": {key: float(info[key]) for key in ("SID", "SDD", "fDetU", "fDetV", "U0", "V0", "InpRot")},
        "roi_basis": "PMMA and HAP; reference concentrations rank matched, no published spatial labels",
        "covariance": "model-based Poisson plug-in on measured exclusive low/high counts",
        "methods": {},
    }
    images = {}
    row, col = torch.meshgrid(*(torch.arange(IMAGE_SIZE) for _ in range(2)), indexing="ij")
    # Clip negative FBP coefficients and mask exterior streaks before applying
    # the nonnegative physical model to predict held-out measurements.
    support = sum((index - (IMAGE_SIZE - 1) / 2).square() for index in (row, col)) <= (15.5 / PIXEL_MM) ** 2
    obj_pixels = np.abs(
        (np.arange(n_detectors) - (n_detectors - 1) / 2) * acquisitions[0][0].detector_spacing
        + acquisitions[0][0].detector_offset
    ) < 65.0
    use = valid[:, test] & obj_pixels

    def reconstruct(operator, views, weighted):
        data = torch.from_numpy(counts[:, views][None, None].astype(np.float32))
        calibration = FlatFieldCalibration(flat=air[:, views][None])
        covariance = None
        if weighted:
            variance = torch.from_numpy(np.maximum(counts[:, views], 1)).movedim(0, -1)
            covariance = torch.diag_embed(variance)
        result = operator.reconstruct_materials(
            data, calibration=calibration, iterations=iterations, count_covariance=covariance,
        )
        return result.cpu()

    for model, weighted in (
        ("monoenergy", False),
        ("effective_polychromatic", False),
        ("effective_polychromatic", True),
    ):
        weights = fits[model]
        name = f"{model}_poisson_proxy" if weighted else model
        full_scanner, train_scanner, test_scanner = (
            scanner(acquisition, energy, attenuation, weights, device) for acquisition, _ in acquisitions
        )
        maps = reconstruct(full_scanner, full, weighted)[0].numpy()
        fit = reconstruct(train_scanner, train, weighted).clamp_min_(0) * support
        predicted = test_scanner.simulate(fit)[0, 0].cpu().numpy()
        difference = predicted - counts[:, test] / air[:, test]
        output["methods"][name] = {
            "effective_energy_kev_by_low_high_bin": (weights @ energy).tolist(),
            **regions(maps),
            "heldout_transmission_rmse_percentage_points": [
                float(100 * np.sqrt(np.mean(channel[valid_channel] ** 2)))
                for channel, valid_channel in zip(difference, use)
            ],
            "heldout_raw_rmse_summed_counts": [
                float(np.sqrt(np.mean(channel[valid_channel] ** 2)))
                for channel, valid_channel in zip(difference * air[:, test], use)
            ],
            "heldout_measured_rays_by_low_high_bin": use.sum(axis=(1, 2)).tolist(),
        }
        images[name] = maps
    return output, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true", help="Stage selected members from public ZIP byte ranges")
    parser.add_argument("--phantom-archive", type=Path, help="Local CalibrationPhantomData.zip")
    parser.add_argument("--table-archive", type=Path, help="Local CalibrationTable.zip")
    parser.add_argument("--slab-source", type=Path, help="Extracted PMMA_AL_slabs directory or local phantom ZIP")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-arrays", type=Path, help="Save the material images in NPZ format")
    args = parser.parse_args()
    if args.download or args.phantom_archive or args.table_archive:
        stage(args.cache, args.phantom_archive, args.table_archive)
    summary, images = validate(args.cache, args.slab_source or args.phantom_archive, args.device, args.iterations)
    payload = json.dumps(summary, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    if args.save_arrays:
        np.savez_compressed(args.save_arrays, **images)


if __name__ == "__main__":
    main()
