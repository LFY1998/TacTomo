"""Validate empirical ImagingRing air profiles at held-out detector positions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import FanBeamGeometry, PhotonCountingDetector, SpectralCT, XRaySpectrum


DATA = Path(__file__).with_name("data") / "reisz_ct_heel_profiles.json"
INTERIOR_MM = (60, 260)


def _simulate_flat_field(geometry, levels, device, field=None):
    # A single placeholder bin passes relative camera intensity through the readout.
    spectrum = XRaySpectrum(energy_kev=torch.ones(1), photons=levels[:, None], field=field)
    scanner = SpectralCT(
        geometry, spectrum=spectrum, attenuation_mm_inv=torch.zeros(1, 1),
        detector=PhotonCountingDetector(), execution=ExecutionConfig(device=device, output="torch"),
        ray_chunk_size=128,
    )
    empty = torch.zeros((1, 1, *geometry.img_size_2d), device=device)
    simulated = scanner.simulate(empty)
    flat = scanner.air_scan().expand_as(simulated)
    torch.testing.assert_close(flat, simulated, atol=1e-7, rtol=1e-7)
    return flat[0, :, 0, 0, :].cpu().numpy().astype(np.float64), float((simulated - flat).abs().max())


def _metrics(error):
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mean_absolute_error": float(np.mean(np.abs(error))),
        "maximum_absolute_error": float(np.max(np.abs(error))),
    }


def _scope_report(positions, voltages, observed, calibration, holdout, models):
    errors = {name: predicted[:, holdout] - observed[:, holdout] for name, predicted in models.items()}
    return {
        "calibration_positions_mm": positions[calibration].tolist(),
        "heldout_positions_mm": positions[holdout].tolist(),
        "aggregate": {name: _metrics(error) for name, error in errors.items()},
        "per_exposure": [
            {"tube_voltage_kv": voltage, **{name: _metrics(error[index]) for name, error in errors.items()}}
            for index, voltage in enumerate(voltages)
        ],
    }


@torch.inference_mode()
def validate(data, *, device="cpu"):
    positions = np.asarray(data["lateral_position_mm"])
    voltages = [entry["tube_voltage_kv"] for entry in data["profiles"]]
    observed = np.asarray([entry["relative_intensity"] for entry in data["profiles"]], dtype=np.float64)
    if (
        not np.array_equal(positions, np.arange(0, 301, 5)) or sorted(voltages) != [60, 80, 100, 120]
        or observed.shape != (len(voltages), len(positions)) or not np.all(np.isfinite(observed) & (observed >= 0))
    ):
        raise ValueError("Expected four nonnegative Reisz profiles on the 0–300 mm grid with 5 mm spacing.")

    calibration = np.arange(positions.size) % 2 == 0
    interior = (positions >= INTERIOR_MM[0]) & (positions <= INTERIOR_MM[1])
    interpolated = np.stack([np.interp(positions, positions[calibration], curve[calibration]) for curve in observed])
    geometry = FanBeamGeometry(
        (3, 3), n_angles=3, n_detectors=len(positions), source_distance=200.0, detector_distance=100.0,
        detector_spacing=5.0, detector_offset=150.0,
    )
    piecewise, piecewise_check = _simulate_flat_field(geometry, np.ones(len(voltages)), device, interpolated[..., None])
    np.testing.assert_allclose(piecewise, interpolated, rtol=1e-7, atol=1e-7)

    checks = {"piecewise_linear": piecewise_check}
    scopes = {}
    for scope, mask in (("full_trace", np.ones_like(interior)), ("interior", interior)):
        fit = calibration & mask
        holdout = ~calibration & mask
        uniform, checks[f"uniform_{scope}"] = _simulate_flat_field(geometry, observed[:, fit].mean(axis=-1), device)
        scopes[scope] = _scope_report(
            positions, voltages, observed, fit, holdout, {"uniform": uniform, "piecewise_linear": piecewise},
        )
    return {
        "source": data["source"],
        "source_sha256": data["source_sha256"],
        "figure": data["figure"],
        "device": device,
        "torch_version": torch.__version__,
        "intensity_scale": "Fraction of the measured peak for each exposure.",
        "split": "Fit at 0, 10, ..., 300 mm and score 5, 15, ..., 295 mm within the same published scans.",
        "interior_window_mm": list(INTERIOR_MM),
        "uniform_baseline": "One constant fitted per exposure from calibration positions in each evaluated window.",
        "scope": (
            "One placeholder energy bin carries relative Lynx camera intensity through SpectralCT. "
            "Synthetic geometry indexes detector positions, and the holdout measures spatial interpolation within "
            "the same published scans. The full trace includes both field edges."
        ),
        "air_scan_vs_empty_scene_max_abs_error": checks,
        "holdout": scopes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    data = json.loads(options.data.read_text(encoding="utf-8"))
    result = json.dumps(validate(data, device=options.device), indent=2, allow_nan=False) + "\n"
    if options.output is not None:
        options.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
