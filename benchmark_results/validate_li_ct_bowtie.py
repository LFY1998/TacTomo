"""Calibrate the GE body bowtie at two voltages and predict held-out transmissions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    BowtieFilter,
    EnergyIntegratingDetector,
    FanBeamGeometry,
    SpectralCT,
    XRayFilter,
    XRaySpectrum,
    fit_bowtie_profiles,
)


DATA = Path(__file__).with_name("data")
TRANSMISSION = DATA / "li_ct_bowtie_transmission.json"
ADDED_AL = DATA / "li_ct_bowtie_added_al.json"
SPECTRA = DATA / "li_ct_bowtie_spectral_reference.json"
NOMINAL_GOS_MM = 0.3
INHERENT_AL_MM = 4.55
GRAPHITE_MM = 2.0
BODY_CU_MM = 0.076
FIGURE_2_CENTRAL_AL_MM = np.array([6.27, 6.31, 6.35, 6.45])


def _metrics(measured, predicted):
    error = 100 * (predicted - measured)
    return {
        "rmse_pp": float(np.sqrt(np.mean(error**2))),
        "bias_pp": float(error.mean()),
        "max_abs_pp": float(np.abs(error).max()),
    }


def _replay_profiles(angles, energies, photons, efficiency, distance, filters, device):
    # The air ratio depends on the fan angle. Use a densely sampled flat
    # panel ending at the experimental angle limits, without mirroring it.
    side = distance * math.tan(math.radians(float(angles[-1])))
    pixels = 1025
    geometry = FanBeamGeometry(
        image_size=1, n_angles=1, n_detectors=pixels,
        source_distance=distance / 2, detector_distance=distance / 2,
        detector_offset=side / 2, detector_spacing=side / (pixels - 1),
    )
    common = {
        "detector": EnergyIntegratingDetector(efficiency=efficiency),
        "attenuation_mm_inv": np.zeros((1, energies.size)),
        "execution": ExecutionConfig(device=device),
    }
    reference, tested = [
        SpectralCT(geometry, spectrum=XRaySpectrum(energies, photons, layers), **common)
        .air_scan()[0, :, 0, 0, :].cpu().numpy().astype(np.float64)
        for layers in filters
    ]
    panel_angles = np.rad2deg(np.arctan(np.linspace(0, side, pixels) / distance))
    return np.stack([np.interp(angles, panel_angles, row) for row in tested / reference], axis=-1)


def _conditions(raw, reference, gos_mm, device):
    angles = np.asarray(raw["fan_angles_deg"], dtype=np.float64)
    voltages = np.asarray(reference["tube_voltage_kv"])
    measured = np.stack([raw["profiles"][str(kv)]["transmission"] for kv in voltages], axis=-1)
    energies = np.asarray(reference["energy_kev"])
    photons = np.asarray(reference["normalized_photon_fluence"])
    mu_al, mu_graphite, mu_cu, mu_pmma, mu_gos = (
        np.asarray(reference["nist"][name]["linear_attenuation_mm_inv"])
        for name in ("aluminum", "graphite", "copper", "pmma", "gadolinium_oxysulfide")
    )
    efficiency = np.ones_like(energies) if gos_mm is None else -np.expm1(-mu_gos * gos_mm)
    inverse_cos = 1 / np.cos(np.deg2rad(angles))
    inherent_optical_depth = INHERENT_AL_MM * mu_al + GRAPHITE_MM * mu_graphite
    weight = photons[None, :, :] * (energies * efficiency)[None, None, :]
    weight = weight * np.exp(-inverse_cos[:, None, None] * inherent_optical_depth)
    cu_survival = np.exp(-inverse_cos[:, None, None] * (BODY_CU_MM * mu_cu))
    cu_transmission = (weight * cu_survival).sum(-1) / weight.sum(-1)
    training_angles = np.arange(0, angles.size, 2)
    withheld_angles = np.arange(1, angles.size, 2)
    training_voltages, withheld_voltages = [0, 2], [1, 3]
    train = np.ix_(training_angles, training_voltages)

    fit_al = fit_bowtie_profiles(angles[training_angles], measured[train], mu_al[None], weight[train])
    fit_composite = fit_bowtie_profiles(
        angles[training_angles], (measured / cu_transmission)[train],
        np.stack((mu_al, mu_pmma)), (weight * cu_survival)[train],
    )
    # Oblique planar transmission uses the entire angle table so the
    # secant, rather than the line between the endpoints, is reproduced.
    base = (
        BowtieFilter(angles, INHERENT_AL_MM * inverse_cos, mu_al),
        BowtieFilter(angles, GRAPHITE_MM * inverse_cos, mu_graphite),
    )
    copper = BowtieFilter(angles, BODY_CU_MM * inverse_cos, mu_cu)
    cases = {
        "uniform_center_al": (XRayFilter(mu_al, fit_al.filters[0].ray_lengths_mm[0]),),
        "angular_equivalent_al": fit_al.filters,
        "angular_al_pmma_plus_fixed_cu": (*fit_composite.filters, copper),
    }
    distance = float(raw["source_to_isocenter_mm"])
    predictions = {
        name: _replay_profiles(angles, energies, photons, efficiency, distance, (base, (*base, *layers)), device)
        for name, layers in cases.items()
    }
    predictions["empirical_gray_transfer"] = np.repeat(
        np.interp(angles, angles[training_angles], measured[train].mean(-1))[:, None], voltages.size, axis=1,
    )
    split = np.ix_(withheld_angles, withheld_voltages)
    performance = {
        name: {
            "calibration": _metrics(measured[train], predicted[train]),
            "heldout_voltages_all_angles": _metrics(measured[:, withheld_voltages], predicted[:, withheld_voltages]),
            "heldout_angles_calibration_voltages": _metrics(
                measured[np.ix_(withheld_angles, training_voltages)], predicted[np.ix_(withheld_angles, training_voltages)],
            ),
            "heldout_angles_and_voltages": _metrics(measured[split], predicted[split]),
            "predicted_transmissions": predicted.T.tolist(),
        }
        for name, predicted in predictions.items()
    }
    return {
        "nominal_gos_depth_mm": gos_mm,
        "calibration_angles_deg": angles[training_angles].tolist(),
        "heldout_angles_deg": angles[withheld_angles].tolist(),
        "calibration_voltages_kv": voltages[training_voltages].tolist(),
        "heldout_voltages_kv": voltages[withheld_voltages].tolist(),
        "measured_transmissions": measured.T.tolist(),
        "fan_angles_deg": angles.tolist(),
        "calibrated_equivalent_al_path_mm": fit_al.filters[0].ray_lengths_mm,
        "calibrated_composite_paths_mm": [fit.ray_lengths_mm for fit in fit_composite.filters],
        "composite_maximum_open_beam_condition_number": fit_composite.maximum_open_beam_condition_number,
        "models": performance,
    }


def _replay_figure_2(raw, reference):
    voltages = reference["tube_voltage_kv"]
    energies = np.asarray(reference["energy_kev"])
    photons = np.asarray(reference["normalized_photon_fluence"])
    mu_al, mu_graphite, mu_cu = (
        np.asarray(reference["nist"][name]["linear_attenuation_mm_inv"]) for name in ("aluminum", "graphite", "copper")
    )
    air = np.asarray(reference["nist"]["dry_air"]["mass_energy_absorption_cm2_g"])
    spectra = photons * (energies * air) * np.exp(
        -(FIGURE_2_CENTRAL_AL_MM[:, None] * mu_al + GRAPHITE_MM * mu_graphite + BODY_CU_MM * mu_cu)
    )
    transmittance = np.exp(-np.asarray(raw["added_al_mm"])[:, None] * mu_al)
    predicted = (spectra @ transmittance.T) / spectra.sum(-1, keepdims=True)
    measured = np.asarray([raw["profiles"][str(kv)]["transmission"] for kv in voltages])
    return _metrics(measured, predicted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    raw, al, reference = [json.loads(path.read_text(encoding="utf-8")) for path in (TRANSMISSION, ADDED_AL, SPECTRA)]
    result = {
        "source": raw["doi"],
        "device": args.device,
        "figure_10_digitization_bound_pp": 100 * raw["transmission_abs_read_bound"],
        "figure_2_replay_with_published_center_filtration": _replay_figure_2(al, reference),
        "primary": _conditions(raw, reference, NOMINAL_GOS_MM, args.device),
        "full_absorption_sensitivity": {
            name: fields["heldout_angles_and_voltages"]
            for name, fields in _conditions(raw, reference, None, args.device)["models"].items()
        },
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
