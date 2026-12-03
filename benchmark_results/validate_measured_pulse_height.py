"""Hold out the 40 keV CdTe spectrum from Zambon et al., Figures 1–3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ParallelBeamGeometry,
    PhotonCountingDetector,
    PulsePileup,
    SpectralCT,
    XRaySpectrum,
    interpolate_pulse_height_response,
)


FIXTURE = Path(__file__).with_name("data") / "zambon_ct_pulse_height.json"
PHOTONS_PER_EXPOSURE = 1_000


def replay(source, heights, thresholds, step, response):
    """One ideal-efficiency exposure with zero electronic dead time."""
    response_settings = {} if response is None else {
        "pulse_height_kev": heights,
        "pulse_height_response": response[None],
    }
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 1, 1),
        spectrum=XRaySpectrum(source, source.new_full((1, 1), PHOTONS_PER_EXPOSURE)),
        attenuation_mm_inv=source.new_zeros((1, 1)),
        detector=PhotonCountingDetector(pileup=PulsePileup(
            dead_time_s=0.0,
            exposure_time_s=1.0,
            energy_thresholds_kev=thresholds,
            energy_step_kev=step / 2,
            **response_settings,
        )),
        execution=ExecutionConfig(device=str(source.device)),
    )
    counts = scanner.air_scan().reshape(-1).double()
    return counts / PHOTONS_PER_EXPOSURE


def summarize(probabilities, heights, source):
    tail = heights < source - 10.0
    peak = (heights >= source - 3.0) & (heights < source + 3.0)
    return {
        "mean_pulse_height_kev": float(probabilities @ heights),
        "mode_bin_center_kev": float(heights[probabilities.argmax()]),
        "tail_below_30kev_fraction": float(probabilities[tail].sum()),
        "peak_37_to_43kev_fraction": float(probabilities[peak].sum()),
    }


def compare(predicted, measured, heights, source, step):
    residual = predicted - measured
    return {
        **summarize(predicted, heights, source),
        "total_variation": float(0.5 * residual.abs().sum()),
        "wasserstein_1_kev": float(residual.cumsum(0)[:-1].abs().sum() * step),
        "signed_mean_bias_kev": float(residual @ heights),
    }


@torch.inference_mode()
def validate(device):
    data = json.loads(FIXTURE.read_text())
    calibrated, heights, rows = (
        torch.tensor(data[key], dtype=torch.float64, device=device)
        for key in ("calibrated_energy_kev", "pulse_height_kev", "measured_histograms")
    )
    rows = rows / rows.sum(dim=1, keepdim=True)
    step = data["pulse_height_bin_width_kev"]
    thresholds = tuple((heights - step / 2).tolist())

    # The only interior energy is 40 keV. Its row is withheld from both interpolants.
    source = calibrated[1:2]
    endpoints = calibrated[::2].contiguous()
    known_rows = rows[::2].contiguous()
    measured = rows[1]
    blend = (source[0] - endpoints[0]) / (endpoints[1] - endpoints[0])
    interpolated = interpolate_pulse_height_response(endpoints, heights, known_rows, source)[0]
    linear_mixture = torch.lerp(known_rows[0], known_rows[1], blend)
    ideal_bin = torch.searchsorted(heights - step / 2, source[0], right=True) - 1
    ideal = torch.zeros_like(measured)
    ideal[ideal_bin] = 1.0

    candidates = {
        "measured": measured,
        "cdf_displacement": interpolated,
        "linear_histogram_mixture": linear_mixture,
        "ideal_point_pulse": ideal,
    }
    replay_error = {}
    for name, probabilities in candidates.items():
        response = None if name == "ideal_point_pulse" else probabilities
        replayed = replay(source, heights, thresholds, step, response)
        torch.testing.assert_close(replayed, probabilities, rtol=2e-6, atol=2e-8)
        replay_error[name] = float((replayed - probabilities).abs().max())
    return {
        "source": data["doi"],
        "device": str(calibrated.device),
        "calibration_incident_energy_kev": endpoints.tolist(),
        "held_out_incident_energy_kev": float(source[0]),
        "visible_threshold_kev": data["visible_threshold_kev"],
        "pulse_height_bin_width_kev": step,
        "measured_shape": summarize(measured, heights, source[0]),
        "held_out_comparisons": {
            name: compare(probabilities, measured, heights, source[0], step)
            for name, probabilities in candidates.items() if name != "measured"
        },
        "air_scan_max_absolute_probability_error": replay_error,
        "scope": (
            "All shapes are conditional on visible pulses in the digitized range. The replay is a "
            "deterministic zero-dead-time simulation. The 20–60 keV calibration interval crosses "
            "the Cd and Te K edges, where the pulse-height shape can change rapidly."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(validate(args.device), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
