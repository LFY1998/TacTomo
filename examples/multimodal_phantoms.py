"""Run six deterministic phantoms and optionally verify them or save a gallery.

Emission tomography uses expected counts. RMSE uses each phantom's native units.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
)
from tactomo.mri import CartesianMRI
from tactomo.oct import SpectralDomainOCT, SpectralGeometry
from tactomo.pet import RingGeometry, RingPET
from tactomo.spect import ParallelHoleGeometry, ParallelHoleSPECT
from tactomo.tools import plot_images, rmse
from tactomo.ultrasound import PulseEchoGeometry, PulseEchoUltrasound


class Phantom(NamedTuple):
    title: str
    reference: torch.Tensor
    reconstruction: torch.Tensor
    measurements: torch.Tensor


# Tolerances for these fixed phantoms, in their original image units. They
# leave room for floating-point variation across the supported backends.
_REFERENCE_LIMITS = {
    "ct": ((32, 32), (1, 2, 1, 60, 48), 0.045),
    "mri": ((32, 32), (2, 32, 32), 2e-6),
    "spect": ((32, 32), (36, 48), 0.060),
    "pet": ((32, 32), (780,), 0.075),
    "ultrasound": ((24, 32), (7, 7, 384), 0.040),
    "oct": ((32, 24), (32, 64), 2e-4),
}


def blob_phantom(device):
    axis = torch.linspace(-1, 1, 32, device=device)
    y, x = axis[:, None], axis[None, :]
    body = (x / 0.76).square() + (y / 0.83).square() <= 1
    large = ((x + 0.23) / 0.19).square() + ((y - 0.17) / 0.30).square() <= 1
    small = ((x - 0.28) / 0.14).square() + ((y + 0.27) / 0.16).square() <= 1
    return 0.26 * body + 0.66 * large + 0.38 * small


def spectral_ct(reference, execution):
    geometry = ParallelBeamGeometry(tuple(reference.shape), 60, 48, pixel_size=1.0)
    spectrum = XRaySpectrum(
        energy_kev=torch.tensor([40.0, 80.0]),
        photons=torch.tensor([[8000.0, 2000.0], [2000.0, 8000.0]]),
    )
    scanner = SpectralCT(
        geometry, spectrum=spectrum, attenuation_mm_inv=torch.tensor([[0.02683, 0.01837]]),
        detector=PhotonCountingDetector(), execution=execution,
    )
    measurements = scanner.simulate(reference[None, None])
    corrected = scanner.material_equivalent_paths(measurements, material_index=0, max_path_mm=46.0)
    estimates = CTSimulator(geometry, execution=execution).reconstruct(corrected.flatten(1, 2))
    return Phantom("Spectral CT · two exposures", reference, estimates[0].mean(0), measurements)


def multi_coil_mri(magnitude, execution):
    height, width = magnitude.shape
    y = torch.linspace(-1, 1, height, device=magnitude.device)[:, None]
    x = torch.linspace(-1, 1, width, device=magnitude.device)[None, :]
    reference = magnitude * torch.exp(1j * (0.6 * x - 0.3 * y))
    coils = torch.stack([
        (1 + 0.3 * y).expand(height, width),
        (0.8 + 0.2 * x) * torch.exp(1j * (y + 0.2 * x)),
    ])
    system = CartesianMRI((height, width), layout="HW", coil_sensitivities=coils, execution=execution)
    measurements = system.simulate(reference)
    return Phantom("MRI · two receive coils", reference, system.reconstruct(measurements), measurements)


def spect(reference, execution):
    geometry = ParallelHoleGeometry(
        tuple(reference.shape), 48, 1.0,
        angles=np.linspace(0, 2 * np.pi, 36, endpoint=False),
        dwell_time=4.0, detector_efficiency=0.3,
    )
    system = ParallelHoleSPECT(
        geometry, layout="HW", attenuation=0.012 * (reference > 0),
        detector_response=(0.08, 0.84, 0.08), execution=execution,
    )
    counts = system.simulate(reference)
    estimate = system.reconstruct(counts, iterations=18)
    return Phantom("SPECT · attenuation-corrected ML-EM", reference, estimate, counts)


def pet(reference, execution):
    geometry = RingGeometry(tuple(reference.shape), n_detectors=40, detector_radius=28.0, dwell_time=3.0)
    system = RingPET(
        geometry, layout="HW", attenuation=0.01 * (reference > 0), sensitivity=0.28, execution=execution,
    )
    counts = system.simulate(reference)
    estimate = system.reconstruct(counts, iterations=18)
    return Phantom("PET · attenuation-corrected ML-EM", reference, estimate, counts)


def ultrasound(device, execution):
    sample_rate = 16e6
    sensors = tuple((float(x), 0.0) for x in np.linspace(-0.006, 0.006, 7))
    geometry = PulseEchoGeometry(
        image_shape=(24, 32), pixel_spacing=(0.00045, 0.00035), image_origin=(-0.005425, 0.0045),
        transmit_positions=sensors, sample_rate=sample_rate, n_samples=384,
    )
    offsets = np.arange(-6, 7)
    pulse = np.cos(2 * np.pi * 3.2e6 * offsets / sample_rate) * np.exp(-0.5 * (offsets / 2.3)**2)
    system = PulseEchoUltrasound(
        geometry, pulse, pulse_start=-6 / sample_rate, layout="HW", execution=execution,
    )
    reference = torch.zeros(geometry.image_shape, device=device)
    reference[6, 8], reference[11, 22], reference[17, 14] = 1.0, -0.75, 0.6
    measurements = system.simulate(reference)
    return Phantom(
        "Ultrasound · matched-pulse beamforming",
        reference,
        system.reconstruct(measurements),
        measurements,
    )


def oct_phantom(device, execution):
    samples, dk, refractive_index = 64, 18.0, 1.38
    depth_grid = (math.pi / (refractive_index * samples * dk)) * np.arange(1, 25)
    geometry = SpectralGeometry(
        4850.0 + dk * np.arange(samples), depth_grid, refractive_index=refractive_index
    )
    system = SpectralDomainOCT(geometry, layout="XZ", reference=2.0, execution=execution)
    lateral = torch.arange(32, device=device)
    first_layer = 5 + torch.round(1.5 * torch.sin(lateral * 0.23)).long()
    second_layer = 15 + torch.round(1.4 * torch.cos(lateral * 0.18)).long()
    reference = torch.zeros((32, geometry.n_depths), dtype=torch.complex64, device=device)
    reference[lateral, first_layer] = 0.04 * torch.exp(1j * lateral * 0.06)
    reference[lateral[4:28], second_layer[4:28]] = 0.022 - 0.013j
    measurements = system.interferogram(reference)
    return Phantom(
        "OCT · interferogram depth recovery",
        reference,
        system.reconstruct_interferogram(measurements),
        measurements,
    )


def save_gallery(path, cases, scores):
    try:
        from matplotlib import pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError as exc:
        raise ImportError("Saving a gallery requires Matplotlib. Install tactomo[viz].") from exc

    gallery, axes = plt.subplots(3, 2, figsize=(12, 9.5), layout="constrained")
    for axis, (key, case) in zip(axes.flat, cases.items()):
        pictures = (case.reference, case.reconstruction)
        component = "magnitude" if case.reference.is_complex() else None
        options = {}
        if key == "oct":
            pictures = tuple(image.T for image in pictures)
        if key == "ultrasound":
            limit = max(float(image.abs().max()) for image in pictures)
            options = {"cmap": "RdBu_r", "value_range": (-limit, limit)}
        pair = plot_images(
            pictures, component=component, titles=("Reference", "Reconstruction"),
            colorbar=False, figsize=(5.4, 2.55), **options,
        )
        canvas = FigureCanvasAgg(pair)
        canvas.draw()
        axis.imshow(np.asarray(canvas.buffer_rgba()).copy())
        axis.set_title(f"{case.title} · RMSE {scores[key]['rmse']:.3g}")
        axis.set_axis_off()
        plt.close(pair)
    path.parent.mkdir(parents=True, exist_ok=True)
    gallery.savefig(path, dpi=150)
    plt.close(gallery)


def verify_reconstructions(cases, scores):
    failures = []
    if cases.keys() != _REFERENCE_LIMITS.keys():
        failures.append("Expected CT, MRI, SPECT, PET, ultrasound, and OCT phantoms.")
    for name, (image_shape, measurement_shape, limit) in _REFERENCE_LIMITS.items():
        if name not in cases:
            continue
        case = cases[name]
        if tuple(case.reconstruction.shape) != image_shape or tuple(case.measurements.shape) != measurement_shape:
            failures.append(f"{name} returned unexpected image or measurement axes.")
        if case.reconstruction.device != case.reference.device or case.reconstruction.dtype != case.reference.dtype:
            failures.append(f"{name} returned an unexpected image device or dtype.")
        measurement_dtype = case.reference.dtype if name == "mri" else case.reference.real.dtype
        if case.measurements.device != case.reference.device or case.measurements.dtype != measurement_dtype:
            failures.append(f"{name} returned an unexpected measurement device or dtype.")
        if not 0 <= scores[name]["rmse"] <= limit:
            failures.append(f"{name} image RMSE exceeds {limit} in its native units.")
    return {
        "passed": not failures,
        "rmse_limits": {name: limit for name, (_, _, limit) in _REFERENCE_LIMITS.items()},
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--figure", type=Path, help="Save the reference and reconstruction gallery (e.g. gallery.png).")
    parser.add_argument("--verify", action="store_true", help="Exit nonzero if a phantom fails its numerical checks.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    execution = ExecutionConfig(device=device)
    with torch.inference_mode():
        reference = blob_phantom(device)
        cases = {
            "ct": spectral_ct(reference, execution),
            "mri": multi_coil_mri(reference, execution),
            "spect": spect(reference, execution),
            "pet": pet(reference, execution),
            "ultrasound": ultrasound(device, execution),
            "oct": oct_phantom(device, execution),
        }
        scores = {
            key: {
                "rmse": float(rmse(case.reference, case.reconstruction)),
                "image_shape": tuple(case.reference.shape),
                "measurement_shape": tuple(case.measurements.shape),
            }
            for key, case in cases.items()
        }
        if args.figure is not None:
            save_gallery(args.figure, cases, scores)
    report = {"device": str(device), "modalities": scores}
    if args.verify:
        verification = verify_reconstructions(cases, scores)
        report["verification"] = verification
        for score in scores.values():
            if not math.isfinite(score["rmse"]):
                score["rmse"] = None
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.verify and not verification["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
