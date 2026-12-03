"""Sample and reconstruct water and cortical bone in a dual-exposure CT scan.

The NIST water and cortical bone tables supply the attenuation coefficients.
Spectra, detector settings and scatter coefficients are illustrative. When
scatter is enabled, the correction uses the scene known to the simulator.

https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html
https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/bone.html
https://physics.nist.gov/PhysRefData/XrayMassCoef/tab2.html
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from tactomo import ExecutionConfig
from tactomo.ct import (
    FBPConfig,
    FlatFieldCalibration,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    RedistributionScatter,
    ScatterTransition,
    SpectralCT,
    XRaySpectrum,
)
from tactomo.tools import rmse


MATERIALS = ("water", "cortical_bone")
ENERGY_KEV = (40.0, 60.0, 80.0)
EXPOSURES = {"soft": (352_000, 116_000, 12_000), "hard": (24_000, 120_000, 336_000)}


def phantom(geometry, device):
    # Average a subpixel grid so that material fractions at edges are mixed.
    size = geometry.img_size_2d[0] * 2
    axis = (torch.arange(size, device=device) + 0.5 - size / 2) * (geometry.pixel_size / 2)
    y, x = axis[:, None], axis[None, :]
    body = (x / 105).square() + (y / 91).square() <= 1
    left = ((x + 37) / 16).square() + ((y - 7) / 21).square() <= 1
    right = ((x - 44) / 13).square() + ((y - 4) / 16).square() <= 1
    center = (x / 16).square() + ((y + 49) / 12).square() <= 1
    bone = body & (left | right | center)
    materials = torch.stack((body & ~bone, bone))[None].float()
    return avg_pool2d(materials, kernel_size=2)


def save_figure(path, truth, estimates, fov_mm):
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError("Saving a figure requires Matplotlib. Install tactomo[viz].") from exc

    panels = {"reference": truth, **estimates}
    figure = Figure(figsize=(3.3 * len(panels), 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, len(panels), squeeze=False, sharex=True, sharey=True)
    for index, (method, image) in enumerate(panels.items()):
        for channel, material in enumerate(("Water", "Cortical bone")):
            axis = axes[channel, index]
            axis.imshow(
                image[0, channel].cpu(), origin="lower", cmap="gray", vmin=0, vmax=1,
                extent=(-fov_mm / 2, fov_mm / 2, -fov_mm / 2, fov_mm / 2),
            )
            if channel == 0:
                axis.set_title(method.replace("_", " ").capitalize())
            if index == 0:
                axis.set_ylabel(f"{material}\nY (mm)")
            if channel == 1:
                axis.set_xlabel("X (mm)")
    figure.colorbar(axes[0, 0].images[0], ax=axes, label="Material fraction", shrink=0.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--scatter", action=argparse.BooleanOptionalAction, default=True,
        help="Simulate scatter and compare reconstructions with and without the known-scene estimate.",
    )
    parser.add_argument("--figure", type=Path, help="Save a reference and reconstruction comparison using Matplotlib.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    geometry = ParallelBeamGeometry(128, n_angles=220, n_detectors=160, detector_spacing=2.0, pixel_size=2.0)
    spectrum = XRaySpectrum(torch.tensor(ENERGY_KEV), torch.tensor(tuple(EXPOSURES.values())))
    mass_cm2_per_g = torch.tensor([[0.2683, 0.2059, 0.1837], [0.6655, 0.3148, 0.2229]])
    density_g_per_cm3 = torch.tensor([1.0, 1.92])
    attenuation_mm_inv = mass_cm2_per_g * density_g_per_cm3[:, None] / 10
    detector = PhotonCountingDetector(
        response=torch.tensor([[0.96, 0.94, 0.90]]), gain=1.7, dark_offset=100.0, read_noise_std=4.0,
    )
    reconstruction = FBPConfig(filter_type="hann")
    scatter = None
    if args.scatter:
        scatter = RedistributionScatter(
            transitions=(
                ScatterTransition(0, 0, 0.003),
                ScatterTransition(1, 1, 0.0035),
                ScatterTransition(2, 1, 0.0015, sigma_mm=33.0),
                ScatterTransition(2, 2, 0.002),
            ),
            sigma_mm=25.0,
        )

    with torch.inference_mode():
        truth = phantom(geometry, device)
        scanner = SpectralCT(
            geometry, spectrum=spectrum, attenuation_mm_inv=attenuation_mm_inv,
            detector=detector, scatter=scatter, reconstruction=reconstruction, execution=ExecutionConfig(device=device),
        )
        generator = torch.Generator(device=device).manual_seed(args.seed)
        raw = scanner.sample(truth, generator=generator)
        calibration = FlatFieldCalibration(flat=scanner.air_scan(), dark=detector.dark_offset)
        baseline = scanner.reconstruct_materials(raw, calibration=calibration)
        baseline_label = "without_scatter_correction" if scatter is not None else "reconstruction"
        estimates = {baseline_label: baseline}
        if scatter is not None:
            known_scene_scatter = scanner.scatter_signal(truth)
            corrected = scanner.reconstruct_materials(raw, scatter=known_scene_scatter, calibration=calibration)
            estimates["known_scene_scatter_corrected"] = corrected

        if args.figure is not None:
            save_figure(args.figure, truth, estimates, geometry.fov)
        print(json.dumps({
            "device": str(device),
            "seed": args.seed,
            "image_shape": geometry.img_size_2d,
            "pixel_size_mm": geometry.pixel_size,
            "measurement_layout": scanner.measurement_layout,
            "measurement_shape": tuple(raw.shape),
            "energy_kev": ENERGY_KEV,
            "open_beam_photons_per_ray": EXPOSURES,
            "attenuation_mm_inv": dict(zip(MATERIALS, attenuation_mm_inv.tolist())),
            "readout": {
                "response": detector.response.tolist(),
                "gain": detector.gain,
                "dark_offset": detector.dark_offset,
                "read_noise_std": detector.read_noise_std,
            },
            "fbp_filter": reconstruction.filter_type.value,
            "calibration": "matched expected air and dark references in raw readout units",
            "scatter": {
                "simulated": scatter is not None,
                "configuration": asdict(scatter) if scatter is not None else None,
                "estimate": "redistribution applied to the known reference phantom" if scatter is not None else None,
            },
            "rmse_fraction": {
                method: {name: float(rmse(truth[0, channel], image[0, channel])) for channel, name in enumerate(MATERIALS)}
                for method, image in estimates.items()
            },
        }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
