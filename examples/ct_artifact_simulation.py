"""Generate paired metal-artifact and low-dose CT examples from one tube model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FBPConfig,
    FanBeamGeometry,
    FlatFieldCalibration,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
)
from tactomo.ct.tools import simulate_low_dose, simulate_metal_artifacts


SPECTRUM_FILE = Path(__file__).resolve().parent / "data/tungsten_120kvp_rqr9.json"


def tube_scanner(geometry, device):
    table = json.loads(SPECTRUM_FILE.read_text(encoding="utf-8"))
    photons = torch.tensor(table["normalized_photons"], device=device, dtype=torch.float64)
    energy = torch.arange(photons.numel(), device=device) * table["step_kev"] + table["first_center_kev"]
    energy = energy.to(photons)
    spectrum = XRaySpectrum(energy, (6000 * photons / photons.sum())[None])

    # NIST total mass attenuation (cm²/g), interpolated above the Ti K edge.
    table_energy = energy.new_tensor([15, 20, 30, 40, 50, 60, 80, 100, 150]).log()
    mass = energy.new_tensor([
        [1.673, 0.8096, 0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707, 0.1505],
        [35.87, 15.85, 4.972, 2.214, 1.213, 0.7661, 0.4052, 0.2721, 0.1649],
    ])
    log_energy = energy.log()
    lower = torch.searchsorted(table_energy, log_energy).clamp(1, table_energy.numel() - 1) - 1
    ratio = (log_energy - table_energy[lower]) / (table_energy[lower + 1] - table_energy[lower])
    attenuation = torch.lerp(mass[:, lower].log(), mass[:, lower + 1].log(), ratio).exp()
    attenuation *= energy.new_tensor([1.0, 4.54])[:, None] / 10
    return SpectralCT(
        geometry, spectrum=spectrum, attenuation_mm_inv=attenuation, detector=PhotonCountingDetector(),
        reconstruction=FBPConfig(filter_type="hann"), execution=ExecutionConfig(device=device),
    )


def scene_pair(geometry, device):
    size = geometry.img_size_2d[0]
    axis = (torch.arange(size, device=device) + 0.5 - size / 2) * geometry.pixel_size
    x, y = axis[None, :], axis[:, None]
    body = x.square() + y.square() <= 70**2
    rods = ((x + 28).square() + y.square() <= 11**2) | ((x - 28).square() + y.square() <= 11**2)
    scene = torch.stack((body & ~rods, rods))[None].float()
    reference = torch.stack((body, torch.zeros_like(body)))[None].float()
    water_roi = (x.abs() < 13) & (y.abs() < 8)
    return scene, reference, water_roi


def save_figure(path, rows, water_mu, dose_fraction):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 6.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    labels = (
        ("No-metal reference", "Metal, noiseless", "Metal, sampled"),
        ("Full-fluence sample", f"{dose_fraction:.0%} fluence, Poisson", f"{dose_fraction:.0%} fluence, thinning"),
    )
    for row, (panels, names, window) in enumerate(zip(rows, labels, (350, 120))):
        for ax, image, title in zip(axes[row], panels, names):
            relative = 1000 * (image[0, 0, 0].detach().cpu().numpy() / water_mu - 1)
            shown = ax.imshow(relative, origin="lower", cmap="gray", vmin=-window, vmax=window)
            ax.set_title(title)
            ax.set_axis_off()
        figure.colorbar(shown, ax=axes[row], shrink=0.75, label="Water-referenced attenuation (HU scale)")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dose-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not 0 < args.dose_fraction <= 1:
        parser.error("--dose-fraction must be in (0, 1].")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    geometry = FanBeamGeometry(160, 480, 240, 350, 350, detector_spacing=2.0, pixel_size=1.15)
    scanner = tube_scanner(geometry, torch.device(args.device))
    scene, reference, roi = scene_pair(geometry, scanner.device)
    generator = torch.Generator(device=scene.device).manual_seed(args.seed)
    with torch.no_grad():
        metal = simulate_metal_artifacts(
            scanner, scene, metal_material_indices=(1,), reference_scene=reference, generator=generator,
        )
        measured_full = scanner.sample(reference, generator=generator)
        low_poisson = simulate_low_dose(
            metal.reference_readout, args.dose_fraction, input_kind="expected_photons", generator=generator,
        )
        low_thinned = simulate_low_dose(
            measured_full, args.dose_fraction, input_kind="observed_counts", generator=generator,
        )
        low_flat = FlatFieldCalibration(scanner.air_scan() * args.dose_fraction)
        full_image = scanner.reconstruct(measured_full)
        dose_images = (
            scanner.reconstruct(low_poisson, calibration=low_flat),
            scanner.reconstruct(low_thinned, calibration=low_flat),
        )
        reference_mean = metal.reference_reconstruction[..., roi].mean()
        metal_bias = (metal.noiseless_reconstruction - metal.reference_reconstruction)[..., roi].mean() / reference_mean
        errors = [
            float((image - metal.reference_reconstruction)[..., roi].square().mean().sqrt() / reference_mean)
            for image in (full_image, *dose_images)
        ]
        poisson_ratio = float(low_poisson.sum() / metal.reference_readout.sum())
        thinned_ratio = float(low_thinned.sum() / measured_full.sum())
    report = {
        "device": str(scanner.device),
        "energy_bins": scanner.energy_kev.numel(),
        "dose_fraction": args.dose_fraction,
        "metal_trace_fraction": float(metal.metal_trace.float().mean()),
        "relative_metal_bias_between_rods": float(metal_bias),
        "water_roi_relative_rmse": dict(zip(("full", "low_poisson", "low_thinned"), errors)),
        "poisson_to_full_expected_counts": poisson_ratio,
        "thinned_to_full_counts": thinned_ratio,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.verify and not (
        bool(metal.metal_trace.any()) and metal_bias < -0.1
        and abs(poisson_ratio - args.dose_fraction) < 0.002
        and abs(thinned_ratio - args.dose_fraction) < 0.002
    ):
        raise SystemExit("The fixed metal and dose checks did not match expectations.")
    if args.figure:
        metal_images = (metal.reference_reconstruction, metal.noiseless_reconstruction, metal.noisy_reconstruction)
        save_figure(
            args.figure, (metal_images, (full_image, *dose_images)), float(reference_mean), args.dose_fraction,
        )


if __name__ == "__main__":
    main()
