"""Evaluate joint material reconstruction with an independently simulated fan scan."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    DetectorSpread,
    EnergyIntegratingDetector,
    FanBeamGeometry,
    FBPConfig,
    FlatFieldCalibration,
    FocalSpot,
    GaussianScatter,
    SpectralCT,
    XRaySpectrum,
)


ENERGY = np.array([32., 53., 80.])
SPECTRA = np.array([[45000., 14000., 1700.], [3300., 26000., 55000.]])
ATTENUATION = np.array([[0.033, 0.021, 0.018], [0.188, 0.064, 0.026]])
PANEL_PSF = np.array([0.012, 0.032, 0.066, 0.14, 0.36, 0.200, 0.11, 0.058, 0.022])
FOCAL_WIDTH = 1.8
SCATTER_FRACTION, SCATTER_WIDTH = 0.04, 2.7
GAIN, DARK, READ_STD = 0.72, 85.0, 30.0
DISCS = ((0.1, -0.3, 11.6, 0.78, 0.0), (-4.1, 2.7, 1.5, -0.43, 0.55),
         (4.8, -1.8, 0.85, -0.43, 0.68), (2.8, 5.2, 1.2, -0.48, 0.62))


def phantom(geometry):
    pixels = (np.arange(geometry.image_size) - (geometry.image_size - 1) / 2) * geometry.pixel_size
    subpixel = (np.arange(8) + 0.5 - 4) * geometry.pixel_size / 8
    x = pixels[None, :, None, None] + subpixel[None, None, None, :]
    y = pixels[:, None, None, None] + subpixel[None, None, :, None]
    return sum(
        np.array([water, bone])[:, None, None] * (((x - cx)**2 + (y - cy)**2) <= radius**2).mean(axis=(-1, -2))
        for cx, cy, radius, water, bone in DISCS
    )[None]


def _convolve_rays(signal, kernel, axis):
    return np.apply_along_axis(lambda ray: np.convolve(ray, kernel, "same"), axis, signal)


def reference_scan(geometry, seed):
    angles = np.linspace(0, math.tau, geometry.n_angles, endpoint=False)
    radial = np.stack((np.cos(angles), np.sin(angles)), axis=-1)[:, None, :]
    tangent = np.stack((-np.sin(angles), np.cos(angles)), axis=-1)[:, None, :]
    u = (np.arange(geometry.n_detectors) - (geometry.n_detectors - 1) / 2) * geometry.detector_spacing
    detector = geometry.detector_distance * radial + u[None, :, None] * tangent
    transmission = np.zeros((*detector.shape[:-1], len(ENERGY)))
    for offset in np.array([-1, 0, 1]) * FOCAL_WIDTH / 3:
        source = -geometry.source_distance * radial + offset * tangent
        rays = detector - source
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        paths = np.zeros((*rays.shape[:-1], 2))
        for x, y, radius, water, bone in DISCS:
            dx, dy = (np.array([x, y]) - source).transpose(2, 0, 1)
            distance = dx * rays[..., 1] - dy * rays[..., 0]
            length = 2 * np.sqrt(np.maximum(0, radius**2 - distance**2))
            paths += length[..., None] * np.array([water, bone])
        transmission += np.exp(-np.einsum("...m,me->...e", paths, ATTENUATION)) / 3

    sigma = SCATTER_WIDTH / geometry.detector_spacing
    taps = np.arange(-math.ceil(4 * sigma), math.ceil(4 * sigma) + 1)
    scatter_kernel = np.exp(-0.5 * (taps / sigma)**2)
    scatter_kernel /= scatter_kernel.sum()
    scatter = SCATTER_FRACTION * _convolve_rays(1 - transmission, scatter_kernel, axis=1)
    photons = (transmission + scatter)[None] * SPECTRA[:, None, None]
    energy = photons @ ENERGY
    generator = np.random.default_rng(seed)
    deposited = generator.poisson(photons) @ ENERGY
    raw = GAIN * _convolve_rays(deposited, PANEL_PSF, axis=-1)
    raw += DARK + generator.normal(scale=READ_STD, size=raw.shape)
    scatter = GAIN * _convolve_rays((scatter[None] * SPECTRA[:, None, None]) @ ENERGY, PANEL_PSF, axis=-1)
    expected = GAIN * _convolve_rays(energy, PANEL_PSF, axis=-1) + DARK
    air = np.ones((len(SPECTRA), 1, geometry.n_detectors)) * (SPECTRA @ ENERGY)[:, None, None]
    flat = GAIN * _convolve_rays(air, PANEL_PSF, axis=-1) + DARK
    variance = GAIN**2 * _convolve_rays(photons @ ENERGY**2, PANEL_PSF**2, axis=-1) + READ_STD**2
    return tuple(value[None, :, None].astype(np.float32) for value in (raw, expected, scatter, flat, variance))


def scanner(geometry, device, spread, *, differentiable=False):
    detector = EnergyIntegratingDetector(
        gain=GAIN, dark_offset=DARK, read_noise_std=READ_STD,
        spread=DetectorSpread(PANEL_PSF, geometry.detector_spacing) if spread else None,
    )
    return SpectralCT(
        geometry=geometry, spectrum=XRaySpectrum(ENERGY, SPECTRA), attenuation_mm_inv=ATTENUATION,
        detector=detector, focal_spot=FocalSpot.rectangle(FOCAL_WIDTH, samples_u=3),
        scatter=GaussianScatter(SCATTER_FRACTION, SCATTER_WIDTH),
        reconstruction=FBPConfig("hann"), execution=ExecutionConfig(device=device, differentiable=differentiable),
    )


def _measure(operation, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    image = operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = (torch.cuda.max_memory_allocated(device) - allocated) / 2**20
    else:
        peak = None
    return image, {"seconds": perf_counter() - start, "cuda_extra_peak_mib": peak}


def train_material_network(geometry, device, raw, net, seed, steps):
    """Train a small image update using raw readout loss on even views."""
    torch.manual_seed(107)
    system = scanner(geometry, device, True, differentiable=True)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(2, 12, 3, padding=1),
        torch.nn.SiLU(),
        torch.nn.Conv2d(12, 2, 3, padding=1),
    ).to(device)
    torch.nn.init.zeros_(model[-1].weight)
    torch.nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    losses, heldout = [], []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        residual = (system((seed + model(seed)).clamp_min(0)) - raw) / net
        loss = residual[..., ::2, :].square().mean()
        losses.append(float(loss.detach()))
        heldout.append(float(residual[..., 1::2, :].detach().square().mean().sqrt()))
        if step < steps:
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Expected finite parameter gradients through the full CT forward model.")
            optimizer.step()
    return {
        "steps": steps, "normalized_train_mse": [losses[0], losses[-1]],
        "normalized_heldout_rmse": [heldout[0], heldout[-1]],
    }


def run(device, iterations, smoothness, seed, training_steps=0):
    geometry = FanBeamGeometry(64, 96, 112, 150, 80, detector_spacing=0.55, pixel_size=0.55)
    raw, expected, scatter, flat, variance = (
        torch.as_tensor(values, device=device) for values in reference_scan(geometry, seed)
    )
    truth = torch.as_tensor(phantom(geometry), dtype=torch.float32, device=device)
    sharp = scanner(geometry, device, False)
    spread = scanner(geometry, device, True)
    training = scanner(replace(geometry, n_angles=geometry.n_angles // 2), device, False)
    net = flat - DARK
    calibration = FlatFieldCalibration(flat=flat, dark=DARK)
    # Synthesize fixed statistical weights from a separate open beam.
    # This keeps all held-out object measurements out of the fitting weights.
    air_variance = torch.as_tensor(SPECTRA @ ENERGY**2, device=device, dtype=raw.dtype) * GAIN**2 + READ_STD**2
    weight = net.square() / air_variance[None, :, None, None, None]
    weight = weight * ((torch.arange(geometry.n_angles, device=device) % 2 == 0)[None, None, None, :, None])
    weight = weight / weight.mean()
    def initial_image():
        return training.reconstruct_materials(
            raw[..., ::2, :], scatter=scatter[..., ::2, :], calibration=calibration,
        ).clamp_min(0)

    initial_image()
    start, fbp_cost = _measure(initial_image, device)
    images = {"raywise_fbp": start}
    costs = {"raywise_fbp": fbp_cost}
    for name, model in (("joint_without_spread", sharp), ("joint_with_spread", spread)):
        settings = dict(initial=start, calibration=calibration, weights=weight, smoothness=smoothness)
        model.reconstruct_materials_joint(raw, **settings, iterations=1)
        images[name], costs[name] = _measure(
            lambda: model.reconstruct_materials_joint(raw, **settings, iterations=iterations), device,
        )
    result = {"train_views": geometry.n_angles // 2, "heldout_views": geometry.n_angles // 2,
              "seed": seed, "iterations": iterations, "smoothness": smoothness}
    result["truth_grid_vs_independent_projection_rmse_flat_units"] = float(((spread(truth) - expected) / net).square().mean().sqrt())
    for name, image in images.items():
        # All images use the same full physics to predict untouched raw views.
        residual = (spread(image)[..., 1::2, :] - raw[..., 1::2, :]) / net
        chi2 = (residual.square() * net.square() / variance[..., 1::2, :]).mean()
        result[name] = {
            **costs[name],
            "material_rmse": (image - truth).square().mean(dim=(0, 2, 3)).sqrt().tolist(),
            "heldout_rmse_flat_units": float(residual.square().mean().sqrt()),
            "heldout_diagonal_chi_squared": float(chi2),
        }
    if training_steps:
        result["conv2d_raw_readout_training"] = train_material_network(geometry, device, raw, net, start, training_steps)
    return result, truth.detach().cpu().numpy()[0], {name: x.detach().cpu().numpy()[0] for name, x in images.items()}


def save_figure(path, truth, images):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 6), layout="constrained")
    axes = figure.subplots(2, 4)
    columns = {"Independent phantom": truth, "Raywise + FBP": images["raywise_fbp"],
               "Joint, point detector": images["joint_without_spread"], "Joint, detector spread": images["joint_with_spread"]}
    for col, (title, material) in enumerate(columns.items()):
        axes[0, col].set_title(title)
        for row in range(2):
            panel = axes[row, col].imshow(material[row], cmap="magma", vmin=0, vmax=0.82)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    axes[0, 0].set_ylabel("Water basis fraction")
    axes[1, 0].set_ylabel("Bone basis fraction")
    figure.colorbar(panel, ax=axes, label="Material fraction", shrink=0.72)
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--smoothness", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=221)
    parser.add_argument("--training-steps", type=int, default=0, help="Fit a Conv2d image update using fixed raw views.")
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.training_steps < 0:
        parser.error("--training-steps must be nonnegative")
    device = torch.device(options.device)
    result, truth, images = run(device, options.iterations, options.smoothness, options.seed, options.training_steps)
    payload = json.dumps(result, indent=2)
    if options.output:
        options.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if options.figure:
        save_figure(options.figure, truth, images)


if __name__ == "__main__":
    main()
