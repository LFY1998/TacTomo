"""Train a PyTorch model through spectral CT with a tilted finite focal spot.

The scanner generates synthetic observations from a known two-material scene.
A pointwise Conv3d learns the material maps from projection-space loss.
Use --heel to add synthetic anode attenuation and detector-plane scatter.
"""

from __future__ import annotations

import argparse
import json

import torch
from torch import nn
from torch.nn.functional import mse_loss

from tactomo import ExecutionConfig
from tactomo.ct import (
    AnodeHeelEffect, ConeBeamGeometry, FocalSpot, GaussianScatter, PhotonCountingDetector, SpectralCT, XRaySpectrum,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--heel", action="store_true", help="Include synthetic transverse heel effect and spatial scatter.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be a positive integer.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    geometry = ConeBeamGeometry(
        volume_size=(6, 7, 4), n_angles=5, detector_size=(8, 6), detector_spacing=(1.4, 1.1),
        source_distance=13.0, detector_distance=8.0, detector_offset=(0.34, -0.42),
    )
    anode_angle_deg = 18.0
    heel = None
    if args.heel:
        heel = AnodeHeelEffect(
            anode_angle_deg, emission_depth_mm=0.08, attenuation_mm_inv=(2.6, 0.8),
            axis="u", include_geometric_falloff=True,
        )
    scanner = SpectralCT(
        geometry,
        layout="BCXYZ",
        spectrum=XRaySpectrum(torch.tensor([42.0, 84.0]), torch.tensor([[60.0, 40.0], [15.0, 85.0]]), field=heel),
        attenuation_mm_inv=torch.tensor([[0.29, 0.10], [0.17, 0.085]]),
        detector=PhotonCountingDetector(),
        focal_spot=FocalSpot.tilted_rectangle(6.0, anode_angle_deg, height_mm=1.2, samples_u=3, samples_v=2),
        scatter=GaussianScatter(fraction=0.15, sigma_mm=1.5) if args.heel else None,
        execution=ExecutionConfig(device=device, differentiable=True),
        ray_chunk_size=128,
    )
    # Use the same seeded input on CPU and CUDA.
    generator = torch.Generator().manual_seed(44)
    features = torch.rand((1, 1, *geometry.volume_size), generator=generator).to(device)
    target = torch.tensor([0.78, 0.32], device=device).reshape(1, 2, 1, 1, 1) * features
    # Each exposure has 100 incident photons on the central ray.
    with torch.no_grad():
        observations = scanner.simulate(target) / 100.0

    model = nn.Conv3d(in_channels=1, out_channels=2, kernel_size=1, device=device)
    nn.init.constant_(model.weight, 0.2)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        materials = model(features).sigmoid() * features
        prediction = scanner.simulate(materials) / 100.0
        loss = mse_loss(prediction, observations)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
            raise RuntimeError("The training step did not produce finite model gradients.")
        optimizer.step()

    with torch.no_grad():
        fitted_materials = model(features).sigmoid() * features
        fitted_prediction = scanner.simulate(fitted_materials) / 100.0
        final_loss = mse_loss(fitted_prediction, observations).item()
    report = {
        "device": str(device),
        "steps": args.steps,
        "measurement_layout": scanner.measurement_layout,
        "initial_normalized_mse": initial_loss,
        "final_normalized_mse": final_loss,
    }
    if args.heel:
        report["synthetic_heel_and_scatter"] = True
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
