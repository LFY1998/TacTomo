"""Recover detector offsets from a known 3D phantom and held-out cone views."""

import argparse
import json
import math

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, project_with_poses


def refine(device="cpu", *, checkpoint=False):
    geometry = ConeBeamGeometry(
        (19, 16, 15), 24, (34, 26), (1.15, 0.92), 110.0, 65.0,
        angle_range=(0.13, 0.13 + math.tau), voxel_size=(0.96, 0.83, 0.75),
        detector_offset=(0.04, -0.09), volume_center=(2.3, -4.5, 1.9),
    )
    x, y, z = torch.meshgrid(
        *(torch.linspace(-1, 1, n, device=device) for n in geometry.volume_size), indexing="ij",
    )
    image = torch.exp(-((x - 0.21).square() * 6 + (y + 0.19).square() * 9 + z.square() * 5))
    image += 0.8 * torch.exp(-((x + 0.35).square() + (y - 0.29).square() + (z - 0.25).square()) * 21)
    initial = torch.tensor(geometry.view_vectors, device=device, dtype=torch.float64)
    source, center, u, v = initial.split(3, dim=1)
    sine = torch.tensor(geometry.angles, device=device, dtype=torch.float64).sin()

    def poses(offsets):
        shift_u = offsets[0] + offsets[2] * sine
        du, dv = geometry.detector_spacing
        panel = center + shift_u[:, None] * u / du + offsets[1] * v / dv
        return torch.cat((source, panel, u, v), dim=1)

    # Generate the acquisition independently with TacTomo's native calibrated kernel.
    truth = initial.new_tensor([0.38, -0.29, 0.16])
    actual = ConeBeamGeometry.from_vectors(
        geometry.volume_size, geometry.detector_size, poses(truth).cpu().numpy(),
        voxel_size=geometry.voxel_size, volume_center=geometry.volume_center,
    )
    scanner = CTSimulator(actual, layout="XYZ", execution=ExecutionConfig(device=device))
    measured = scanner(image).flatten()
    rays = torch.arange(measured.numel()).reshape(geometry.n_views, -1)
    held_out = torch.arange(geometry.n_views) % 4 == 0
    test = rays[held_out].flatten().to(device)
    candidates = rays[~held_out].flatten()
    draws = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(101))
    train = candidates[draws[:1536]].to(device)

    offsets = torch.nn.Parameter(torch.zeros_like(truth))
    optimizer = torch.optim.LBFGS(
        [offsets], max_iter=20, line_search_fn="strong_wolfe", tolerance_grad=1e-11, tolerance_change=1e-15,
    )

    def residual(ids):
        predicted = project_with_poses(
            image, geometry, poses(offsets), layout="XYZ", ray_indices=ids, ray_chunk_size=768, checkpoint=checkpoint,
        )
        return predicted - measured[ids]

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = residual(train).square().mean()
        loss.backward()
        return loss

    @torch.no_grad()
    def error():
        return (residual(test).norm() / measured[test].norm()).item()

    before = error()
    optimizer.step(closure)
    return {
        "device": str(image.device), "truth_mm": truth.tolist(), "fit_mm": offsets.detach().tolist(),
        "max_error_mm": (offsets.detach() - truth).abs().max().item(),
        "training_rays": train.numel(), "held_out_views": int(held_out.sum()),
        "initial_relative_l2": before, "final_relative_l2": error(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    result = refine(args.device, checkpoint=args.checkpoint)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.verify and not (result["max_error_mm"] < 1e-3 and result["final_relative_l2"] < 1e-4):
        raise ArithmeticError("Detector refinement failed the held-out projection or offset check.")
