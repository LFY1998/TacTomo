"""Checkpoint and train CG-SENSE on measured RRSG brain k-space.

    python benchmark_results/benchmark_mri_cg_sense.py --raw rawdata_brain_radial_96proj_12ch.h5 --device cuda

The training, supervision and untouched evaluation spokes are disjoint.
Only acquired training spokes determine the coil maps and compression basis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.mri import CoilTransform, NonCartesianMRI, estimate_coil_sensitivities

from benchmark_mri_noncartesian import _measure


def load_groups(path, size, device):
    import h5py

    with h5py.File(path) as source:
        data = np.asarray(source["rawdata"][0])
        coordinates = np.asarray(source["trajectory"])
    if data.shape != (512, 96, 12) or coordinates.shape != (3, 512, 96) or np.any(coordinates[2] != 0):
        raise ValueError("Expected the 2D RRSG 96-view, 512-sample, 12-channel brain acquisition.")
    trajectory = coordinates[[1, 0]].transpose(1, 2, 0)
    # Keep the original field of view while selecting the central disk at
    # lower resolution. The file stores cycles per FOV in kx,ky order.
    radius = np.linalg.norm(trajectory, axis=-1)
    spoke = np.arange(data.shape[1]) % 4
    groups = []
    for selection in (spoke % 2 == 0, spoke == 1, spoke == 3):
        selected = selection[None, :] & (radius <= size * 0.5)
        points = torch.as_tensor(trajectory[selected] / size, device=device)
        values = torch.as_tensor(data[selected].T.copy(), device=device)
        groups.append((points, values))
    return groups


def relative_l2(left, right):
    return float(((left - right).norm() / right.norm()).detach())


def relative_mse(prediction, expected):
    return (prediction - expected).abs().square().mean() / expected.abs().square().mean()


def prepare(path, size, coils, coil_batch_size, device):
    groups = load_groups(path, size, device)
    trajectory, values = groups[0]
    radial = torch.linalg.vector_norm(trajectory, dim=-1)
    compress = CoilTransform.fit(values[:, radial <= 0.12], n_coils=coils)
    relative_densities = radial / radial.mean()
    scale = values.abs().square().mean().sqrt()
    groups = [(coordinates, compress(raw / scale)) for coordinates, raw in groups]
    trajectory, values = groups[0]
    maps = estimate_coil_sensitivities(
        values, trajectory=trajectory, image_shape=(size, size), sample_weights=relative_densities,
    )
    experiments = [
        (NonCartesianMRI(
            (size, size), coordinates, backend="nufft", layout="HW", coil_sensitivities=maps,
            execution=ExecutionConfig(device=device, differentiable=True), coil_batch_size=coil_batch_size,
        ), raw)
        for coordinates, raw in groups
    ]
    return experiments, relative_densities


def compare_replay(model, values, prior, settings, interval, repeats, device, compare_batches):
    data = values.detach().requires_grad_()
    prior = prior.detach().requires_grad_()

    def operation(checkpoint_interval, system=model):
        estimate = system.reconstruct(data, **settings, prior_image=prior, checkpoint_interval=checkpoint_interval)
        gradients = torch.autograd.grad(estimate.abs().square().mean(), (data, prior))
        return estimate.detach(), tuple(gradient.detach() for gradient in gradients)

    def errors(predicted, expected):
        (image, (data_gradient, prior_gradient)) = predicted
        (reference, (reference_data, reference_prior)) = expected
        return {
            "image": relative_l2(image, reference),
            "data_gradient": relative_l2(data_gradient, reference_data),
            "prior_gradient": relative_l2(prior_gradient, reference_prior),
        }

    report = {
        "unrolled_forward_backward": _measure(lambda: operation(None), device, repeats),
        "checkpoint_forward_backward": _measure(lambda: operation(interval), device, repeats),
    }
    replay = operation(interval)
    report["replay_relative_l2"] = errors(replay, operation(None))
    if compare_batches:
        unbatched = NonCartesianMRI(
            model.image_shape, model.trajectory, backend="nufft", layout="HW",
            coil_sensitivities=model.coil_sensitivities, execution=model.execution,
        )
        report["checkpoint_batched_vs_unrolled_all_coils_relative_l2"] = errors(replay, operation(None, unbatched))
    return report


def train(experiments, initial, settings, interval, steps):
    (model, values), (supervisor, target), (validator, unseen) = experiments
    torch.manual_seed(12373)
    network = torch.nn.Sequential(
        torch.nn.Conv2d(2, 8, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(8, 2, 3, padding=1),
    ).to(initial.device)
    torch.nn.init.zeros_(network[-1].weight)
    torch.nn.init.zeros_(network[-1].bias)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.006)
    features = torch.view_as_real(initial.resolve_conj()).movedim(-1, 0).unsqueeze(0).contiguous()
    history = []
    for step in range(steps + 1):
        estimate = network(features)[0].movedim(0, -1).contiguous()
        prior = initial + torch.view_as_complex(estimate)
        image = model.reconstruct(values, **settings, prior_image=prior, checkpoint_interval=interval)
        loss = relative_mse(supervisor(image), target)
        with torch.no_grad():
            evaluation = relative_mse(validator(image), unseen)
        history.append({"supervision_nmse": float(loss.detach()), "untouched_nmse": float(evaluation)})
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.linalg.vector_norm(torch.cat([param.grad.flatten() for param in network.parameters()]))
        if not torch.isfinite(gradient_norm) or not gradient_norm > 0:
            raise RuntimeError("Expected a finite, nonzero gradient through checkpointed CG-SENSE.")
        history[-1]["gradient_norm"] = float(gradient_norm)
        optimizer.step()
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Original RRSG 96-view brain HDF5.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--coil-batch-size", type=int, help="Coils encoded simultaneously in NUFFT.")
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--checkpoint-interval", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 16 <= args.size <= 300 or not 1 <= args.coils <= 12 or args.steps < 0:
        parser.error("Use 16–300 pixels, 1–12 coils and a nonnegative step count.")
    if min(args.checkpoint_interval, args.iterations, args.repeats, args.threads) < 1:
        parser.error("Iterations, checkpoint interval, threads and repeats must be positive.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    experiments, weights = prepare(args.raw, args.size, args.coils, args.coil_batch_size, device)
    model, values = experiments[0]
    settings = {"iterations": args.iterations, "sample_weights": weights, "regularization": 0.1, "tolerance": 0.0}
    initial = model.reconstruct(values, iterations=4, sample_weights=weights, regularization=0.1).detach()
    replay = compare_replay(
        model, values, initial, settings, args.checkpoint_interval, args.repeats, device,
        compare_batches=args.coil_batch_size is not None and args.coil_batch_size < args.coils,
    )
    result = {
        "source": "ISMRM RRSG Challenge 1 measured 96-spoke brain HDF5",
        "source_sha256": hashlib.sha256(args.raw.read_bytes()).hexdigest(),
        "device": str(device), "torch": torch.__version__, "image_shape": model.image_shape, "coils": args.coils,
        "coil_batch_size": args.coil_batch_size,
        "sample_counts_train_supervise_untouched": [raw.shape[-1] for _, raw in experiments],
        "zero_based_spoke_indices_mod_4": {"train": [0, 2], "supervision": [1], "untouched": [3]},
        "iterations": args.iterations, "checkpoint_interval": args.checkpoint_interval, "repeats": args.repeats,
        **replay,
    }
    if args.steps:
        result["training"] = train(experiments, initial, settings, args.checkpoint_interval, args.steps)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
