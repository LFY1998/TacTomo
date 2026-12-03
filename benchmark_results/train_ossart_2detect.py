#!/usr/bin/env python3
"""Train a small readout correction through OS-SART on measured 2DeteCT.

Each split uses distinct physical acquisition angles from the pinned slice 4531.
Low-dose views enter the reconstruction. Disjoint high-dose views define the
training loss, and the third angle set evaluates independent high-dose readouts.
Install matplotlib for --figure or astra-toolbox==2.5.0 for --astra-reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, OSSARTConfig, intensity_to_line_integrals
from validate_2detect_raw import (
    ARCHIVE_SHA256, ARCHIVE_URL, BINNED_DETECTOR_PITCH_MM, DATASET, DETECTORS, FOV_MM, PAPER,
    PROJECTIONS, SLICE, SOURCE_TO_AXIS_MM, SOURCE_TO_DETECTOR_MM, calibrate, geometry, heldout_metrics, read_case,
)


CORRECTION_LIMIT = 0.12
LEARNING_RATE = 0.018
KERNEL_WIDTH = 9
RELAXATION = 1.0
RELAXATION_DECAY = 0.999
RELAXATION_MIN = 0.5


def split_views(count):
    stride, remainder = divmod(PROJECTIONS, count)
    if remainder or stride < 3:
        raise ValueError("Views per partition must divide 3600 and leave room for three distinct angular phases")
    return tuple(slice(offset, PROJECTIONS, stride) for offset in (0, stride // 3, 2 * stride // 3))


def astra_reference(low_lines, high, reconstruction, heldout, image_size, iterations, subsets, native_images):
    import astra

    half = FOV_MM / 2
    volume = astra.create_vol_geom(image_size, image_size, -half, half, -half, half)

    def matrix(indices):
        angles = 2 * np.pi * indices / PROJECTIONS
        panel = astra.create_proj_geom(
            "fanflat", BINNED_DETECTOR_PITCH_MM, DETECTORS, angles,
            SOURCE_TO_AXIS_MM, SOURCE_TO_DETECTOR_MM - SOURCE_TO_AXIS_MM,
        )
        projector = astra.create_projector("line_fanflat", panel, volume)
        try:
            matrix_id = astra.projector.matrix(projector)
            try:
                return astra.matrix.get(matrix_id)
            finally:
                astra.matrix.delete(matrix_id)
        finally:
            astra.projector.delete(projector)

    def inverse_sensitivity(weight):
        values = np.asarray(weight).ravel()
        return np.divide(1, values, out=np.zeros_like(values), where=values > 0)

    train = np.arange(reconstruction.start, reconstruction.stop, reconstruction.step)
    blocks = []
    for subset in range(subsets):
        system = matrix(train[subset::subsets])
        # ASTRA has the opposite U direction and decreasing physical Y rows.
        measurements = low_lines[reconstruction][subset::subsets, ::-1].ravel()
        rows = inverse_sensitivity(system.sum(axis=1))
        columns = inverse_sensitivity(system.sum(axis=0))
        blocks.append((system, measurements, rows, columns))
    image = np.zeros(image_size**2)
    for iteration in range(iterations):
        relaxation = max(RELAXATION_MIN, RELAXATION * RELAXATION_DECAY**iteration)
        for system, measurements, rows, columns in blocks:
            residual = rows * (measurements - system @ image)
            image = np.maximum(image + relaxation * columns * (system.T @ residual), 0)

    test = np.arange(heldout.start, heldout.stop, heldout.step)
    test_system = matrix(test)

    def test_metrics(vector):
        predicted = (test_system @ vector).reshape(-1, DETECTORS)[:, ::-1]
        return heldout_metrics(predicted, high, heldout)

    baseline_image = image.reshape(image_size, image_size)[::-1]
    return {
        "version": astra.__version__,
        "projector": "ASTRA CPU line_fanflat sparse ray–pixel intersection matrix",
        "baseline": test_metrics(image),
        "tactomo_before_via_astra": test_metrics(native_images[0][::-1].ravel()),
        "tactomo_after_via_astra": test_metrics(native_images[1][::-1].ravel()),
        "tactomo_before_relative_l2_to_astra_image": float(
            np.linalg.norm(native_images[0] - baseline_image) / np.linalg.norm(baseline_image)
        ),
    }


def validate(path, *, device, image_size, views, iterations, subsets, steps, use_astra=False):
    device = torch.device(device)
    reconstruction, supervisor, heldout = split_views(views)
    raw, _ = read_case(path)
    low, high = calibrate(raw["low_dose"]), calibrate(raw["high_dose"])
    if not (low["valid"][reconstruction].all() and high["valid"][supervisor].all()):
        raise ValueError("The reconstruction and supervision splits must contain positive net readouts")

    execution = ExecutionConfig(device=device, differentiable=True)
    solver = CTSimulator(
        geometry(image_size, views, reconstruction.start), layout="BCHW", execution=execution,
        reconstruction=OSSARTConfig(
            max_iterations=iterations, n_subsets=subsets, tolerance=0.0,
            nonnegative=True, shuffle_subsets=False, subset_mode="interleaved",
            relaxation=RELAXATION, relaxation_decay=RELAXATION_DECAY, relaxation_min=RELAXATION_MIN,
        ),
    )
    supervision_operator = CTSimulator(geometry(image_size, views, supervisor.start), layout="BCHW", execution=execution)
    test_operator = CTSimulator(
        geometry(image_size, views, heldout.start), layout="BCHW", execution=ExecutionConfig(device=device),
    )

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float32)[None, None]

    low_raw = tensor(low["raw"][reconstruction])
    low_dark = tensor(low["dark"])
    low_flat = tensor(low["flat"])
    low_log = tensor(low["line"][reconstruction])
    measured_high_transmission = (tensor(high["raw"][supervisor]) - tensor(high["dark"])) / (
        tensor(high["flat"]) - tensor(high["dark"])
    )
    corrector = torch.nn.Conv2d(
        1, 1, (1, KERNEL_WIDTH), padding=(0, KERNEL_WIDTH // 2), padding_mode="replicate", device=device,
    )
    with torch.no_grad():
        corrector.weight.zero_()
        corrector.bias.zero_()
    optimizer = torch.optim.Adam(corrector.parameters(), lr=LEARNING_RATE)

    def forward():
        log_gain = CORRECTION_LIMIT * corrector(low_log / 2).tanh()
        corrected_raw = low_raw + (low_raw - low_dark) * torch.expm1(log_gain)
        line = intensity_to_line_integrals(corrected_raw, flat=low_flat, dark=low_dark)
        attenuation = solver.reconstruct(line)
        predicted = torch.exp(-supervision_operator.project(attenuation))
        return attenuation, (predicted - measured_high_transmission).square().mean()

    @torch.no_grad()
    def assess():
        attenuation, loss = forward()
        test_line = test_operator.project(attenuation)[0, 0].cpu().numpy()
        metrics = {
            "supervision_transmission_mse": float(loss),
            "heldout_high_dose": heldout_metrics(test_line, high, heldout),
        }
        return metrics, attenuation[0, 0].cpu().numpy(), test_line

    before, before_image, before_line = assess()
    losses = []
    grad_norms = []
    allocation = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        allocation_start = torch.cuda.memory_allocated(device)
    start = perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        attenuation, loss = forward()
        loss.backward()
        gradients = [parameter.grad for parameter in corrector.parameters()]
        if any(gradient is None for gradient in gradients):
            raise RuntimeError("A readout correction parameter did not receive a gradient")
        gradient_norm = torch.linalg.vector_norm(torch.cat([gradient.reshape(-1) for gradient in gradients]))
        grad_norms.append(float(gradient_norm))
        losses.append(float(loss.detach()))
        if not np.isfinite(grad_norms[-1]) or not np.isfinite(losses[-1]):
            raise RuntimeError("Measured OS-SART training produced a non-finite loss or gradient")
        optimizer.step()
        del attenuation, loss, gradient_norm, gradients
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocation.append(torch.cuda.memory_allocated(device))
    elapsed = perf_counter() - start
    training_peak = torch.cuda.max_memory_allocated(device) - allocation_start if allocation else None
    after, after_image, after_line = assess()
    if not any(norm > 0 for norm in grad_norms):
        raise RuntimeError("No gradient reached the trainable raw readout correction")

    report = {
        "paper": PAPER,
        "dataset": DATASET,
        "archive": ARCHIVE_URL,
        "archive_sha256": ARCHIVE_SHA256,
        "slice": SLICE,
        "torch": torch.__version__,
        "device": str(device),
        "image_shape_yx": [image_size, image_size],
        "views_per_partition": views,
        "zero_based_reconstruction_low_dose_indices": list(range(reconstruction.start, PROJECTIONS, reconstruction.step)),
        "zero_based_supervision_high_dose_indices": list(range(supervisor.start, PROJECTIONS, supervisor.step)),
        "zero_based_heldout_high_dose_indices": list(range(heldout.start, PROJECTIONS, heldout.step)),
        "nonnegative_ossart_iterations": iterations,
        "ossart_subsets": subsets,
        "ossart_subset_order": "interleaved, fixed",
        "ossart_initial_relaxation": RELAXATION,
        "ossart_relaxation_decay": RELAXATION_DECAY,
        "ossart_minimum_relaxation": RELAXATION_MIN,
        "objective": "Mean squared difference against measured high-dose flat/dark-normalized transmission",
        "learnable_parameters": sum(p.numel() for p in corrector.parameters()),
        "readout_correction_max_absolute_log_gain": CORRECTION_LIMIT,
        "adam_learning_rate": LEARNING_RATE,
        "adam_steps": steps,
        "train_seconds": elapsed,
        "loss_by_step_before_update": losses,
        "parameter_gradient_norm_by_step": grad_norms,
        "before_training": before,
        "after_training": after,
        "scope": "One physical slice, separate angles and dose acquisitions. The published references are averages.",
    }
    if allocation:
        report["cuda_training_peak_allocated_extra_bytes"] = training_peak
        report["cuda_post_step_allocated_bytes"] = allocation
    if use_astra:
        report["astra_reference"] = astra_reference(
            low["line"], high, reconstruction, heldout, image_size, iterations, subsets, (before_image, after_image),
        )
    arrays = {
        "heldout_acquisition_indices": np.arange(heldout.start, PROJECTIONS, heldout.step),
        "before_attenuation_mm_inv": before_image,
        "after_attenuation_mm_inv": after_image,
        "before_heldout_line_integrals": before_line,
        "after_heldout_line_integrals": after_line,
        "measured_heldout_high_dose_raw": high["raw"][heldout],
        "measured_high_dose_dark": high["dark"],
        "measured_high_dose_flat": high["flat"],
    }
    return report, arrays


def save_figure(path, report, arrays):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 3.9), layout="constrained")
    progress, profile, residual = figure.subplots(1, 3)
    losses = [*report["loss_by_step_before_update"], report["after_training"]["supervision_transmission_mse"]]
    progress.plot(np.arange(len(losses)), losses, marker="o", markersize=3, color="#2C6E99")
    progress.set(title="Training on separate high-dose views", xlabel="Adam step", ylabel="Transmission MSE")

    # The first held-out acquisition is fixed by the angle partition.
    view = int(arrays["heldout_acquisition_indices"][0])
    observed = arrays["measured_heldout_high_dose_raw"][0]
    dark = arrays["measured_high_dose_dark"][0]
    net_air = arrays["measured_high_dose_flat"][0] - dark
    measured_transmission = (observed - dark) / net_air
    profile.plot(measured_transmission, color="#24292F", linewidth=1.45, label="Measured high dose")
    for stage, label, color in (("before", "Before training", "#2C6E99"), ("after", "After training", "#B75832")):
        predicted = np.exp(-arrays[f"{stage}_heldout_line_integrals"][0])
        profile.plot(predicted, color=color, linewidth=1.15, label=label)
        residual.plot(dark + net_air * predicted - observed, color=color, linewidth=1, label=label)
    profile.set(title=f"Held-out view {view}", xlabel="Detector bin", ylabel="Transmission")
    profile.legend(frameon=False, loc="upper center", fontsize=8)
    residual.axhline(0, color="#24292F", alpha=0.28, linewidth=0.8)
    residual.set(title="Held-out readout residual", xlabel="Detector bin", ylabel="Predicted − measured (binned units)")
    for axis in (progress, profile, residual):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.18)
    figure.suptitle("2DeteCT · Measured readout calibration through OS-SART", fontsize=13)
    figure.savefig(path, dpi=170, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"Obtain the pinned measured slice from {ARCHIVE_URL}")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--views", type=int, default=60, help="Views in each of three angular partitions")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--subsets", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-arrays", type=Path)
    parser.add_argument("--figure", type=Path, help="Save training loss and a matched held-out profile")
    parser.add_argument("--astra-reference", action="store_true", help="Run a separate ASTRA CPU sparse-matrix reference")
    args = parser.parse_args()
    if min(args.image_size, args.views, args.iterations, args.subsets, args.steps) < 1:
        parser.error("Image size, views, iterations, subsets and training steps must be positive")
    if args.subsets > args.views:
        parser.error("Subsets cannot outnumber the reconstruction views")
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    try:
        split_views(args.views)
    except ValueError as error:
        parser.error(str(error))
    report, arrays = validate(
        args.archive, device=args.device, image_size=args.image_size, views=args.views,
        iterations=args.iterations, subsets=args.subsets, steps=args.steps, use_astra=args.astra_reference,
    )
    formatted = json.dumps(report, indent=2, allow_nan=False)
    print(formatted)
    if args.output is not None:
        args.output.write_text(formatted + "\n", encoding="utf-8")
    if args.save_arrays is not None:
        np.savez_compressed(args.save_arrays, **arrays)
    if args.figure is not None:
        save_figure(args.figure, report, arrays)


if __name__ == "__main__":
    main()
