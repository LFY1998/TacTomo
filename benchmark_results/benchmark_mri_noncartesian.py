"""Time radial non-Cartesian MRI and check selected samples against a dense DFT."""

import argparse
from itertools import product
import json
import math
import statistics
import time

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI


_MIB = 1024**2


def _phantom(size):
    axis = torch.linspace(-1, 1, size, dtype=torch.float32)
    row, column = axis[:, None], axis[None]
    image = torch.exp(-8 * (row.square() + (column + 0.15).square()))
    image = image * torch.exp(1j * (0.35 * row - 0.25 * column))
    coils = torch.stack([(1 + 0.3 * row).expand(size, size), torch.exp(1j * (row - column))])
    return image, coils


def _trajectory(spokes, readout):
    theta = torch.arange(spokes, dtype=torch.float32) * (math.pi / spokes)
    radius = torch.linspace(-0.5, 0.5, readout, dtype=torch.float32)
    return torch.stack(
        (theta.sin()[:, None] * radius, theta.cos()[:, None] * radius), dim=-1,
    ).reshape(-1, 2)


def _dense_reference(trajectory, image, coils):
    samples = len(trajectory)
    indices = np.linspace(0, samples - 1, min(samples, 24), dtype=int)
    size = image.shape[0]
    axis = np.arange(size) - size // 2
    points = trajectory.numpy().astype(np.float64)[indices]
    phase = points[:, 0, None, None] * axis[None, :, None] + points[:, 1, None, None] * axis[None, None]
    basis = np.exp(-2j * np.pi * phase) / size
    matrix = basis[None] * coils.numpy()[:, None]
    rng = np.random.default_rng(401)
    probe = (rng.normal(size=(2, len(indices))) + 1j * rng.normal(size=(2, len(indices)))).astype(np.complex64)
    expected = np.einsum("kshw,hw->ks", matrix, image.numpy())
    expected_adjoint = np.einsum("kshw,ks->hw", matrix.conj(), probe)
    sparse_probe = torch.zeros(2, samples, dtype=torch.complex64)
    sparse_probe[:, indices] = torch.from_numpy(probe)
    return indices, sparse_probe, expected, expected_adjoint


def _measure(operation, device, repeats):
    cuda = device.type == "cuda"
    operation()
    if cuda:
        torch.cuda.synchronize(device)
    times = []
    peak_bytes = None
    for _ in range(repeats):
        if cuda:
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        value = operation()
        if cuda:
            torch.cuda.synchronize(device)
            extra = torch.cuda.max_memory_allocated(device) - baseline
            peak_bytes = extra if peak_bytes is None else max(peak_bytes, extra)
        times.append((time.perf_counter() - start) * 1000)
        del value
    return {
        "median_ms": statistics.median(times),
        "cuda_peak_extra_mib": None if peak_bytes is None else peak_bytes / _MIB,
    }


def _relative_l2(actual, expected):
    delta = actual.detach().cpu().numpy() - expected
    return float(np.linalg.norm(delta) / np.linalg.norm(expected))


def run(size, spokes, readout, budgets, repeats, device, backends=("direct",)):
    cpu_image, coils = _phantom(size)
    trajectory = _trajectory(spokes, readout)
    indices, probe, expected, expected_adjoint = _dense_reference(trajectory, cpu_image, coils)
    image = cpu_image.to(device)
    differentiable_image = image.detach().requires_grad_()
    probe = probe.to(device)
    runs = []
    for backend, budget in product(backends, budgets):
        mri = NonCartesianMRI(
            (size, size), trajectory, layout="HW", coil_sensitivities=coils, backend=backend,
            workspace_bytes=int(budget * _MIB), execution=ExecutionConfig(device=device, differentiable=True),
        )

        def encode_backward():
            return torch.autograd.grad(mri(differentiable_image), differentiable_image, probe)[0]

        runs.append({
            "backend": backend,
            "workspace_mib": budget,
            "simulate": _measure(lambda: mri(image), device, repeats),
            "adjoint": _measure(lambda: mri.adjoint(probe), device, repeats),
            "forward_backward": _measure(encode_backward, device, repeats),
            "relative_l2": {
                "selected_forward_samples": _relative_l2(mri(image)[:, indices], expected),
                "adjoint_of_selected_samples": _relative_l2(mri.adjoint(probe), expected_adjoint),
                "gradient": _relative_l2(encode_backward(), expected_adjoint),
            },
        })
    return {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "dtype": "complex64",
        "shape": (size, size),
        "coils": 2,
        "spokes": spokes,
        "readout": readout,
        "samples": len(trajectory),
        "reference_samples": len(indices),
        "dense_basis_complex_mib": len(trajectory) * size**2 * 8 / _MIB,
        "torch_cpu_threads": torch.get_num_threads(),
        "repeats": repeats,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=("direct", "nufft"), nargs="+", default=("direct",))
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--spokes", type=int, default=40)
    parser.add_argument("--readout", type=int, default=64)
    parser.add_argument("--workspace-mib", type=float, nargs="+", default=(2.0, 16.0))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.size, args.spokes, args.readout, args.repeats, args.threads) < 1:
        parser.error("Size, spokes, readout, repeats, and threads must be positive.")
    if any(not math.isfinite(budget * _MIB) or budget * _MIB < 32 for budget in args.workspace_mib):
        parser.error("Each Fourier workspace must be finite and at least 32 bytes.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if device.type not in ("cpu", "cuda"):
        parser.error("Choose a CPU or CUDA device.")
    torch.set_num_threads(args.threads)
    print(json.dumps(run(
        args.size, args.spokes, args.readout, args.workspace_mib, args.repeats, device, args.backend,
    ), indent=2))


if __name__ == "__main__":
    main()
