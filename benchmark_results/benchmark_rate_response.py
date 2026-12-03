"""Measure the empirical CT readout against explicit per-ray response matrices."""

import argparse
import json

import torch

from tactomo.ct import RateDependentResponse
from tactomo.ct.rate_response import _RateDependentReadout

if __package__:
    from .benchmark_spectral_ct import measure
else:
    from benchmark_spectral_ct import measure


def benchmark(device, rays, n_knots, repeats):
    exposures, energy_bins, windows = 2, 64, 8
    generator = torch.Generator(device=device).manual_seed(520)
    photons = (torch.rand((rays, exposures, energy_bins), generator=generator, device=device) * 120).requires_grad_()
    probe = torch.randn((rays, exposures, windows), generator=generator, device=device)
    knots = torch.linspace(0.0, 6e5, n_knots, device=device, dtype=torch.float64)
    table = torch.rand((n_knots, windows, energy_bins), generator=generator, device=device)
    table = table / (0.5 + table.sum(dim=1, keepdim=True))
    exposure_times = (0.01, 0.02)
    time = knots.new_tensor(exposure_times)
    dead_time = 1e-7
    model = _RateDependentReadout(
        torch.linspace(30.0, 110.0, energy_bins, device=device),
        torch.ones((exposures, energy_bins), device=device),
        RateDependentResponse(knots, table, exposure_times, dead_time),
    )

    def dense(incident):
        rate = incident.sum(dim=-1).to(torch.float64) / time
        clipped = rate.clamp(knots[0], knots[-1])
        hi = torch.searchsorted(knots, clipped, right=True).clamp(1, n_knots - 1)
        ratio = ((clipped - knots[hi - 1]) / (knots[hi] - knots[hi - 1])).to(incident.dtype)
        matrix = torch.lerp(table[hi - 1], table[hi], ratio[..., None, None])
        assigned = (matrix * incident.unsqueeze(-2)).sum(-1)
        return assigned * (1 / (1 + dead_time * rate)).to(assigned.dtype).unsqueeze(-1)

    def gradient(operation):
        return torch.autograd.grad(operation(photons), photons, probe)[0]

    with torch.no_grad():
        torch.testing.assert_close(model.photon_means(photons), dense(photons), rtol=5e-6, atol=3e-4)
    reference = gradient(dense)
    actual = gradient(model.photon_means)
    error = float(torch.linalg.vector_norm(actual - reference) / torch.linalg.vector_norm(reference))
    if error > 1e-5:
        raise RuntimeError(f"Gradient relative L2 exceeded tolerance: {error:.3g}")
    del reference, actual
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "shape_ray_exposure_energy_window_knot": [rays, exposures, energy_bins, windows, n_knots],
        "relative_gradient_l2": error,
        "dense_reference_forward_backward": measure(lambda: gradient(dense), repeats, device),
        "bounded_readout_forward_backward": measure(lambda: gradient(model.photon_means), repeats, device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rays", type=int, default=16_384)
    parser.add_argument("--knots", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if min(args.rays, args.repeats) < 1 or args.knots < 2:
        parser.error("Use positive rays and repeats and at least two rate knots.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    elif not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    print(json.dumps(benchmark(device, args.rays, args.knots, args.repeats), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
