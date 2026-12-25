"""Fit a continuous attenuation field to sparse CT views, then render it."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from tactomo import ExecutionConfig
from tactomo.ct import ContinuousCTProjector, CTSimulator, FanBeamGeometry, ParallelBeamGeometry


class GaussianField(nn.Module):
    """Scalar attenuation in inverse millimeters, evaluated in normalized XY."""

    def __init__(self, device):
        super().__init__()
        axis = torch.linspace(-0.85, 0.85, 7, device=device)
        self.register_buffer("centers", torch.cartesian_prod(axis, axis))
        self.coefficients = nn.Parameter(torch.full((len(self.centers),), -3.5, device=device))

    def forward(self, xy):
        distance = ((xy[:, None] - self.centers) / 0.24).square().sum(-1)
        weights = 0.02 * nn.functional.softplus(self.coefficients)
        return torch.exp(-0.5 * distance) @ weights


def phantom(xy):
    x, y = xy.unbind(-1)
    body = ((x + 0.02) / 0.53).square() + ((y - 0.08) / 0.48).square()
    left = ((x + 0.38) / 0.17).square() + ((y - 0.24) / 0.20).square()
    right = ((x - 0.27) / 0.15).square() + ((y + 0.27) / 0.14).square()
    return 0.017 * (-body).exp() + 0.018 * (-left).exp() + 0.011 * (-right).exp()


def relative_l2(actual, expected):
    return float((actual - expected).norm() / expected.norm())


def save_figure(path, expected, fitted, geometry):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 3.4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    center_x, center_y = geometry.image_center
    fov_y, fov_x = geometry.fov_2d
    extent = (center_x - fov_x / 2, center_x + fov_x / 2, center_y - fov_y / 2, center_y + fov_y / 2)
    reference_maximum = float(expected.max())
    for ax, values, title in zip(axes, (expected, fitted, (expected - fitted).abs()),
                                 ("Reference", "Fitted continuous field", "Absolute error")):
        shown = ax.imshow(values.cpu().numpy(), origin="lower", extent=extent,
                          cmap="gray", vmin=0, vmax=reference_maximum)
        ax.set(title=title, xlabel="X (mm)")
    axes[0].set_ylabel("Y (mm)")
    figure.colorbar(shown, ax=axes, shrink=0.8, label="Attenuation (1/mm)")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beam", choices=("parallel", "fan"), default="parallel")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--image-shape", nargs=2, type=int, metavar=("H", "W"), default=(96, 112))
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--checkpoint", action="store_true", help="Recompute field activations in backward.")
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or min(args.image_shape) < 1:
        parser.error("--steps and both --image-shape dimensions must be positive.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    options = dict(pixel_size=0.9, detector_spacing=1.4, detector_offset=0.7, image_center=(8.0, -3.0))
    if args.beam == "fan":
        geometry = FanBeamGeometry((48, 56), 15, 96, 85.0, 55.0, **options)
    else:
        geometry = ParallelBeamGeometry((48, 56), 15, 64, **options)
    continuous = ContinuousCTProjector(geometry, device=device, coordinates="normalized")
    native = CTSimulator(geometry, layout="HW", execution=ExecutionConfig(device=device))
    with torch.no_grad():
        measurements = native.project(continuous.render(phantom))
        reference = continuous.render(phantom, args.image_shape)
    use_views = torch.arange(geometry.n_views, device=device).remainder(4) != 3
    valid = use_views[:, None].expand_as(measurements)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    field = GaussianField(device)
    optimizer = torch.optim.Adam(field.parameters(), lr=0.09)
    measurement_scale = measurements.max()

    @torch.no_grad()
    def evaluate():
        prediction = continuous.project(field, samples_per_ray=96, ray_chunk_size=64)
        fitted = continuous.render(field, args.image_shape, point_chunk_size=1024)
        return fitted, {
            "training_ray_relative_l2": relative_l2(prediction[valid], measurements[valid]),
            "held_out_ray_relative_l2": relative_l2(prediction[~valid], measurements[~valid]),
            "image_relative_l2": relative_l2(fitted, reference),
        }

    _, initial = evaluate()
    for step in range(args.steps):
        batch = continuous.sample_rays(measurements, 192, valid_mask=valid, generator=generator)
        samples = 24 if step < args.steps // 2 else 64
        prediction = continuous.project(
            field, batch.ray_indices, samples_per_ray=samples, jitter=True, generator=generator,
            ray_chunk_size=48, checkpoint=args.checkpoint,
        )
        image = continuous.render(field, (24, 28), point_chunk_size=224, checkpoint=args.checkpoint)
        data_loss = ((prediction - batch.measurements) / measurement_scale).square().mean()
        tv = image.diff(dim=0).abs().mean() + image.diff(dim=1).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        (data_loss + 0.25 * tv).backward()
        optimizer.step()

    fitted, final = evaluate()
    print(json.dumps({
        "device": str(measurements.device),
        "beam": args.beam,
        "training_views": int(use_views.sum()),
        "held_out_views": int((~use_views).sum()),
        "render_shape": list(fitted.shape),
        "initial": initial,
        "final": final,
    }, indent=2, allow_nan=False))
    if args.verify and not all(final[name] < 0.6 * initial[name] for name in initial):
        raise SystemExit("The fit did not achieve the expected error reduction.")
    if args.figure:
        save_figure(args.figure, reference, fitted, geometry)


if __name__ == "__main__":
    main()
