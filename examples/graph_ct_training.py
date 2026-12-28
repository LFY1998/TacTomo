"""Replay one fixed CT data-consistency loss and its image gradient on CUDA."""

import argparse
import json
import statistics
import time

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry


def capture_gradient(scanner, image, observed):
    """Single caller, single stream, fixed measurements, first derivatives only."""
    static = image.detach().clone().requires_grad_()
    observed = observed.detach().clone()

    def objective(x):
        loss = (scanner(x) - observed).square().mean()
        return loss, torch.autograd.grad(loss, x)[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            objective(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        loss, gradient = objective(static)

    @torch.no_grad()
    def replay(x):
        # Retain the scanner, its calibration tables and the fixed target.
        # Graph nodes reference device addresses, not Python variables.
        if x.shape != static.shape or x.device != static.device or x.dtype != static.dtype:
            raise ValueError("Expected the same image shape, device and dtype as during capture.")
        static.copy_(x)
        graph.replay()
        return loss.clone(), gradient.clone()

    replay.resources = (scanner, observed)
    return objective, replay


def run(repeats=31, steps=20):
    torch.manual_seed(19)
    scanner = CTSimulator(
        FanBeamGeometry(512, 60, 912, 600, 400, detector_spacing=1.2),
        layout="HW", execution=ExecutionConfig(device="cuda", differentiable=True),
    )
    grid = torch.linspace(-1, 1, 512, device="cuda")
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    phantom = ((x / 0.72).square() + (y / 0.88).square() < 1).float()
    phantom += 0.6 * ((x - 0.24).square() + (y + 0.32).square() < 0.055)
    observed = scanner(phantom)
    image = torch.nn.Parameter(torch.randn_like(phantom) * 0.02)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    eager, replay = capture_gradient(scanner, image, observed)
    torch.cuda.synchronize()
    setup = (time.perf_counter() - start) * 1000
    resident = (torch.cuda.memory_allocated() - before) / 2**20
    times = {"eager": [], "graph": []}
    methods = [("eager", eager), ("graph", replay)]
    for i in range(4 + repeats):
        for name, operation in methods:
            start = time.perf_counter()
            operation(image)
            torch.cuda.synchronize()
            if i >= 4:
                times[name].append((time.perf_counter() - start) * 1000)
        methods.reverse()

    initial, ref = eager(image)
    value, grad = replay(image)
    torch.testing.assert_close(value, initial.detach())
    error = float((grad - ref).norm() / ref.norm())
    if not error < 1e-5:
        raise ArithmeticError("Invalid replay gradient.")
    # Adam remains outside capture. A network producing the image can instead
    # call prediction.backward(gradient) to continue through its own parameters.
    optimizer = torch.optim.Adam([image], lr=0.055)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _, image.grad = replay(image)
        optimizer.step()
    final, check = eager(image)
    loss, grad = replay(image)
    torch.testing.assert_close(loss, final.detach())
    if not (loss < initial.detach() and (grad - check).norm() < 1e-5 * check.norm()):
        raise ArithmeticError("Loss did not decrease or the updated gradient is incorrect.")
    torch.cuda.synchronize()
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__, repeats=repeats, steps=steps,
                setup_ms=setup, resident_mib=resident, relative_l2=error, initial_mse=initial.item(),
                final_mse=final.item(), median_ms={k: statistics.median(v) for k, v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("steps and repeats must be positive")
    print(json.dumps(run(args.repeats, args.steps), indent=2, allow_nan=False))
