import time
import argparse
from typing import Dict, Optional

import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ParallelBeamGeometry,
    FanBeamGeometry,
    ParallelBeamProjector,
    FanBeamProjector,
)


def build_parallel_geometry(img: int, n_angles: int, n_det: int) -> ParallelBeamGeometry:
    """Create a simple parallel-beam geometry for testing."""
    return ParallelBeamGeometry(
        image_size=img,
        n_angles=n_angles,
        n_detectors=n_det,
        detector_spacing=1.0,
        pixel_size=1.0,
        unit="mm",
    )


def build_fan_geometry(img: int, n_angles: int, n_det: int) -> FanBeamGeometry:
    """Create a simple fan-beam geometry for testing."""
    return FanBeamGeometry(
        image_size=img,
        n_angles=n_angles,
        n_detectors=n_det,
        source_distance=500.0,
        detector_distance=500.0,
        detector_spacing=1.0,
        pixel_size=1.0,
        unit="mm",
    )


def _sync(device: torch.device) -> None:
    """Synchronize device to make timing meaningful on CUDA."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def adjoint_dot_test_forward(projector, device: torch.device) -> Dict[str, float]:
    """Run dot(Ax, w) vs dot(x, A^T w) test for the forward operator.

    Args:
        projector: ParallelBeamProjector or FanBeamProjector (grad_enabled=True).
        device: torch.device.

    Returns:
        Dict with dot products, relative error, and gradient finiteness flag.
    """
    img_size = projector.geometry.img_size_2d[0]
    x = torch.randn(1, 1, img_size, img_size, device=device, requires_grad=True)
    y = projector.project(x)
    w = torch.randn_like(y)
    dot_primal = (y * w).sum()
    x.grad = None
    dot_primal.backward()
    dot_adjoint = (x.detach() * x.grad).sum()
    rel_err = float(torch.abs(dot_primal.detach() - dot_adjoint) / (torch.abs(dot_primal.detach()) + 1e-6))
    return {
        "dot_primal": float(dot_primal.detach()),
        "dot_adjoint": float(dot_adjoint.detach()),
        "relative_error": rel_err,
        "grad_finite": bool(torch.isfinite(x.grad).all()),
    }


def adjoint_dot_test_backward(projector, device: torch.device) -> Dict[str, float]:
    """Run dot(Bs, z) vs dot(s, B^T z) test for the backprojection operator.

    Args:
        projector: ParallelBeamProjector or FanBeamProjector (grad_enabled=True).
        device: torch.device.

    Returns:
        Dict with dot products, relative error, and gradient finiteness flag.
    """
    img_size = projector.geometry.img_size_2d[0]
    n_angles = projector.geometry.n_angles
    n_det = projector.geometry.n_detectors
    s = torch.randn(1, 1, n_angles, n_det, device=device, requires_grad=True)
    img = projector.adjoint(s)
    z = torch.randn_like(img)
    dot_primal = (img * z).sum()
    s.grad = None
    dot_primal.backward()
    dot_adjoint = (s.detach() * s.grad).sum()
    rel_err = float(torch.abs(dot_primal.detach() - dot_adjoint) / (torch.abs(dot_primal.detach()) + 1e-6))
    return {
        "dot_primal": float(dot_primal.detach()),
        "dot_adjoint": float(dot_adjoint.detach()),
        "relative_error": rel_err,
        "grad_finite": bool(torch.isfinite(s.grad).all()),
    }


def finite_difference_directional_test_forward(
    projector_grad,
    projector_nograd,
    device: torch.device,
    eps: float = 1e-3,
) -> Dict[str, float]:
    """Directional finite-difference check for A(image) autodiff gradient.

    Test scalar function f(x) = dot(A(x), w):
        - Autodiff gradient g = df/dx = A^T w
        - Directional derivative: dot(g, dx)
        - FD approximation: (f(x+eps*dx) - f(x-eps*dx)) / (2*eps)

    Args:
        projector_grad: grad-enabled projector (uses autograd Function).
        projector_nograd: no-grad projector.
        device: torch.device.
        eps: finite difference step.
    """
    img_size = projector_grad.geometry.img_size_2d[0]
    x0 = torch.randn(1, 1, img_size, img_size, device=device)
    dx = torch.randn_like(x0)
    dx = dx / (dx.norm() + 1e-6)

    x = x0.clone().detach().requires_grad_(True)
    y = projector_grad.project(x)
    w = torch.randn_like(y)
    f = (y * w).sum()
    x.grad = None
    f.backward()
    g = x.grad
    if g is None:
        raise RuntimeError("Autodiff gradient for forward operator is None.")

    directional_autodiff = float((g * dx).sum().detach())

    with torch.no_grad():
        f_p = float((projector_nograd.project(x0 + eps * dx) * w).sum().detach())
        f_m = float((projector_nograd.project(x0 - eps * dx) * w).sum().detach())
    directional_fd = (f_p - f_m) / (2.0 * eps)
    rel_err = abs(directional_autodiff - directional_fd) / (abs(directional_fd) + 1e-6)
    return {
        "directional_autodiff": directional_autodiff,
        "directional_fd": directional_fd,
        "relative_error": float(rel_err),
        "grad_finite": bool(torch.isfinite(g).all()),
    }


def finite_difference_directional_test_backward(
    projector_grad,
    projector_nograd,
    device: torch.device,
    eps: float = 1e-3,
) -> Dict[str, float]:
    """Directional finite-difference check for B(sinogram) autodiff gradient.

    Test scalar function f(s) = dot(B(s), z):
        - Autodiff gradient g = df/ds = B^T z
        - Directional derivative: dot(g, ds)
        - FD approximation: (f(s+eps*ds) - f(s-eps*ds)) / (2*eps)
    """
    n_angles = projector_grad.geometry.n_angles
    n_det = projector_grad.geometry.n_detectors
    s0 = torch.randn(1, 1, n_angles, n_det, device=device)
    ds = torch.randn_like(s0)
    ds = ds / (ds.norm() + 1e-6)

    s = s0.clone().detach().requires_grad_(True)
    img = projector_grad.adjoint(s)
    z = torch.randn_like(img)
    f = (img * z).sum()
    s.grad = None
    f.backward()
    g = s.grad
    if g is None:
        raise RuntimeError("Autodiff gradient for backprojection operator is None.")

    directional_autodiff = float((g * ds).sum().detach())

    with torch.no_grad():
        f_p = float((projector_nograd.adjoint(s0 + eps * ds) * z).sum().detach())
        f_m = float((projector_nograd.adjoint(s0 - eps * ds) * z).sum().detach())
    directional_fd = (f_p - f_m) / (2.0 * eps)
    rel_err = abs(directional_autodiff - directional_fd) / (abs(directional_fd) + 1e-6)
    return {
        "directional_autodiff": directional_autodiff,
        "directional_fd": directional_fd,
        "relative_error": float(rel_err),
        "grad_finite": bool(torch.isfinite(g).all()),
    }


def perf_compare(
    projector_grad,
    projector_nograd,
    device: torch.device,
    iters: int = 10,
    warmup: int = 2,
) -> Dict[str, float]:
    """Compare performance between grad-enabled and no-grad paths.

    Metrics:
        - forward_ms: A(x) forward only (grad-enabled vs no-grad)
        - backproj_ms: B(s) forward only (grad-enabled vs no-grad)
        - adjoint_ms: time of A^T (autodiff backward of forward)
        - bt_ms: time of B^T (autodiff backward of backprojection)
    """
    img_size = projector_grad.geometry.img_size_2d[0]
    n_angles = projector_grad.geometry.n_angles
    n_det = projector_grad.geometry.n_detectors

    x = torch.randn(1, 1, img_size, img_size, device=device)
    s = torch.randn(1, 1, n_angles, n_det, device=device)

    # Warmup to compile the native kernels.
    for _ in range(max(0, warmup)):
        with torch.no_grad():
            _ = projector_nograd.project(x)
            _ = projector_nograd.adjoint(s)
        x_w = x.clone().detach().requires_grad_(True)
        y_w = projector_grad.project(x_w)
        y_w.sum().backward()
        s_w = s.clone().detach().requires_grad_(True)
        img_w = projector_grad.adjoint(s_w)
        img_w.sum().backward()

    # Forward timing (A)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        x_g = x.detach().clone().requires_grad_(True)
        _ = projector_grad.project(x_g)
    _sync(device)
    forward_grad_ms = (time.perf_counter() - t0) * 1000 / iters

    _sync(device)
    t1 = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad():
            _ = projector_nograd.project(x)
    _sync(device)
    forward_nograd_ms = (time.perf_counter() - t1) * 1000 / iters

    # Backprojection timing (B)
    _sync(device)
    t2 = time.perf_counter()
    for _ in range(iters):
        s_g = s.detach().clone().requires_grad_(True)
        _ = projector_grad.adjoint(s_g)
    _sync(device)
    backproj_grad_ms = (time.perf_counter() - t2) * 1000 / iters

    _sync(device)
    t3 = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad():
            _ = projector_nograd.adjoint(s)
    _sync(device)
    backproj_nograd_ms = (time.perf_counter() - t3) * 1000 / iters

    # Adjoint timing (A^T via backward of forward)
    w = torch.randn(1, 1, n_angles, n_det, device=device)
    _sync(device)
    t4 = time.perf_counter()
    for _ in range(iters):
        x_g = x.detach().clone().requires_grad_(True)
        y = projector_grad.project(x_g)
        loss = (y * w).sum()
        loss.backward()
    _sync(device)
    adjoint_ms = (time.perf_counter() - t4) * 1000 / iters

    # B^T timing (backward of backprojection)
    z = torch.randn(1, 1, img_size, img_size, device=device)
    _sync(device)
    t5 = time.perf_counter()
    for _ in range(iters):
        s_g = s.detach().clone().requires_grad_(True)
        img = projector_grad.adjoint(s_g)
        loss = (img * z).sum()
        loss.backward()
    _sync(device)
    bt_ms = (time.perf_counter() - t5) * 1000 / iters

    return {
        "forward_grad_ms": forward_grad_ms,
        "forward_nograd_ms": forward_nograd_ms,
        "forward_speedup_x": forward_nograd_ms / forward_grad_ms if forward_grad_ms else float("inf"),
        "backproj_grad_ms": backproj_grad_ms,
        "backproj_nograd_ms": backproj_nograd_ms,
        "backproj_speedup_x": backproj_nograd_ms / backproj_grad_ms if backproj_grad_ms else float("inf"),
        "adjoint_ms": adjoint_ms,
        "bt_ms": bt_ms,
    }


def run_suite(
    device: torch.device,
    img: int,
    n_angles: int,
    n_det: int,
    iters: int,
    eps: float,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run gradient correctness and performance tests for parallel and fan beams."""
    torch.manual_seed(0)

    # Parallel
    para_geom = build_parallel_geometry(img, n_angles, n_det)
    para_proj_grad = ParallelBeamProjector(
        para_geom,
        layout="BCHW",
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    para_proj_nograd = ParallelBeamProjector(
        para_geom,
        layout="BCHW",
        execution=ExecutionConfig(device=device),
    )

    # Fan
    fan_geom = build_fan_geometry(img, n_angles, n_det)
    fan_proj_grad = FanBeamProjector(
        fan_geom,
        layout="BCHW",
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    fan_proj_nograd = FanBeamProjector(
        fan_geom,
        layout="BCHW",
        execution=ExecutionConfig(device=device),
    )

    report: Dict[str, Dict[str, Dict[str, float]]] = {
        "parallel": {
            "forward_adjoint_dot": adjoint_dot_test_forward(para_proj_grad, device),
            "forward_finite_diff": finite_difference_directional_test_forward(
                para_proj_grad, para_proj_nograd, device, eps=eps
            ),
            "backward_adjoint_dot": adjoint_dot_test_backward(para_proj_grad, device),
            "backward_finite_diff": finite_difference_directional_test_backward(
                para_proj_grad, para_proj_nograd, device, eps=eps
            ),
            "performance": perf_compare(para_proj_grad, para_proj_nograd, device, iters=iters),
        },
        "fan": {
            "forward_adjoint_dot": adjoint_dot_test_forward(fan_proj_grad, device),
            "forward_finite_diff": finite_difference_directional_test_forward(
                fan_proj_grad, fan_proj_nograd, device, eps=eps
            ),
            "backward_adjoint_dot": adjoint_dot_test_backward(fan_proj_grad, device),
            "backward_finite_diff": finite_difference_directional_test_backward(
                fan_proj_grad, fan_proj_nograd, device, eps=eps
            ),
            "performance": perf_compare(fan_proj_grad, fan_proj_nograd, device, iters=iters),
        },
    }
    return report


def format_report(report: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    """Convert report dict to a readable string."""
    lines = []
    for name, sub in report.items():
        lines.append(f"[{name}]")
        fa = sub["forward_adjoint_dot"]
        lines.append(
            f"  Forward adjoint: dot_primal={fa['dot_primal']:.4f}, dot_adjoint={fa['dot_adjoint']:.4f}, "
            f"rel_err={fa['relative_error']:.3e}, finite_grad={fa['grad_finite']}"
        )
        ffd = sub["forward_finite_diff"]
        lines.append(
            f"  Forward finite-diff: autodiff={ffd['directional_autodiff']:.4e}, fd={ffd['directional_fd']:.4e}, "
            f"rel_err={ffd['relative_error']:.3e}, finite_grad={ffd['grad_finite']}"
        )

        ba = sub["backward_adjoint_dot"]
        lines.append(
            f"  Backward adjoint: dot_primal={ba['dot_primal']:.4f}, dot_adjoint={ba['dot_adjoint']:.4f}, "
            f"rel_err={ba['relative_error']:.3e}, finite_grad={ba['grad_finite']}"
        )
        bfd = sub["backward_finite_diff"]
        lines.append(
            f"  Backward finite-diff: autodiff={bfd['directional_autodiff']:.4e}, fd={bfd['directional_fd']:.4e}, "
            f"rel_err={bfd['relative_error']:.3e}, finite_grad={bfd['grad_finite']}"
        )

        perf = sub["performance"]
        lines.append(f"  Perf (forward A): grad={perf['forward_grad_ms']:.2f} ms, no_grad={perf['forward_nograd_ms']:.2f} ms, speedup={perf['forward_speedup_x']:.2f}x")
        lines.append(f"  Perf (backproj B): grad={perf['backproj_grad_ms']:.2f} ms, no_grad={perf['backproj_nograd_ms']:.2f} ms, speedup={perf['backproj_speedup_x']:.2f}x")
        lines.append(f"  Perf (adjoint A^T via backward): {perf['adjoint_ms']:.2f} ms")
        lines.append(f"  Perf (B^T via backward): {perf['bt_ms']:.2f} ms")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Gradient correctness & performance report for CT projectors.")
    parser.add_argument("--img", type=int, default=64, help="Image size (square).")
    parser.add_argument("--angles", type=int, default=90, help="Number of projection angles.")
    parser.add_argument("--det", type=int, default=90, help="Number of detectors.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu.")
    parser.add_argument("--iters", type=int, default=10, help="Iterations for performance timing.")
    parser.add_argument("--eps", type=float, default=1e-2, help="Finite-difference epsilon.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device(args.device)
    rpt = run_suite(device, args.img, args.angles, args.det, iters=args.iters, eps=args.eps)
    print(format_report(rpt))
