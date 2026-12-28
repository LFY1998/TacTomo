"""Implement a differential single-pixel camera using only public TacTomo APIs.

A pair of complementary patterns gives one signed measurement. The small
dense matrix keeps the physics transparent and allows an independent solve.
"""

import argparse
import json
import math
from dataclasses import replace

import torch

from tactomo import ExecutionConfig, TensorLinearSystem
from tactomo.core.tensors import restore_tensor
from tactomo.operators import select_measurements, weight_measurements
from tactomo.solvers import cgls
from tactomo.tools import check_linear_system


class CodedCamera(TensorLinearSystem):
    """Integrate image intensity against a stack of fixed difference patterns."""

    layout = "BHW"
    measurement_layout = "BP"
    calibration_buffers = ("patterns",)

    @torch.inference_mode(False)
    def __init__(self, patterns: torch.Tensor, execution: ExecutionConfig):
        super().__init__()
        if patterns.ndim != 3 or not patterns.numel() or patterns.is_complex() or not torch.isfinite(patterns).all():
            raise ValueError("Expected a finite real pattern stack of shape (P,H,W).")
        self._execution = execution
        self.image_shape = tuple(patterns.shape[1:])
        self.measurement_shape = (len(patterns),)
        self.register_buffer("patterns", patterns.detach().to(execution.resolve_device(), copy=True))

    @property
    def device(self):
        return self.patterns.device

    @property
    def execution(self):
        return replace(self._execution, device=self.device)

    def simulate(self, image):
        image, device = self.prepare_input(image)
        result = image.flatten(1) @ self.patterns.flatten(1).to(image.dtype).T
        return restore_tensor(result, self.execution, device=device)

    def adjoint(self, measurements):
        values, device = self.prepare_input(measurements, measurement=True)
        result = values @ self.patterns.flatten(1).to(values.dtype)
        return restore_tensor(result.unflatten(1, self.image_shape), self.execution, device=device)


def run(device):
    execution = ExecutionConfig(device=device, differentiable=True)
    # A normalized Hadamard basis on an 8 x 8 field.
    basis = torch.ones((1, 1), device=device)
    for _ in range(6):
        basis = torch.cat((torch.cat((basis, basis), 1), torch.cat((basis, -basis), 1)))
    camera = CodedCamera(basis.reshape(-1, 8, 8) / 8, execution)
    x = torch.zeros((2, 8, 8), device=device)
    x[0, 2:5, 3:7] = 1
    x[1, 1:7, 2:4] = 0.6

    # Simulate two nonnegative detector readings for each pattern.
    light = x.flatten(1) @ (basis > 0).float().T
    complement = x.flatten(1) @ (basis < 0).float().T
    observations = (light - complement) / 8
    indices = torch.tensor([*range(53), 2, 9, 9], device=device)
    gains = torch.linspace(0.7, 1.0, len(indices), device=device)
    operator = weight_measurements(select_measurements(camera, indices, axis="P"), gains)
    report = check_linear_system(operator, batch_shape=(2,))
    report.assert_valid()
    measured = operator.transform_measurements(observations)
    torch.testing.assert_close(measured, operator(x))
    penalty = 0.05
    estimated, info = cgls(operator, measured, regularization=penalty, return_info=True)

    # Only this small reference solve forms a dense normal matrix.
    matrix = (basis.double()[indices] / 8) * gains[:, None]
    normal = matrix.T @ matrix + penalty * torch.eye(64, dtype=torch.float64, device=device)
    reference = torch.linalg.solve(normal, matrix.T @ measured.double().T).T.reshape_as(estimated)
    error = float((estimated - reference).norm() / reference.norm())
    if not math.isfinite(error) or error > 3e-5:
        raise ArithmeticError(f"CGLS disagrees with the dense reference by {error:.3g}")

    # Learn a scalar correction for a detector reading reduced by half.
    gain = torch.nn.Parameter(torch.tensor(1.0, device=device))
    optimizer = torch.optim.SGD([gain], lr=0.6)
    losses = []
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        predicted = cgls(operator, gain * (0.5 * measured), regularization=penalty,
                         max_iterations=8, checkpoint_interval=4)
        loss = (predicted - estimated).square().sum() / estimated.square().sum()
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    if not all(map(math.isfinite, losses)) or losses[-1] >= losses[0] * 0.1:
        raise ArithmeticError("Detector gain calibration failed.")
    return {
        "device": str(device), "operator_max_error": report.max_error,
        "relative_error_vs_dense": error, "iterations": info.iterations.tolist(),
        "calibration_loss": losses, "gain": float(gain.detach()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.device), indent=2, allow_nan=False))
