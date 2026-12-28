"""Operator diagnostics must identify numerical and contract violations separately."""

import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem
from tactomo.tools import LinearSystemReport, check_linear_system


_DEVICES = [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


class MatrixSystem(TensorLinearSystem):
    layout = "BCHW"
    image_shape = (2, 3)
    measurement_layout = "BCK"
    measurement_shape = (5,)

    def __init__(self, device="cpu", *, complex_field=False, differentiable=True):
        super().__init__()
        self.execution = ExecutionConfig(device=device, differentiable=differentiable)
        self.is_complex = complex_field
        matrix = torch.arange(30, device=device, dtype=torch.float64).reshape(5, 6) / 10
        self.matrix = torch.nn.Parameter(matrix + 1j * matrix.flip(0) if complex_field else matrix)

    @property
    def device(self):
        return self.matrix.device

    def simulate(self, image):
        return image.flatten(-2) @ self.matrix.to(image).T

    def adjoint(self, samples):
        return (samples @ self.matrix.to(samples).conj()).unflatten(-1, self.image_shape)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_probes_are_local_reproducible_and_support_inference_context(device, dtype):
    system = MatrixSystem(device, complex_field=dtype.is_complex)
    system.matrix.grad = torch.ones_like(system.matrix)
    get_state = torch.random.get_rng_state if device == "cpu" else torch.cuda.get_rng_state
    state = get_state()
    settings = dict(batch_shape=(2, 3), seed=42, dtype=dtype, tolerance=1e-12)
    with torch.inference_mode():
        report = check_linear_system(system, **settings)
    assert isinstance(report, LinearSystemReport)
    assert report == check_linear_system(system, **settings)
    report.assert_valid()
    assert report.passed and report.max_error < 1e-12
    assert report.gradient_error is not None and report.adjoint_gradient_error is not None
    assert system.training
    torch.testing.assert_close(system.matrix.grad, torch.ones_like(system.matrix))
    torch.testing.assert_close(state, get_state())


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("scale", [0.0, 1e-250, 1e250])
def test_scale_independent_reductions(device, scale):
    system = MatrixSystem(device, complex_field=True)
    with torch.no_grad():
        system.matrix.mul_(scale)
    check_linear_system(system, dtype=torch.complex128, tolerance=1e-12).assert_valid()


@pytest.mark.parametrize("device", _DEVICES)
def test_finite_complex_components_with_unrepresentable_magnitude_do_not_hide_errors(device):
    class Constant(MatrixSystem):
        def simulate(self, image):
            return image.new_full((1, 1, 5), complex(1.3e308, 1.3e308))

        def adjoint(self, samples):
            return samples.new_full((1, 1, 2, 3), complex(1.3e308, 1.3e308))

    system = Constant(device, complex_field=True, differentiable=False)
    report = check_linear_system(system, dtype=torch.complex128)
    assert report.linearity_error > 0.1 and report.adjoint_linearity_error > 0.1
    assert not report.passed


def test_gradient_check_honors_execution_policy_and_explicit_override():
    system = MatrixSystem(differentiable=False)
    report = check_linear_system(system)
    assert report.passed
    assert report.gradient_error is None and report.adjoint_gradient_error is None
    with pytest.raises(ValueError, match="differentiable=True"):
        check_linear_system(system, check_gradients=True)
    assert check_linear_system(MatrixSystem(), check_gradients=False).gradient_error is None
    system.execution = ExecutionConfig(output="numpy")
    with pytest.raises(ValueError, match="output='torch'"):
        check_linear_system(system)


def test_rejects_transpose_without_complex_conjugation():
    class Transpose(MatrixSystem):
        def adjoint(self, samples):
            return (samples @ self.matrix.to(samples)).unflatten(-1, self.image_shape)

    report = check_linear_system(Transpose(complex_field=True), batch_shape=(2, 2))
    assert report.adjoint_error > 0.01
    assert report.gradient_error > 0.1 and report.adjoint_gradient_error > 0.1
    assert not report.passed
    with pytest.raises(AssertionError, match="adjoint_error"):
        report.assert_valid()


def test_global_transpose_does_not_hide_mixing_of_independent_samples():
    class Mixed(MatrixSystem):
        def simulate(self, image):
            return super().simulate(image).roll(1, dims=1)

        def adjoint(self, samples):
            return super().adjoint(samples.roll(-1, dims=1))

    report = check_linear_system(Mixed(), batch_shape=(2, 3))
    assert report.linearity_error > 0.01 and report.adjoint_linearity_error > 0.01
    assert report.adjoint_error > 0.01
    assert report.gradient_error < 1e-5 and report.adjoint_gradient_error < 1e-5


def test_incorrect_adjoint_backward_is_checked_separately():
    class WrongDerivative(MatrixSystem):
        def adjoint(self, samples):
            values = super().adjoint(samples)
            return 2 * values - values.detach()

    report = check_linear_system(WrongDerivative())
    assert report.adjoint_error < 1e-6 and report.gradient_error < 1e-6
    assert report.adjoint_gradient_error == pytest.approx(0.5, abs=1e-6)
    assert not report.passed


@pytest.mark.parametrize("change, exception, message", [
    (lambda x: x.detach(), RuntimeError, "detached"),
    (lambda x: x[..., :-1], ValueError, "shape"),
    (lambda x: x.double(), ValueError, "dtype|float32"),
    (lambda x: x.to("meta"), ValueError, "meta"),
    (lambda x: x * torch.nan, ArithmeticError, "nonfinite"),
])
def test_invalid_outputs_raise_even_before_tolerance_comparison(change, exception, message):
    class Broken(MatrixSystem):
        def simulate(self, image):
            return change(super().simulate(image))

    with pytest.raises(exception, match=message):
        check_linear_system(Broken())


@pytest.mark.parametrize("kwargs, message", [
    ({"batch_shape": (1,)}, "batch_shape"),
    ({"batch_shape": (1, 0)}, "positive"),
    ({"dtype": torch.complex128}, "dtype"),
    ({"tolerance": float("nan")}, "tolerance"),
    ({"seed": True}, "seed"),
])
def test_invalid_probe_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        check_linear_system(MatrixSystem(), **kwargs)
