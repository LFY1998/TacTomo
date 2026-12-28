"""Composed operators must agree with independently assembled dense matrices."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem, TensorSpec
from tactomo.ct import CTSimulator, ParallelBeamGeometry
from tactomo.mri import CartesianMRI
from tactomo.operators import compose, select_measurements, weight_measurements


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]


class _Matrix(TensorLinearSystem):
    layout = "BCHW"
    image_shape = (2, 3)
    measurement_layout = "BCAU"
    measurement_shape = (3, 4)

    def __init__(self, *, dtype=torch.float64, device="cpu", differentiable=True, output="torch"):
        super().__init__()
        self.is_complex = dtype.is_complex
        matrix = torch.randn(12, 6, dtype=dtype, generator=torch.Generator().manual_seed(119))
        self.register_buffer("matrix", matrix.to(device))
        self._execution = ExecutionConfig(differentiable=differentiable, output=output)

    @property
    def device(self):
        return self.matrix.device

    @property
    def execution(self):
        return replace(self._execution, device=self.device)

    def simulate(self, image):
        return (image.flatten(-2) @ self.matrix.to(image).T).unflatten(-1, self.measurement_shape)

    def adjoint(self, measurements):
        return (measurements.flatten(-2) @ self.matrix.to(measurements).conj()).unflatten(-1, self.image_shape)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_selection_and_gain_match_matrix_adjoint_autograd_and_pairing(device, dtype):
    source = _Matrix(device=device, dtype=dtype)
    # Keep two copies of row 2, then select entries in an independent order.
    indices = torch.tensor([2, 0, 2], dtype=torch.int32)
    gains = torch.tensor([0.0, -1, 0.5, 2], dtype=dtype)
    if dtype.is_complex:
        gains = gains * (1 - 2j)
    gains.requires_grad_()
    with torch.inference_mode():
        selected = select_measurements(source, indices, axis="A")
        weighted = weight_measurements(selected, gains.conj())
        operator = select_measurements(weighted, np.array([11, 2, 3, 5, 2, 0]))
    assert operator.source is source
    assert operator.image_spec == source.image_spec
    assert operator.measurement_spec == TensorSpec("BCN", (6,), is_complex=dtype.is_complex)
    assert selected.measurement_spec == TensorSpec("BCAU", (3, 4), is_complex=dtype.is_complex)
    matrix = source.matrix[[11, 10, 11, 1, 10, 8]] * gains.detach().conj().to(device)[[3, 2, 3, 1, 2, 0], None]
    # Construction takes a snapshot of both index and gain arrays.
    indices.zero_()
    with torch.no_grad():
        gains.zero_()
    image = torch.randn(2, 3, 3, 2, device=device, dtype=dtype).transpose(-2, -1).requires_grad_()
    probe = torch.randn(2, 3, 12, device=device, dtype=dtype)[..., ::2].requires_grad_()
    expected = image.flatten(-2) @ matrix.T
    expected_adjoint = (probe @ matrix.conj()).unflatten(-1, source.image_shape)
    forward = operator(image)
    torch.testing.assert_close(forward, expected)
    torch.testing.assert_close(operator.transform_measurements(source(image)), expected)
    adjoint = operator.adjoint(probe)
    torch.testing.assert_close(adjoint, expected_adjoint)
    gradient, gain_grad = torch.autograd.grad(forward, (image, gains), probe, allow_unused=True)
    assert gain_grad is None
    torch.testing.assert_close(gradient, expected_adjoint)
    torch.testing.assert_close(torch.autograd.grad(adjoint, probe, image)[0], expected)
    torch.testing.assert_close(torch.func.jvp(operator, (image,), (image,))[1], expected)
    batch = torch.stack([probe, probe * 2])
    torch.testing.assert_close(torch.vmap(operator.adjoint)(batch), torch.stack([expected_adjoint, expected_adjoint * 2]))


@pytest.mark.parametrize("device", _DEVICES)
def test_compose_external_maps_checks_order_and_retains_trainable_parameters(device):
    class Filter(_Matrix):
        layout = "BCAU"
        image_shape = (3, 4)
        measurement_layout = "BCXY"
        measurement_shape = (4, 1)

        def __init__(self):
            super().__init__(device=device)
            self.matrix = torch.nn.Parameter(torch.randn(4, 12, device=device, dtype=torch.float64))

    first, second = _Matrix(device=device), Filter()
    operator = compose(first, second)
    image = torch.randn(3, 5, 2, 3, dtype=torch.float64, device=device)
    expected = second(first(image))
    torch.testing.assert_close(operator(image), expected)
    torch.testing.assert_close(operator.transform_measurements(first(image)), expected)
    downstream = weight_measurements(second, torch.ones(1))
    with downstream.register_forward_hook(lambda _module, _args, output: 2 * output):
        nested = compose(first, downstream)
        torch.testing.assert_close(nested.transform_measurements(first(image)), nested(image))
    probe = torch.randn_like(expected)
    torch.testing.assert_close(operator.adjoint(probe), first.adjoint(second.adjoint(probe)))
    assert next(operator.parameters()) is second.matrix
    operator(image).square().sum().backward()
    assert second.matrix.grad.abs().sum() > 0


@pytest.mark.parametrize("device", _DEVICES)
def test_cartesian_mri_complex_gains_survive_module_conversion_and_host_input(device):
    execution = ExecutionConfig(device="cpu", differentiable=True)
    model = CartesianMRI((3, 4), layout="HW", execution=execution)
    gain = torch.tensor([1j, 2, -1j, 0], dtype=torch.complex64)
    weighted = weight_measurements(model, gain)
    operator = select_measurements(weighted, [2, 0], axis="H").to(device=device, dtype=torch.float64)
    assert all(value.device.type == device for value in operator.buffers())
    assert operator.execution.device == operator.device == model.device
    assert operator.execution.device.type == device
    image = torch.randn(3, 4, dtype=torch.complex128, requires_grad=True)
    expected = (model(image) * gain)[[2, 0]]
    result = operator(image)
    assert result.device == image.device
    torch.testing.assert_close(result, expected)
    observed = model(image).detach().numpy()
    observed[:, 3] = np.nan
    paired = operator.transform_measurements(observed)
    assert paired.device.type == device
    torch.testing.assert_close(paired.cpu(), expected)
    probe = torch.randn_like(result)
    torch.testing.assert_close(operator.adjoint(probe), torch.autograd.grad(expected, image, probe)[0])
    operator.cpu()
    torch.testing.assert_close(operator(image), result)


@pytest.mark.parametrize("device", _DEVICES)
def test_fixed_double_gains_promote_both_directions_and_survive_model_casts(device):
    mri = CartesianMRI((2, 3), layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    gains = torch.tensor([1e100, 1e-100j, 0], dtype=torch.complex128, device=device)
    operator = weight_measurements(mri, gains).half().float()
    assert operator.compute_dtype(torch.float32) == torch.complex128
    sample = torch.randn(2, 3, dtype=torch.complex64, device=device)
    reference = mri(sample.to(torch.complex128))
    torch.testing.assert_close(operator(sample), reference * gains, rtol=1e-12, atol=0)
    torch.testing.assert_close(operator.transform_measurements(sample), sample * gains, rtol=1e-12, atol=0)
    sample[:, 2] = torch.nan
    torch.testing.assert_close(operator.adjoint(sample), mri.adjoint(sample.nan_to_num() * gains.conj()))


@pytest.mark.parametrize("device", _DEVICES)
def test_named_axis_noncontiguous_measurements_and_empty_batches(device):
    model = _Matrix(device=device, differentiable=False)
    operator = select_measurements(model, [3, 1, 1], axis="U")
    full = torch.rand(1, 2, 4, 3, device=device).transpose(-2, -1).requires_grad_()
    paired = operator.transform_measurements(full)
    assert not paired.requires_grad
    torch.testing.assert_close(paired, full[..., [3, 1, 1]])
    assert operator(torch.empty(0, 2, 2, 3, device=device)).shape == (0, 2, 3, 3)
    assert operator.adjoint(torch.empty(2, 0, 3, 3, device=device)).shape == (2, 0, 2, 3)


def test_composition_rejects_layout_shape_field_and_execution_mismatches():
    for layout, shape, dtype in (
        ("BCUA", (3, 4), torch.float32),
        ("BCAU", (2, 6), torch.float32),
        ("BCAU", (3, 4), torch.complex64),
    ):
        downstream = _Matrix(dtype=dtype)
        downstream.layout, downstream.image_shape = layout, shape
        with pytest.raises(ValueError, match="Incompatible"):
            compose(_Matrix(), downstream)
    with pytest.raises(ValueError, match="differentiable"):
        compose(_Matrix(), _Matrix(differentiable=False))
    with pytest.raises(ValueError, match="output='torch'"):
        weight_measurements(_Matrix(differentiable=False, output="numpy"), torch.tensor(1))
    with pytest.raises(TypeError, match="TensorLinearSystem"):
        select_measurements(torch.nn.Identity(), [0])


def test_paired_source_optimization_preserves_subsequent_stages_and_module_hooks():
    class Optimized(_Matrix):
        def _apply_selection(self, data, axis, indices, *, transpose):
            assert axis == "A"
            self.calls.append(transpose)
            matrix = self.matrix.reshape(3, 4, 6)[indices].reshape(-1, 6)
            if transpose:
                return (data.flatten(-2) @ matrix).unflatten(-1, (2, 3))
            return (data.flatten(-2) @ matrix.T).unflatten(-1, (len(indices), 4))

    source = Optimized()
    source.calls = []
    operator = weight_measurements(select_measurements(source, [1, 2, 1], axis="A"), torch.arange(4.0))
    image = torch.randn(2, 3, 2, 3, dtype=torch.float64, requires_grad=True)
    ordered = operator.transform_measurements(source(image))
    assert source.calls == []
    torch.testing.assert_close(operator(image), ordered)
    probe = torch.randn_like(ordered)
    torch.testing.assert_close(operator.adjoint(probe), torch.autograd.grad(ordered, image, probe)[0])
    assert source.calls == [False, True]
    handle = source.register_forward_hook(lambda _module, _args, output: output * 2)
    torch.testing.assert_close(operator(image), ordered * 2)
    assert source.calls == [False, True]
    handle.remove()


def test_selection_preserves_nested_wrapper_and_descendant_projector_hooks():
    scanner = CTSimulator(
        ParallelBeamGeometry((4, 4), 6, 8), layout="HW", execution=ExecutionConfig(device="cpu"),
    )
    selected = select_measurements(scanner, [1, 3, 1], axis="A")
    weighted = weight_measurements(selected, torch.ones(8))
    image = torch.ones(4, 4)
    assert weighted.source is scanner
    full = scanner(image)
    with scanner.projector.register_forward_hook(lambda _module, _args, output: 2 * output):
        torch.testing.assert_close(selected(image), selected.transform_measurements(scanner(image)))
        torch.testing.assert_close(weighted(image), full[[1, 3, 1]] * 2)
    with selected.register_forward_hook(lambda _module, _args, output: 3 * output):
        torch.testing.assert_close(weighted(image), full[[1, 3, 1]] * 3)
    torch.testing.assert_close(weighted.transform_measurements(full), weighted(image))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_generic_cuda_device_on_extension_matches_current_cuda_calibration():
    class GenericCuda(_Matrix):
        device = torch.device("cuda")

    source = GenericCuda(device="cuda")
    operator = select_measurements(source, [2, 0, 2], axis="A")
    assert operator.device == source.matrix.device
    image = torch.randn(2, 1, 2, 3, device="cuda", dtype=torch.float64, requires_grad=True)
    expected = source(image)[:, :, [2, 0, 2]]
    torch.testing.assert_close(operator(image), expected)
    torch.testing.assert_close(operator.transform_measurements(source(image)), expected)
    probe = torch.randn_like(expected)
    torch.testing.assert_close(operator.adjoint(probe), torch.autograd.grad(expected, image, probe)[0])


@pytest.mark.parametrize("axis", ["B", "C", "AU", "Z", "", 1])
def test_only_named_acquisition_axes_may_be_selected(axis):
    with pytest.raises(ValueError, match="axis"):
        select_measurements(_Matrix(), [0], axis=axis)


def test_invalid_indices_weights_and_layouts_fail_early():
    model = _Matrix()
    for invalid in ([True], [1, True], [1.5], torch.zeros(1, 1, dtype=torch.long)):
        with pytest.raises(TypeError, match="indices"):
            select_measurements(model, invalid)
    for invalid in ([-1], [12], [], torch.empty(0, dtype=torch.long)):
        with pytest.raises(ValueError, match="indices"):
            select_measurements(model, invalid)
    with pytest.raises(ValueError, match="indices"):
        select_measurements(model, [3], axis="A")
    with pytest.raises(ValueError, match="broadcast"):
        weight_measurements(model, np.ones((1, 1, 3, 4)))
    with pytest.raises(TypeError, match="real"):
        weight_measurements(model, torch.tensor(1j))
    with pytest.raises(ValueError, match="finite"):
        weight_measurements(model, torch.tensor(float("inf")))
    operator = select_measurements(model, [2, 4])
    with pytest.raises(ValueError, match="BCAU"):
        operator.transform_measurements(torch.zeros(2, 2, 2))
    with pytest.raises(ValueError, match="BCN"):
        operator.adjoint(torch.zeros(2, 2, 3))
    with pytest.raises(TypeError, match="real"):
        operator(torch.zeros(1, 2, 2, 3, dtype=torch.complex64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mixed_devices_rejected_at_construction_and_after_separate_module_move():
    cpu, cuda = _Matrix(), _Matrix(device="cuda")
    with pytest.raises(ValueError, match="same device"):
        compose(cpu, cuda)
    operator = select_measurements(cpu, [0])
    cpu.cuda()
    with pytest.raises(ValueError, match="same device"):
        operator(torch.zeros(1, 1, 2, 3))
