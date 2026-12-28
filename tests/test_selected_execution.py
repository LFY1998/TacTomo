"""Selected CT views and MRI samples must reach the acquisition kernels directly."""

import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from tactomo.mri import NonCartesianMRI
from tactomo.operators import select_measurements, weight_measurements
from tactomo.solvers import cgls


@pytest.fixture(params=["cpu", "cuda"])
def execution(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return ExecutionConfig(device=request.param, differentiable=True)


def _compare(source, axis):
    # Reversed acquisition order and duplicate rows affect the adjoint.
    indices = torch.tensor([7, 2, 0, 7, 3], device=source.device)
    partial = select_measurements(source, indices, axis=axis)
    dtype = source.compute_dtype(torch.float32)
    gains = torch.linspace(0.5, 1.5, partial.measurement_shape[-1], device=source.device)
    model = weight_measurements(partial, gains)
    batch = (2,) * len(model.image_spec.batch_axes)
    generator = torch.Generator().manual_seed(383)
    x = torch.randn(model.image_spec.full_shape(batch), generator=generator, dtype=dtype).to(model.device)
    x.requires_grad_()
    y = source(x)
    reference = y.index_select(source.measurement_layout.index(axis), indices) * gains
    torch.testing.assert_close(model.transform_measurements(y), reference)
    probe = torch.randn(reference.shape, generator=generator, dtype=dtype).to(model.device)
    expected, = torch.autograd.grad(reference, x, probe)
    actual = model(x)
    grad, = torch.autograd.grad(actual, x, probe)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(grad, expected, rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(model.adjoint(probe), expected, rtol=3e-5, atol=3e-6)
    # Force the ordinary full-acquisition path for an independent comparison.
    measured = reference.detach().requires_grad_()
    options = dict(max_iterations=3, regularization=0.2)
    result = cgls(model, measured, **options)
    gradient, = torch.autograd.grad(result.abs().square().mean(), measured)
    with source.register_forward_hook(lambda *_: None):
        baseline = cgls(model, measured, **options)
        baseline_grad, = torch.autograd.grad(baseline.abs().square().mean(), measured)
    torch.testing.assert_close(result, baseline, atol=4e-5, rtol=1e-4)
    torch.testing.assert_close(gradient, baseline_grad, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("kind", ["parallel", "calibrated_fan", "helical"])
def test_selected_ct_matches_full_acquisition_and_uses_subset_tables(execution, kind, monkeypatch):
    if kind == "parallel":
        geometry = ParallelBeamGeometry((7, 6), 17, 13)
        layout = "HW"
    elif kind == "calibrated_fan":
        ideal = FanBeamGeometry((7, 6), 17, 13, 20, 10)
        vectors = ideal.view_vectors.copy()
        vectors[2, 3] += 0.08
        geometry = FanBeamGeometry.from_vectors(ideal.image_size, 13, vectors)
        layout = "BHW"
    else:
        geometry = ConeBeamGeometry.from_helix(
            (4, 5, 3), 17, (7, 6), angle_range=(0, 4 * math.pi), detector_spacing=(1, 1),
            source_distance=30, detector_distance=12, axial_travel_per_turn=1.0,
        )
        layout = "BCXYZ"
    source = CTSimulator(geometry, layout=layout, execution=execution)
    sizes = []
    original = source.projector._run_norm

    def track(*args, **kwargs):
        views = kwargs.get("views")
        if views is not None:
            sizes.append((kwargs.get("transpose", False), len(views[0])))
        return original(*args, **kwargs)

    monkeypatch.setattr(source.projector, "_run_norm", track)
    _compare(source, "A")
    assert set(sizes) == {(False, 5), (True, 5)}


@pytest.mark.parametrize("backend", ["direct", "nufft"])
def test_selected_mri_samples_use_current_trajectory(execution, backend, monkeypatch):
    generator = torch.Generator().manual_seed(104)
    model = NonCartesianMRI(
        (5, 7), torch.rand(31, 2, generator=generator) - 0.5, execution=execution,
        coil_sensitivities=torch.randn(3, 5, 7, dtype=torch.complex64, generator=generator),
        backend=backend, coil_batch_size=2,
    )
    sizes = []
    original = model._encode_group

    def track(data, maps, trajectory, pixels, transpose, gridding):
        sizes.append((transpose, len(trajectory) if gridding is None else len(gridding.indices)))
        return original(data, maps, trajectory, pixels, transpose, gridding)

    monkeypatch.setattr(model, "_encode_group", track)
    _compare(model, "N")
    assert (False, 5) in sizes and (True, 5) in sizes
    sub = select_measurements(model, [7, 4], axis="N")
    image = torch.ones(1, 1, 5, 7, device=model.device)
    model.trajectory[7] = 0.0
    torch.testing.assert_close(sub(image), model(image)[..., [7, 4]])


def test_composed_mri_preserves_calibration_when_cast_or_moved_in_inference_mode(execution):
    from tactomo.mri import CartesianMRI

    maps = torch.tensor([1.234567 + 0.1j, 2e-9, 1e5, 0], dtype=torch.complex64).reshape(1, 2, 2)
    with torch.inference_mode():
        source = CartesianMRI(
            (2, 2), layout="HW", coil_sensitivities=maps, sampling_mask=torch.ones(2, 2),
            execution=ExecutionConfig(device="cpu", differentiable=True),
        )
        model = select_measurements(source, [0, 1, 3]).to(execution.device).half().float()
    torch.testing.assert_close(source.coil_sensitivities.cpu(), maps, atol=0, rtol=0)
    image = torch.randn(2, 2, device=model.device, dtype=torch.complex64, requires_grad=True)
    output = model(image)
    assert torch.isfinite(output).all()
    gradient, = torch.autograd.grad(output, image, torch.ones_like(output))
    torch.testing.assert_close(gradient, model.adjoint(torch.ones_like(output)))
