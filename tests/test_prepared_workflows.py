"""Validate prepared linear operators against eager execution across modalities."""

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.acceleration import prepare
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry
from tactomo.mri import CartesianMRI, NonCartesianMRI
from tactomo.oct import SpectralDomainOCT, SpectralGeometry
from tactomo.operators import select_measurements, weight_measurements
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET
from tactomo.solvers import cgls
from tactomo.spect import ParallelHoleCollimator, ParallelHoleGeometry, ParallelHoleSPECT
from tactomo.ultrasound import PlaneWaveGeometry, PlaneWaveUltrasound, PulseEchoGeometry, PulseEchoUltrasound


@pytest.fixture(params=("cpu", "cuda"))
def execution(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
    return ExecutionConfig(device=request.param, differentiable=True)


def _scanner(case, execution):
    shape = (7, 9)
    if case == "calibrated_ct":
        vectors = FanBeamGeometry(shape, 13, 21, 50, 30).view_vectors.copy()
        vectors[::2, 2] += 0.45
        geometry = FanBeamGeometry.from_vectors(shape, 21, vectors)
        scanner = CTSimulator(geometry, execution=execution)
        views = select_measurements(scanner, [7, 1, 0, 7, 4, 11], axis="A")
        return weight_measurements(views, torch.linspace(0, 1, 21))
    if case == "cone":
        geometry = ConeBeamGeometry((7, 9, 5), 13, (21, 15), (0.81, 1.3), 55.0, 40.0)
        return CTSimulator(geometry, layout="BCXYZ", execution=execution)
    if case == "cartesian":
        coils = torch.ones((2, *shape), dtype=torch.complex128)
        coils[1] *= 1j
        scanner = CartesianMRI(shape, coil_sensitivities=coils, execution=execution)
        return weight_measurements(scanner, torch.linspace(0, 1, 9) + 0.6j)
    if case == "nufft":
        trajectory = torch.rand(139, 2, generator=torch.Generator().manual_seed(731)) - 0.5
        scanner = NonCartesianMRI(shape, trajectory, backend="nufft", execution=execution)
        return select_measurements(scanner, [90, 32, 90, 0, 138, 57], axis="N")
    if case == "oct":
        geometry = SpectralGeometry(tuple(range(5, 17)), (0.04, 0.08, 0.11, 0.17))
        return SpectralDomainOCT(geometry, layout="BXZ", sample_transfer=0.8 + 0.3j, execution=execution)
    if case == "pet":
        geometry = RingGeometry(shape, 10, 18.0)
        return RingPET(geometry, tof=PETTimeOfFlight((-350, 0, 350), 85), execution=execution)
    if case == "spect":
        geometry = ParallelHoleGeometry(shape, 11, 1.1, (0.31, 1.12, 2.59), orbit_radius_mm=42)
        return ParallelHoleSPECT(geometry, collimator=ParallelHoleCollimator(1.4, 34.0), execution=execution)

    sensors = ((-0.001, 0.0), (0.0, 0.0), (0.001, 0.0))
    common = dict(
        image_shape=shape, pixel_spacing=(0.00035, 0.0004), image_origin=(-0.0015, 0.002),
        sample_rate=4e6, n_samples=40,
    )
    pulse = (0.7, 0.25, -0.3)
    if case == "pulse_echo":
        geometry = PulseEchoGeometry(transmit_positions=sensors, **common)
        return PulseEchoUltrasound(geometry, pulse, execution=execution)
    if case == "plane_wave":
        geometry = PlaneWaveGeometry(transmit_angles=(-0.2, 0.1), receive_positions=sensors, **common)
        return PlaneWaveUltrasound(geometry, pulse, execution=execution)
    raise ValueError(case)


def _compare(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert (actual - expected).norm() < 2e-5 * expected.norm()


@pytest.mark.parametrize("case", (
    "calibrated_ct", "cone", "cartesian", "nufft", "oct", "pet", "spect", "pulse_echo", "plane_wave",
))
def test_prepared_batches_and_both_gradients(case, execution):
    scanner = _scanner(case, execution)
    device = scanner.device
    dtype = scanner.compute_dtype(torch.float32)
    batch = (2, 3)
    generator = torch.Generator(device=device).manual_seed(73)
    x = torch.randn(scanner.image_spec.full_shape(batch), generator=generator, dtype=dtype, device=device)
    y = torch.randn(scanner.measurement_spec.full_shape(batch), generator=generator, dtype=dtype, device=device)
    x.requires_grad_()
    y.requires_grad_()
    backend = "cuda_graph" if device.type == "cuda" else "eager"
    with prepare(scanner, batch_shape=batch, dtype=dtype, backend=backend) as plan:
        assert plan.backend == backend
        assert plan.image_spec == scanner.image_spec
        assert plan.measurement_spec == scanner.measurement_spec
        projected = plan(x)
        adjoint = plan.adjoint(y)
        dx, = torch.autograd.grad(projected, x, y)
        dy, = torch.autograd.grad(adjoint, y, x)
        _compare(projected, scanner(x))
        _compare(adjoint, scanner.adjoint(y))
        _compare(dx, scanner.adjoint(y))
        _compare(dy, scanner(x))


@pytest.mark.parametrize("case", ("calibrated_ct", "cartesian"))
def test_prepared_checkpointed_cgls_and_missing_samples(case, execution):
    scanner = _scanner(case, execution)
    dtype = scanner.compute_dtype(torch.float32)
    batch = (2, 1)
    shape = scanner.measurement_spec.full_shape(batch)
    probe = torch.randn(shape, generator=torch.Generator().manual_seed(5), dtype=dtype).to(scanner.device)
    valid = torch.arange(shape[-1], device=scanner.device) % 5 != 1
    data = probe.masked_fill(~valid, torch.nan).requires_grad_()

    def reconstruct(model):
        estimate = cgls(
            model, data, weights=valid, max_iterations=3, regularization=0.1, checkpoint_interval=2,
        )
        gradient, = torch.autograd.grad(estimate.abs().square().mean(), data)
        assert gradient[..., ~valid].count_nonzero() == 0
        return estimate, gradient

    expected = reconstruct(scanner)
    with prepare(scanner, batch_shape=batch, dtype=dtype) as plan:
        for value, reference in zip(reconstruct(plan), expected):
            _compare(value, reference)
