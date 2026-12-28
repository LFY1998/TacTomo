"""Metadata and layout contracts shared across independent imaging packages."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem, TensorSpec
from tactomo.ct import CTSimulator, ConeBeamGeometry, ParallelBeamGeometry, SpectralCT
from tactomo.mri import CartesianMRI, NonCartesianMRI
from tactomo.oct import SpectralDomainOCT, SpectralGeometry
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET
from tactomo.spect import ParallelHoleGeometry, ParallelHoleSPECT
from tactomo.tools import check_linear_system
from tactomo.ultrasound import PlaneWaveGeometry, PlaneWaveUltrasound, PulseEchoGeometry, PulseEchoUltrasound


def test_spec_is_immutable_and_keeps_leading_axes_explicit():
    spec = TensorSpec("BCKN", (np.int32(4), 32), is_complex=True)
    assert spec.batch_axes == "BC" and spec.sample_axes == "KN"
    assert spec.full_shape((0, 3)) == (0, 3, 4, 32)
    assert spec.validate_shape(np.empty((2, 3, 4, 32))) == (2, 3)
    assert spec.validate_shape(torch.empty((4, 8, 4, 32))) == (4, 8)
    with pytest.raises(FrozenInstanceError):
        spec.layout = "BKN"
    for invalid in ((1, 4, 32), (2, 3, 32, 4)):
        with pytest.raises(ValueError, match="BCKN"):
            spec.validate_shape(torch.empty(invalid))
    for invalid in ((), (1,), (1, -2), (True, 1)):
        with pytest.raises(ValueError, match="batch_shape"):
            spec.full_shape(invalid)


@pytest.mark.parametrize("layout,shape", [
    ("", (1,)), ("XX", (4,)), ("XZ", ()), ("AX", (2, -1)), ("B,H", (1,)), ("H", (1, 2)),
    ("U", (False,)), ("U", (2.5,)), ("U", (0,)),
])
def test_reject_ambiguous_layouts(layout, shape):
    with pytest.raises(ValueError):
        TensorSpec(layout, shape)


def test_nonlinear_models_are_separate_and_prefixes_must_match():
    assert not issubclass(SpectralCT, TensorLinearSystem)

    class WrongBatch(TensorLinearSystem):
        layout = "BHW"
        measurement_layout = "CK"
        image_shape = (2, 2)
        measurement_shape = (4,)

        def simulate(self, x):
            return x.flatten(1)

        def adjoint(self, y):
            return y.unflatten(1, self.image_shape)

    with pytest.raises(ValueError, match="batch axes"):
        _ = WrongBatch().measurement_spec


def _systems(execution):
    image = (4, 5)
    sensors = ((-0.001, 0.0), (0.001, 0.0))
    common = dict(image_shape=image, pixel_spacing=(0.00035, 0.0004), image_origin=(-0.0008, 0.002),
                  sample_rate=4e6, n_samples=32)
    maps = torch.ones((2, *image), dtype=torch.complex128)
    return [
        (CTSimulator(ParallelBeamGeometry(image, 9, 8), layout="BHW", execution=execution),
         "BHW", "BAU", torch.float32),
        (CTSimulator(ConeBeamGeometry((4, 5, 3), 9, (8, 7), (1, 1), 30, 15),
                     layout="BCXYZ", execution=execution), "BCXYZ", "BCAUV", torch.float32),
        (CartesianMRI(image, coil_sensitivities=maps, execution=execution), "BCHW", "BCKHW", torch.complex128),
        (NonCartesianMRI(image, torch.zeros(7, 2, dtype=torch.float64), execution=execution),
         "BCHW", "BCN", torch.complex128),
        (RingPET(RingGeometry(image, 8, 10.0), tof=PETTimeOfFlight((-500, 0, 500), 120), execution=execution),
         "BCHW", "BCLT", torch.float32),
        (ParallelHoleSPECT(ParallelHoleGeometry(image, 7, 1.0, (0.0, 1.6, 3.2)), execution=execution),
         "BCHW", "BCAU", torch.float32),
        (PulseEchoUltrasound(PulseEchoGeometry(transmit_positions=sensors, **common), [1.0], execution=execution),
         "BCHW", "BCTRS", torch.float32),
        (PlaneWaveUltrasound(PlaneWaveGeometry(transmit_angles=(0.0, 0.2), receive_positions=sensors, **common),
                             [1.0], execution=execution), "BCHW", "BCTRS", torch.float32),
        (SpectralDomainOCT(SpectralGeometry(np.arange(12) + 5, (0.04, 0.08, 0.11)),
                           layout="BXZ", execution=execution), "BXZ", "BXK", torch.complex64),
    ]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_all_linear_systems_preserve_independent_axes_and_compute_dtype(device):
    for model, layout, output, dtype in _systems(ExecutionConfig(device=device, differentiable=True)):
        assert isinstance(model, TensorLinearSystem)
        assert model.image_spec.layout == layout
        assert type(model.image_spec.layout) is str
        assert model.measurement_spec.layout == output
        assert model.image_spec.is_complex == model.measurement_spec.is_complex == dtype.is_complex
        assert model.compute_dtype(torch.float32) == dtype
        batch = (2,) * len(model.image_spec.batch_axes)
        x = torch.randn(model.image_spec.full_shape(batch), device=device)
        y = model(x)
        assert y.shape == model.measurement_spec.full_shape(batch)
        assert y.dtype == dtype and y.device == model.device
        check_linear_system(model, batch_shape=batch).assert_valid()
