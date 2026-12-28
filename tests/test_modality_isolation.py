import subprocess
import sys
from textwrap import dedent

import pytest
import torch


_INDEPENDENT_PACKAGES = (
    "tactomo.ct", "tactomo.mri", "tactomo.spect", "tactomo.pet",
    "tactomo.ultrasound", "tactomo.oct", "tactomo.tools", "tactomo.operators", "tactomo.solvers", "tactomo.acceleration",
)


@pytest.mark.parametrize("entry_point", ("tactomo", "tactomo.core", *_INDEPENDENT_PACKAGES))
def test_import_stays_within_the_requested_modality(entry_point):
    code = dedent(
        """
        import importlib
        import importlib.abc
        import sys

        import torch

        entry_point = sys.argv[1]
        forbidden = (
            "tactomo.components", "tactomo.geometry", "tactomo.kernels",
            "tactomo.reconstruction", "tactomo.simulator", "tactomo.config.reconstruction",
            "tactomo.preprocessing", "cupy", "cupy_backends", "taichi", "matplotlib",
        ) + tuple(
            name for name in sys.argv[2:] if name != entry_point
        )
        attempted = []

        def blocked(name):
            return any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)

        class BlockCTAndGPUImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if blocked(fullname):
                    attempted.append(fullname)
                    raise ModuleNotFoundError(fullname, name=fullname)
                return None

        sys.meta_path.insert(0, BlockCTAndGPUImports())
        importlib.import_module(entry_point)
        assert not attempted, attempted
        assert not [name for name in sys.modules if blocked(name)]

        from tactomo import ExecutionConfig, ImagingSystem, LinearImagingSystem, OutputFormat, TensorType
        from tactomo import TensorLinearSystem, TensorSpec
        import tactomo
        assert not hasattr(tactomo, "CTSimulator")
        assert not hasattr(tactomo, "CartesianMRI")
        assert not torch.cuda.is_initialized()
        expected_ct_registration = entry_point == "tactomo.ct"
        for operator in ("planar_rays", "planar_pixels", "cone_rays", "cone_pixels", "fdk_filter"):
            assert not hasattr(torch.ops.tactomo, operator), operator
            assert hasattr(torch.ops.tactomo_ct, operator) == expected_ct_registration, operator
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, entry_point, *_INDEPENDENT_PACKAGES],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_nonlinear_extension_only_needs_a_simulation():
    from tactomo import ImagingSystem, LinearImagingSystem

    class SquaredAmplitude(ImagingSystem[torch.Tensor, torch.Tensor]):
        def simulate(self, image: torch.Tensor) -> torch.Tensor:
            return image.square()

    system = SquaredAmplitude()
    assert not isinstance(system, LinearImagingSystem)
    torch.testing.assert_close(system(torch.tensor([-2.0, 3.0])), torch.tensor([4.0, 9.0]))


@pytest.mark.parametrize("modality", ["ct", "mri"])
def test_linear_systems_share_the_simulation_and_adjoint_contract(modality):
    from tactomo import ExecutionConfig, ImagingSystem, LinearImagingSystem

    execution = ExecutionConfig(device="cpu", differentiable=True)
    image_shape = (5, 7)
    if modality == "ct":
        from tactomo.ct import CTSimulator, ParallelBeamGeometry

        geometry = ParallelBeamGeometry(image_shape, n_angles=8, n_detectors=11)
        system = CTSimulator(geometry, layout="HW", execution=execution)
        dtype = torch.float32
    else:
        from tactomo.mri import CartesianMRI

        mask = (torch.arange(35).reshape(image_shape) % 3) != 0
        system = CartesianMRI(image_shape=image_shape, layout="HW", sampling_mask=mask, execution=execution)
        dtype = torch.complex64

    assert isinstance(system, ImagingSystem)
    assert isinstance(system, LinearImagingSystem)
    generator = torch.Generator().manual_seed(10)
    image = torch.randn(image_shape, dtype=dtype, generator=generator, requires_grad=True)

    def simulate(system: ImagingSystem, data: torch.Tensor) -> torch.Tensor:
        return system.simulate(data)

    encoded = simulate(system, image)
    torch.testing.assert_close(system(image), encoded)
    measurement = torch.randn(encoded.shape, dtype=encoded.dtype, generator=generator)
    adjoint = system.adjoint(measurement)
    forward_inner_product = torch.vdot(encoded.flatten(), measurement.flatten())
    adjoint_inner_product = torch.vdot(image.flatten(), adjoint.flatten())
    torch.testing.assert_close(forward_inner_product, adjoint_inner_product, rtol=1e-5, atol=1e-5)
    (gradient,) = torch.autograd.grad(forward_inner_product.real, image)
    torch.testing.assert_close(gradient, adjoint, rtol=1e-5, atol=1e-5)
