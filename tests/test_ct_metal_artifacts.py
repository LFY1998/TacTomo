"""Verify paired metal-artifact simulation on native CPU and CUDA paths."""

from dataclasses import fields

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    ConeBeamGeometry,
    FanBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
    intensity_to_line_integrals,
)
from tactomo.ct.tools import MetalArtifactSimulation, simulate_metal_artifacts


def _scanner(device, *, cone=False, output="torch", differentiable=False):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        pytest.importorskip("cupy")
    geometry = (
        ConeBeamGeometry((8, 10, 3), 12, (13, 7), (1., 1.), 30., 20.)
        if cone else FanBeamGeometry((8, 10), 12, 13, 30., 20.)
    )
    return SpectralCT(
        geometry,
        spectrum=XRaySpectrum(torch.tensor([40., 60., 80., 100.]), torch.tensor([[16., 10., 7., 2.], [2., 3., 10., 20.]])),
        attenuation_mm_inv=torch.tensor([[.027, .021, .018, .017], [1., .35, .18, .12], [2., .7, .35, .24]]),
        detector=PhotonCountingDetector(torch.tensor([[.95, .9, .1, 0.], [0., .1, .85, .9]]), dark_offset=1.),
        layout="BCXYZ" if cone else "BCHW",
        execution=ExecutionConfig(device=device, output=output, differentiable=differentiable),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pair_matches_configured_spectral_physics_and_known_replacement(device):
    scanner = _scanner(device, differentiable=True)
    scene = torch.zeros((2, 3, 8, 10), device=device)
    scene[:, 0, :, :] = .9
    scene[0, 0, 2:4, 2:4] = .2
    scene[0, 1, 2:4, 2:4] = .4
    scene[0, 2, 2:4, 2:4] = .3
    scene.requires_grad_()
    reference = torch.zeros_like(scene)
    reference[:, 0] = .9
    generator = torch.Generator(device=device).manual_seed(61)
    result = simulate_metal_artifacts(
        scanner, scene, metal_material_indices=[1, 2], replacement_material_index=0, generator=generator,
    )
    assert isinstance(result, MetalArtifactSimulation)
    assert result.expected_readout.shape == (2, 2, 2, 12, 13)
    assert result.noisy_reconstruction.shape == (2, 2, 2, 8, 10)
    assert result.metal_trace.shape == (2, 12, 13)
    assert result.metal_trace.dtype == torch.bool
    assert all(getattr(result, field.name).device == scene.device for field in fields(result))

    torch.testing.assert_close(result.expected_readout, scanner.simulate(scene))
    torch.testing.assert_close(result.reference_readout, scanner.simulate(reference))
    torch.testing.assert_close(result.noiseless_reconstruction, scanner.reconstruct(result.expected_readout))
    torch.testing.assert_close(result.reference_reconstruction, scanner.reconstruct(result.reference_readout))
    assert bool(result.metal_trace[0].any())
    assert not bool(result.metal_trace[1].any())
    on_trace = result.metal_trace[:, None, None].expand_as(result.expected_readout)
    expected_loss = result.reference_readout - result.expected_readout
    assert bool((expected_loss[on_trace] > 0.01).any())
    torch.testing.assert_close(expected_loss[~on_trace], torch.zeros_like(expected_loss[~on_trace]))

    delayed_generator = torch.Generator(device=device).manual_seed(61)
    torch.testing.assert_close(result.sampled_readout, scanner.sample(scene, generator=delayed_generator))
    torch.testing.assert_close(result.noisy_reconstruction, scanner.reconstruct(result.sampled_readout))
    assert not result.noisy_reconstruction.requires_grad
    gradient, = torch.autograd.grad(result.noiseless_reconstruction.sum() + result.reference_readout.sum(), scene)
    assert bool(torch.isfinite(gradient).all())
    assert bool((gradient != 0).any())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_explicit_reference_supports_3d_numpy_execution(device):
    scanner = _scanner(device, cone=True, output="numpy")
    reference = np.zeros((1, 3, 8, 10, 3), dtype=np.float32)
    reference[:, 0] = .9
    scene = reference.copy()
    scene[:, 0, 2:4, 2:4, :] = .1
    scene[:, 1, 2:4, 2:4, :] = .8
    result = simulate_metal_artifacts(scanner, scene, metal_material_indices=1, reference_scene=reference)
    assert all(isinstance(getattr(result, field.name), np.ndarray) for field in fields(result))
    assert result.noisy_reconstruction.shape == (1, 2, 2, 8, 10, 3)
    assert result.metal_trace.shape == (1, 12, 13, 7)
    assert result.metal_trace.dtype == np.bool_
    assert bool(result.metal_trace.any())
    np.testing.assert_allclose(result.reference_readout, scanner.simulate(reference), rtol=1e-6)
    np.testing.assert_allclose(result.reference_reconstruction, scanner.reconstruct(result.reference_readout), atol=1e-7)


def test_transmission_floor_changes_starved_reconstruction_without_changing_raw_samples():
    geometry = FanBeamGeometry((8, 10), 12, 13, 30., 20.)
    scanner = SpectralCT(
        geometry,
        spectrum=XRaySpectrum(torch.tensor([60.]), torch.tensor([[20.]])),
        attenuation_mm_inv=torch.tensor([[.02], [10.]]),
        detector=PhotonCountingDetector(dark_offset=3.),
        execution=ExecutionConfig(device="cpu"),
    )
    scene = torch.zeros((1, 2, 8, 10))
    scene[:, 0] = 1.
    scene[:, 0, 2:6, 4:7] = 0.
    scene[:, 1, 2:6, 4:7] = 1.
    options = {"metal_material_indices": 1, "replacement_material_index": 0}
    generator = torch.Generator().manual_seed(3)
    seed_state = generator.get_state().clone()
    with pytest.raises(ValueError, match="minimum_transmission"):
        simulate_metal_artifacts(scanner, scene, generator=generator, minimum_transmission=0, **options)
    torch.testing.assert_close(generator.get_state(), seed_state)
    narrow = simulate_metal_artifacts(scanner, scene, generator=torch.Generator().manual_seed(3), **options)
    broad = simulate_metal_artifacts(
        scanner, scene, generator=torch.Generator().manual_seed(3), minimum_transmission=.02, **options,
    )
    assert bool((broad.sampled_readout[broad.metal_trace[:, None, None]] == scanner.dark_offset).any())
    torch.testing.assert_close(narrow.sampled_readout, broad.sampled_readout)
    assert not torch.allclose(narrow.noisy_reconstruction, broad.noisy_reconstruction)
    line_integrals = intensity_to_line_integrals(
        broad.sampled_readout, flat=scanner.air_scan(), dark=scanner.dark_offset, minimum_transmission=.02,
    )
    expected = CTSimulator(geometry, execution=scanner.execution).reconstruct(line_integrals.flatten(1, 2))
    torch.testing.assert_close(broad.noisy_reconstruction, expected.unflatten(1, (1, 1)))


def test_metal_artifact_rejects_invalid_materials_and_reference_strategy():
    scanner = _scanner("cpu")
    scene = torch.zeros((1, 3, 8, 10))
    with pytest.raises(ValueError, match="exactly one"):
        simulate_metal_artifacts(scanner, scene, metal_material_indices=1)
    with pytest.raises(ValueError, match="unique indices"):
        simulate_metal_artifacts(scanner, scene, metal_material_indices=(1, 1), replacement_material_index=0)
    with pytest.raises(ValueError, match="nonmetal"):
        simulate_metal_artifacts(scanner, scene, metal_material_indices=1, replacement_material_index=1)
    with pytest.raises(ValueError, match="batch size"):
        simulate_metal_artifacts(scanner, scene, metal_material_indices=1, reference_scene=scene.repeat(2, 1, 1, 1))
    reference = scene.clone()
    reference[:, 1] = .9
    with pytest.raises(ValueError, match="must be zero"):
        simulate_metal_artifacts(scanner, scene, metal_material_indices=1, reference_scene=reference)
    scene[:, 1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonnegative material fractions"):
        simulate_metal_artifacts(scanner, scene, metal_material_indices=1, replacement_material_index=0)
