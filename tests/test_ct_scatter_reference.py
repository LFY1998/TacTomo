from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo.ct import scatter_reference
from tactomo.ct.scatter_reference import ComptonPencilSlab


@pytest.fixture
def slab():
    return ComptonPencilSlab(
        energy_kev=80.0,
        thickness_mm=30.0,
        air_gap_mm=60.0,
        electron_density_mm3=3.3428e20,
        attenuation_energies_kev=(60.0, 80.0, 100.0),
        attenuation_mm_inv=(0.02059, 0.01837, 0.01707),
        u_edges_mm=np.linspace(-148.5, 148.5, 14),
        v_edges_mm=np.linspace(-148.5, 148.5, 14),
        energy_edges_kev=(68, 74, 77, 81, 90),
    )


def test_slabs_without_compton_and_missing_detector(slab):
    vacuum = replace(slab, attenuation_mm_inv=(0, 0, 0), electron_density_mm3=0.0)
    result = vacuum.quadrature()
    assert result.primary.sum() == 1
    assert result.primary[2, 6, 6] == 1
    assert not np.any(result.scatter)
    np.testing.assert_array_equal(vacuum.monte_carlo(16).primary, result.primary)

    attenuating = replace(slab, electron_density_mm3=0, u_edges_mm=(1, 2, 3))
    result = attenuating.quadrature()
    assert not np.any(result.primary)
    assert not np.any(result.scatter)


def test_small_aperture_matches_integrated_forward_cross_section(slab):
    pixel_size = 0.01
    aperture = replace(
        slab,
        u_edges_mm=(-pixel_size / 2, pixel_size / 2),
        v_edges_mm=(-pixel_size / 2, pixel_size / 2),
        attenuation_mm_inv=(0.023, 0.023, 0.023),
        energy_edges_kev=(79.0, 81.0),
    )
    result = aperture.quadrature()
    # As aperture shrinks to the forward ray, dσ/dΩ approaches r_e²
    # and survival tends to exp(-μ L) regardless of collision depth.
    expected = (
        3.3428e20 * (2.8179403262e-12)**2 * pixel_size**2 * np.exp(-0.023 * 30)
        * (1 / 60 - 1 / 90)
    )
    np.testing.assert_allclose(result.scatter, expected, rtol=3e-7)
    np.testing.assert_allclose(result.scattered_energy_kev / result.scatter, 80.0, rtol=3e-8)


def test_panel_quadrature_matches_independent_random_histories(slab):
    reference = slab.quadrature(depth_order=24, pixel_order=16)
    sample_count = 600_000
    sampled = slab.monte_carlo(sample_count, seed=30415)

    probabilities = np.r_[reference.primary.sum(), reference.scatter.sum(axis=(1, 2))]
    empirical = np.r_[sampled.primary.sum(), sampled.scatter.sum(axis=(1, 2))]
    tolerance = 5 * np.sqrt(probabilities * (1 - probabilities) / sample_count)
    assert np.all(np.abs(empirical - probabilities) <= tolerance)
    assert reference.scatter[0].sum() > 0
    assert not np.any(reference.scatter[-1])
    assert not np.any(sampled.scatter[-1])
    np.testing.assert_allclose(reference.scatter, reference.scatter[:, ::-1, :], atol=1e-15)
    np.testing.assert_allclose(reference.scatter, reference.scatter[:, :, ::-1], atol=1e-15)


def test_required_attenuation_and_finite_shape(slab):
    with pytest.raises(ValueError, match="must cover"):
        replace(slab, attenuation_energies_kev=(76.0, 80.0, 100.0))
    with pytest.raises(ValueError, match="Compton coefficient"):
        replace(slab, attenuation_mm_inv=(0.005, 0.005, 0.005))
    with pytest.raises(ValueError, match="positive integers"):
        slab.quadrature(pixel_order=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_panel_quadrature_matches_cpu_with_blocking(slab, monkeypatch):
    monkeypatch.setattr(scatter_reference, "_QUADRATURE_SAMPLES_PER_BLOCK", 7000)
    slab = replace(slab, v_edges_mm=(-150, -30, -5, 12, 70, 140))
    settings = dict(depth_order=20, pixel_order=12)
    expected = slab.quadrature(**settings)
    actual = slab.quadrature(**settings, device="cuda")
    np.testing.assert_array_equal(actual.primary, expected.primary)
    np.testing.assert_allclose(actual.scatter, expected.scatter, rtol=5e-13, atol=5e-15)
    np.testing.assert_allclose(actual.scattered_energy_kev, expected.scattered_energy_kev, rtol=5e-13, atol=5e-15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_first_scatter_sampling_matches_independent_cpu_quadrature(slab):
    reference = slab.quadrature(depth_order=24, pixel_order=16)
    histories = 400_000
    sampled = slab.monte_carlo(histories, seed=30415, batch_size=32_768, device="cuda")
    probabilities = np.r_[reference.primary.sum(), reference.scatter.sum(axis=(1, 2))]
    empirical = np.r_[sampled.primary.sum(), sampled.scatter.sum(axis=(1, 2))]
    tolerance = 5 * np.sqrt(probabilities * (1 - probabilities) / histories)
    assert np.all(np.abs(empirical - probabilities) <= tolerance)

    first = slab.monte_carlo(12_000, seed=29, batch_size=4096, device="cuda")
    repeated = slab.monte_carlo(12_000, seed=29, batch_size=4096, device="cuda")
    np.testing.assert_array_equal(first.primary, repeated.primary)
    np.testing.assert_array_equal(first.scatter, repeated.scatter)
    np.testing.assert_allclose(first.scattered_energy_kev, repeated.scattered_energy_kev, rtol=1e-14)

    vacuum = replace(slab, attenuation_mm_inv=(0, 0, 0), electron_density_mm3=0)
    empty = vacuum.monte_carlo(23, device="cuda")
    np.testing.assert_array_equal(empty.primary, vacuum.quadrature(device="cuda").primary)
    assert not empty.scatter.any()
    assert not empty.scattered_energy_kev.any()
