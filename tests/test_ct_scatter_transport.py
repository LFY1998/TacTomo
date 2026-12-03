from dataclasses import replace

import numpy as np
import pytest

from tactomo.ct.scatter_reference import ComptonPencilSlab
from tactomo.ct.scatter_transport import simulate_compton_slab


@pytest.fixture
def slab():
    return ComptonPencilSlab(
        energy_kev=80.0,
        thickness_mm=30.0,
        air_gap_mm=60.0,
        electron_density_mm3=3.3428e20,
        attenuation_energies_kev=(1, 20, 40, 50, 60, 80, 100),
        attenuation_mm_inv=(407.8, 0.08096, 0.02683, 0.02269, 0.02059, 0.01837, 0.01707),
        u_edges_mm=np.linspace(-148.5, 148.5, 14),
        v_edges_mm=np.linspace(-148.5, 148.5, 14),
        energy_edges_kev=(68, 74, 77, 81, 90),
    )


def _assert_conservation(result):
    assert result.histories == (
        result.detected_counts.sum() + result.absorbed + result.upstream_escape
        + result.panel_miss + result.energy_miss + result.collision_limit
    )


def test_exact_empty_slab_and_detector_acceptance(slab):
    empty = replace(slab, thickness_mm=0)
    result = simulate_compton_slab(empty, 123, batch_size=50)
    _assert_conservation(result)
    assert result.detected_counts[0, 2, 6, 6] == 123
    assert result.detected_energy_kev[0, 2, 6, 6] == 123 * 80
    assert not result.standard_error.any()

    off_axis = simulate_compton_slab(replace(empty, u_edges_mm=(1, 2)), 7)
    _assert_conservation(off_axis)
    assert off_axis.panel_miss == 7
    out_of_window = simulate_compton_slab(replace(empty, energy_edges_kev=(65, 79)), 9)
    _assert_conservation(out_of_window)
    assert out_of_window.energy_miss == 9


def test_pure_absorption_matches_exponential(slab):
    absorber = replace(slab, electron_density_mm3=0)
    result = simulate_compton_slab(absorber, 75_000, batch_size=8192)
    _assert_conservation(result)
    p = np.exp(-0.01837 * absorber.thickness_mm)
    assert pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / result.histories)) == result.detected_probability.sum()
    assert result.absorbed == result.histories - result.detected_counts.sum()
    assert not result.detected_counts[1:].any()


def test_single_scatter_matches_quadrature_with_multiple_scatter_enabled(slab):
    reference = slab.quadrature(depth_order=24, pixel_order=16)
    result = simulate_compton_slab(slab, 600_000, seed=30415, batch_size=70_000)
    _assert_conservation(result)
    target = np.concatenate(([reference.primary.sum()], reference.scatter.sum(axis=(1, 2))))
    sample = np.concatenate(([result.detected_probability[0].sum()], result.detected_probability[1].sum(axis=(1, 2))))
    assert (np.abs(sample - target) <= 5 * np.sqrt(target * (1 - target) / result.histories)).all()
    assert result.detected_probability[2].sum() > 0
    assert result.upstream_escape > 0
    assert result.collision_limit == 0
    assert not result.detected_counts[:, -1].any()

    # Aggregate spatial cells before computing a binomial standard error.
    counts = result.detected_counts[:, :-1].sum(axis=(2, 3))
    energy = result.detected_energy_kev[:, :-1].sum(axis=(2, 3))
    occupied = counts > 0
    means = energy[occupied] / counts[occupied]
    lower = np.broadcast_to(slab.energy_edges_kev[:3], occupied.shape)[occupied]
    upper = np.broadcast_to(slab.energy_edges_kev[1:4], occupied.shape)[occupied]
    assert ((means >= lower) & (means <= upper) & (means <= slab.energy_kev)).all()


def test_collision_limit_and_reproducibility(slab):
    result = simulate_compton_slab(slab, 75_000, max_scatter_order=0, seed=715, batch_size=8192)
    repeated = simulate_compton_slab(slab, 75_000, max_scatter_order=0, seed=715, batch_size=8192)
    _assert_conservation(result)
    np.testing.assert_array_equal(result.detected_counts, repeated.detected_counts)
    assert result.collision_limit == repeated.collision_limit
    analytic = (1 - np.exp(-0.01837 * slab.thickness_mm)) * slab._compton_coefficient() / 0.01837
    error = np.sqrt(analytic * (1 - analytic) / result.histories)
    assert result.collision_limit / result.histories == pytest.approx(analytic, abs=5 * error)
    assert not result.detected_counts[1:].any()


def test_rejects_uncovered_and_incompatible_attenuation(slab):
    short = replace(slab, attenuation_energies_kev=(60, 80, 100), attenuation_mm_inv=(0.02059, 0.01837, 0.01707))
    with pytest.raises(ValueError, match="table must cover"):
        simulate_compton_slab(short, 100)
    inconsistent = replace(slab, attenuation_mm_inv=(407.8, 0.015, 0.015, 0.02269, 0.02059, 0.01837, 0.01707))
    with pytest.raises(ValueError, match="include the free-electron Compton coefficient"):
        simulate_compton_slab(inconsistent, 100)
    with pytest.raises(ValueError, match="batch_size"):
        simulate_compton_slab(slab, 100, batch_size=0)
