"""Collision-order Monte Carlo reference for a homogeneous CT slab."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from tactomo.core import ExecutionConfig

from .scatter_reference import (
    ComptonPencilSlab,
    _ELECTRON_RADIUS_MM,
    _ELECTRON_REST_KEV,
    _bin,
    _compton,
    _torch_attenuation,
    _torch_bin,
    _torch_generator,
)


_KN_COSINE, _KN_WEIGHTS = np.polynomial.legendre.leggauss(16)
_KN_CLOSED_FORM_MIN_ALPHA = 0.04


@dataclass(frozen=True)
class SlabTransportResult:
    """Detector tallies and mutually exclusive outcomes per incident history.

    Arrays have layout `(order, energy, U, V)`. The order axis contains
    uncollided, single Compton and multiple Compton histories, respectively.
    `detected_energy_kev` sums photon energies in each cell before normalization.
    A history escaping downstream may miss the panel or arrive outside the
    energy windows. `collision_limit` bounds the number of omitted detections.
    """

    histories: int
    detected_counts: np.ndarray
    detected_energy_kev: np.ndarray
    absorbed: int
    upstream_escape: int
    panel_miss: int
    energy_miss: int
    collision_limit: int

    @property
    def detected_probability(self) -> np.ndarray:
        """Photon counts per incident photon, by order, energy and pixel."""
        return self.detected_counts / self.histories

    @property
    def standard_error(self) -> np.ndarray:
        """Estimated per-cell standard error of detected probability."""
        probability = self.detected_probability
        return np.sqrt(probability * (1 - probability) / self.histories)


def _kn_integral(alpha, logarithm):
    width = 1 + 2 * alpha
    return (
        ((1 + alpha) / alpha) / alpha * (2 * (1 + alpha) / width - logarithm / alpha)
        + logarithm / (2 * alpha) - ((1 + 3 * alpha) / width) / width
    )


def _free_electron_attenuation(energy, density):
    """Integrate the azimuthally symmetric differential Klein–Nishina cross section."""
    energy = np.asarray(energy, dtype=np.float64)
    alpha = energy / _ELECTRON_REST_KEV
    integral = np.empty_like(alpha)
    low = alpha < _KN_CLOSED_FORM_MIN_ALPHA
    # Direct quadrature avoids cancellation in the low-energy closed form.
    _, differential = _compton(energy[low, None], _KN_COSINE)
    integral[low] = (differential * _KN_WEIGHTS).sum(-1)
    alpha = alpha[~low]
    integral[~low] = _kn_integral(alpha, np.log1p(2 * alpha))
    return (density * (2 * math.pi * _ELECTRON_RADIUS_MM**2)) * integral


def _validate_attenuation(slab, max_scatter_order):
    if not slab.thickness_mm or not slab.electron_density_mm3:
        return
    energy = slab.energy_kev
    # Each backscatter adds 2/m_ec² to the reciprocal photon energy.
    minimum = energy / (1 + (2 * (energy / _ELECTRON_REST_KEV)) * max_scatter_order)
    if slab.attenuation_energies_kev[0] > minimum:
        raise ValueError(
            f"For max_scatter_order={max_scatter_order}, the attenuation table must cover {minimum:.6g} keV."
        )
    knots = slab.attenuation_energies_kev
    knots = np.r_[minimum, knots[(knots > minimum) & (knots < energy)], energy]
    # The free-electron coefficient is convex in energy. With linear table
    # interpolation, checking the segment ends bounds it over each segment.
    if np.any(_free_electron_attenuation(knots, slab.electron_density_mm3) > slab._attenuation(knots) * (1 + 1e-8)):
        raise ValueError(
            "Total attenuation must include the free-electron Compton coefficient over the transport range."
        )


def _scatter(energy, direction, rng):
    cosine = np.empty(len(energy))
    pending = np.arange(len(energy))
    while len(pending):
        trial = rng.uniform(-1, 1, len(pending))
        _, cross_section = _compton(energy[pending], trial)
        accepted = rng.random(len(pending)) < cross_section
        cosine[pending[accepted]] = trial[accepted]
        pending = pending[~accepted]
    energy, _ = _compton(energy, cosine)

    # Build a local frame around the incident direction, sampling each
    # collision with the unpolarized angular distribution.
    axis = np.zeros_like(direction)
    axis[np.arange(len(direction)), np.where(np.abs(direction[:, 2]) < 0.9, 2, 0)] = 1
    tangent = np.cross(axis, direction)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    orthogonal = np.cross(direction, tangent)
    azimuth = rng.uniform(-math.pi, math.pi, len(cosine))
    sine = np.sqrt(1 - cosine**2)
    return energy, (
        cosine[:, None] * direction
        + (sine * np.cos(azimuth))[:, None] * tangent
        + (sine * np.sin(azimuth))[:, None] * orthogonal
    )


def _score_panel(slab, distance, position, direction, energy, counts, energy_sum):
    panel_x = position[:, :2] + distance[:, None] * direction[:, :2]
    u = _bin(slab.u_edges_mm, panel_x[:, 0])
    v = _bin(slab.v_edges_mm, panel_x[:, 1])
    window = _bin(slab.energy_edges_kev, energy)
    on_panel = (u >= 0) & (u < counts.shape[1]) & (v >= 0) & (v < counts.shape[2])
    detected = on_panel & (window >= 0) & (window < counts.shape[0])
    index = (window[detected], u[detected], v[detected])
    np.add.at(counts, index, 1)
    np.add.at(energy_sum, index, energy[detected])
    return len(energy) - np.count_nonzero(on_panel), np.count_nonzero(on_panel & ~detected)


def _torch_scatter(energy, direction, generator):
    cosine = torch.empty_like(energy)
    pending = torch.arange(energy.numel(), device=energy.device)
    while pending.numel():
        # Trial groups keep rejection sampling exact while reducing launches
        # and device-to-host scheduling points when few histories remain.
        trials = energy.new_empty((pending.numel(), 4)).uniform_(-1, 1, generator=generator)
        _, cross_section = _compton(energy[pending, None], trials)
        accepted = torch.empty_like(trials).uniform_(generator=generator) < cross_section
        first = accepted.to(torch.int64).argmax(dim=-1, keepdim=True)
        found = accepted.any(dim=-1)
        cosine[pending[found]] = trials.gather(1, first).squeeze(1)[found]
        pending = pending[~found]
    energy, _ = _compton(energy, cosine)

    axis = torch.zeros_like(direction)
    along_z = direction[:, 2].abs() < 0.9
    axis[:, 2] = along_z
    axis[:, 0] = ~along_z
    tangent = torch.linalg.cross(axis, direction)
    tangent /= torch.linalg.vector_norm(tangent, dim=1, keepdim=True)
    orthogonal = torch.linalg.cross(direction, tangent)
    azimuth = torch.empty_like(cosine).uniform_(-math.pi, math.pi, generator=generator)
    sine = (1 - cosine.square()).sqrt()
    return energy, (
        cosine[:, None] * direction
        + (sine * azimuth.cos())[:, None] * tangent
        + (sine * azimuth.sin())[:, None] * orthogonal
    )


def _torch_score_panel(edges, detector, position, direction, energy, counts, energy_sum):
    distance = (detector - position[:, 2]) / direction[:, 2]
    panel_xy = position[:, :2] + distance[:, None] * direction[:, :2]
    u = _torch_bin(edges[1], panel_xy[:, 0])
    v = _torch_bin(edges[2], panel_xy[:, 1])
    window = _torch_bin(edges[0], energy)
    on_panel = (u >= 0) & (u < counts.shape[1]) & (v >= 0) & (v < counts.shape[2])
    detected = on_panel & (window >= 0) & (window < counts.shape[0])
    selected = torch.nonzero(detected, as_tuple=True)[0]
    index = ((window[selected] * counts.shape[1]) + u[selected]) * counts.shape[2] + v[selected]
    counts.view(-1).scatter_add_(0, index, torch.ones_like(index))
    energy_sum.view(-1).scatter_add_(0, index, energy[selected])
    panel_hits = on_panel.sum()
    return energy.numel() - panel_hits, panel_hits - selected.numel()


@torch.no_grad()
def _simulate_cuda(slab, histories, seed, batch_size, max_scatter_order, device):
    generator = _torch_generator(device, seed)
    counts = torch.zeros((3, *slab.shape), dtype=torch.int64, device=device)
    energy_sum = torch.zeros_like(counts, dtype=torch.float64)
    outcomes = torch.zeros(5, dtype=torch.int64, device=device)
    absorbed, upstream_escape, panel_miss, energy_miss, collision_limit = outcomes.unbind()
    knots, attenuation, cosine, weights = (
        torch.tensor(table, device=device, dtype=torch.float64)
        for table in (slab.attenuation_energies_kev, slab.attenuation_mm_inv, _KN_COSINE, _KN_WEIGHTS)
    )
    edges = tuple(
        torch.tensor(table, device=device, dtype=torch.float64)
        for table in (slab.energy_edges_kev, slab.u_edges_mm, slab.v_edges_mm)
    )
    scale = slab.electron_density_mm3 * (2 * math.pi * _ELECTRON_RADIUS_MM**2)
    slab_end = slab.thickness_mm
    detector = slab_end + slab.air_gap_mm
    primary = tuple(
        int(_bin(edge, value)) for edge, value in zip(
            (slab.energy_edges_kev, slab.u_edges_mm, slab.v_edges_mm), (slab.energy_kev, 0, 0),
        )
    )
    primary_on_panel = all(0 <= pixel < extent for pixel, extent in zip(primary[1:], slab.shape[1:]))

    for start in range(0, histories, batch_size):
        size = min(batch_size, histories - start)
        position = energy_sum.new_zeros((size, 3))
        direction = torch.zeros_like(position)
        direction[:, 2] = 1
        energy = energy_sum.new_full((size,), slab.energy_kev)
        for order in range(max_scatter_order + 1):
            mu = _torch_attenuation(energy, knots, attenuation)
            flight = torch.empty_like(energy).exponential_(generator=generator) / mu
            flight.masked_fill_(mu == 0, float("inf"))
            normal = direction[:, 2]
            dz = torch.where(normal > 0, slab_end, 0) - position[:, 2]
            face_distance = torch.where(normal != 0, dz / normal, float("inf"))
            collided = flight < face_distance
            if order == 0:
                # The pencil beam shares one detector cell before scattering.
                uncollided = (~collided).sum()
                if not primary_on_panel:
                    panel_miss += uncollided
                elif not 0 <= primary[0] < slab.shape[0]:
                    energy_miss += uncollided
                else:
                    counts[(0, *primary)] += uncollided
                    energy_sum[(0, *primary)] += uncollided.to(energy_sum.dtype) * slab.energy_kev
            else:
                upstream_escape += ((~collided) & (normal < 0)).sum()
                downstream = torch.nonzero((~collided) & (normal > 0), as_tuple=True)[0]
                layer = min(order, 2)
                missed, excluded = _torch_score_panel(
                    edges, detector, position[downstream], direction[downstream], energy[downstream],
                    counts[layer], energy_sum[layer],
                )
                panel_miss += missed
                energy_miss += excluded

            collisions = torch.nonzero(collided, as_tuple=True)[0]
            if not collisions.numel():
                break
            if not slab.electron_density_mm3:
                absorbed += collisions.numel()
                break

            collision_energy = energy[collisions]
            alpha = collision_energy / _ELECTRON_REST_KEV
            safe_alpha = alpha.clamp_min(_KN_CLOSED_FORM_MIN_ALPHA)
            integral = _kn_integral(safe_alpha, (2 * safe_alpha).log1p())
            low = torch.nonzero(alpha < _KN_CLOSED_FORM_MIN_ALPHA, as_tuple=True)[0]
            if low.numel():
                _, differential = _compton(collision_energy[low, None], cosine)
                integral[low] = (differential * weights).sum(-1)
            scattered = torch.empty_like(alpha).uniform_(generator=generator) * mu[collisions] < scale * integral
            continuation = collisions[scattered]
            absorbed += collisions.numel() - continuation.numel()
            if not continuation.numel():
                break
            if order == max_scatter_order:
                collision_limit += continuation.numel()
                break
            direction = direction[continuation]
            position = position[continuation] + flight[continuation, None] * direction
            position[:, 2].clamp_(0, slab_end)
            energy, direction = _torch_scatter(energy[continuation], direction, generator)

    return SlabTransportResult(histories, counts.cpu().numpy(), energy_sum.cpu().numpy(), *outcomes.tolist())


def simulate_compton_slab(
    slab: ComptonPencilSlab,
    histories: int,
    *,
    seed: int = 0,
    batch_size: int = 100_000,
    max_scatter_order: int = 64,
    device: torch.device | str | None = "cpu",
) -> SlabTransportResult:
    """Track repeated Compton collisions through both faces of a uniform slab.

    Total attenuation is linearly interpolated from the supplied table. At
    each collision, the free-electron Compton coefficient determines the
    probability of scattering. The remainder terminates the history as
    effective absorption. Polarization, coherent scattering and secondary
    photons are outside this model. The gap to the detector is nonattenuating.

    Input attenuation must cover the possible energy after `max_scatter_order`
    backscatters. Histories that would scatter again after that order are
    tallied separately. Peak history storage scales with `batch_size`.

    ``device="cuda"`` transports and tallies batches on the GPU, returning
    the same NumPy result fields as the CPU implementation. ``device=None``
    selects CUDA when available. CPU and CUDA use device-specific RNGs.
    """
    for name, value, minimum in (
        ("histories", histories, 1), ("batch_size", batch_size, 1), ("max_scatter_order", max_scatter_order, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    _validate_attenuation(slab, max_scatter_order)
    device = ExecutionConfig(device=device).resolve_device()
    if device.type == "cuda":
        return _simulate_cuda(slab, int(histories), seed, int(batch_size), int(max_scatter_order), device)

    rng = np.random.default_rng(seed)
    counts = np.zeros((3, *slab.shape), dtype=np.int64)
    energy_sum = np.zeros_like(counts, dtype=np.float64)
    absorbed = upstream_escape = panel_miss = energy_miss = collision_limit = 0
    slab_end = slab.thickness_mm
    detector = slab_end + slab.air_gap_mm
    for start in range(0, histories, batch_size):
        size = min(batch_size, histories - start)
        position = np.zeros((size, 3))
        direction = np.zeros_like(position)
        direction[:, 2] = 1
        energy = np.full(size, slab.energy_kev, dtype=np.float64)

        for order in range(max_scatter_order + 1):
            mu = slab._attenuation(energy)
            flight = np.full(len(energy), np.inf)
            np.divide(rng.exponential(size=len(energy)), mu, out=flight, where=mu > 0)
            normal = direction[:, 2]
            dz = np.where(normal > 0, slab_end, 0) - position[:, 2]
            face_distance = np.full(len(energy), np.inf)
            np.divide(dz, normal, out=face_distance, where=normal != 0)
            collided = flight < face_distance
            upstream_escape += np.count_nonzero(~collided & (normal < 0))
            downstream = ~collided & (normal > 0)
            layer = min(order, 2)
            missed, excluded = _score_panel(
                slab, (detector - position[downstream, 2]) / normal[downstream],
                position[downstream], direction[downstream], energy[downstream], counts[layer], energy_sum[layer],
            )
            panel_miss += missed
            energy_miss += excluded
            energy = energy[collided]
            if not len(energy):
                break
            if not slab.electron_density_mm3:
                absorbed += len(energy)
                break

            rate = _free_electron_attenuation(energy, slab.electron_density_mm3)
            scattered = rng.random(len(energy)) * mu[collided] < rate
            absorbed += len(energy) - np.count_nonzero(scattered)
            if not scattered.any():
                break
            if order == max_scatter_order:
                collision_limit += np.count_nonzero(scattered)
                break
            direction = direction[collided][scattered]
            position = position[collided][scattered] + flight[collided][scattered, None] * direction
            position[:, 2] = position[:, 2].clip(0, slab_end)
            energy, direction = _scatter(energy[scattered], direction, rng)

    return SlabTransportResult(
        int(histories), counts, energy_sum, int(absorbed), int(upstream_escape), int(panel_miss),
        int(energy_miss), int(collision_limit),
    )
