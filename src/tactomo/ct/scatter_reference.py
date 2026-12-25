"""Reference single-Compton transport for a pencil beam and homogeneous slab."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import torch
from numpy.typing import ArrayLike

from tactomo.core import ExecutionConfig


# CODATA electron rest energy (keV) and classical radius (mm).
_ELECTRON_REST_KEV = 510.99895
_ELECTRON_RADIUS_MM = 2.8179403262e-12
_QUADRATURE_SAMPLES_PER_BLOCK = 2**18


def _compton(energy, cosine):
    ratio = 1 / (1 + (energy / _ELECTRON_REST_KEV) * (1 - cosine))
    # Unpolarized Klein–Nishina cross section relative to the forward value.
    relative_cross_section = 0.5 * ratio**2 * (ratio + 1 / ratio - (1 - cosine**2))
    return energy * ratio, relative_cross_section


def _ascending(values, name, *, positive=False):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real.")
    array = np.array(values, dtype=np.float64, copy=True)
    if (
        array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all()
        or not (np.diff(array) > 0).all() or (positive and array[0] <= 0)
    ):
        raise ValueError(f"{name} must be finite, strictly increasing and have at least two values.")
    array.flags.writeable = False
    return array


def _bin(edges, values):
    # Follow histogram convention: the final interval includes its right edge.
    indices = np.searchsorted(edges, values, side="right") - 1
    return np.where(values == edges[-1], len(edges) - 2, indices)


def _intervals(edges, nodes, weights):
    midpoint = (edges[:-1] + edges[1:]) / 2
    half_width = np.diff(edges) / 2
    return midpoint[:, None] + half_width[:, None] * nodes, half_width[:, None] * weights


def _torch_bin(edges, values):
    indices = torch.searchsorted(edges, values.contiguous(), right=True) - 1
    return torch.where(values == edges[-1], len(edges) - 2, indices)


def _torch_attenuation(energy, energies, coefficients):
    right = torch.searchsorted(energies, energy.contiguous()).clamp(1, len(energies) - 1)
    left = right - 1
    fraction = (energy - energies[left]) / (energies[right] - energies[left])
    return torch.lerp(coefficients[left], coefficients[right], fraction.clamp(0, 1))


def _torch_generator(device, seed):
    # Accept the same seed specifications as the NumPy reference. Its random
    # stream and Torch's are independent.
    seed = int(np.random.default_rng(seed).bit_generator.random_raw())
    return torch.Generator(device=device).manual_seed(seed)


def _torch_sample_cosine(energy, count, device, generator):
    cosine = torch.empty(count, dtype=torch.float64, device=device)
    pending = torch.arange(count, device=device)
    # Try four proposals at once and retain the first accepted direction.
    while pending.numel():
        trials = torch.rand((2, len(pending), 4), dtype=torch.float64, device=device, generator=generator)
        directions = 2 * trials[0] - 1
        _, relative_cross_section = _compton(energy, directions)
        accepted = trials[1] < relative_cross_section
        hit = accepted.any(dim=-1)
        first = accepted.to(torch.int32).argmax(dim=-1, keepdim=True)
        cosine[pending[hit]] = directions.gather(-1, first).squeeze(-1)[hit]
        pending = pending[~hit]
    return cosine


@dataclass(frozen=True)
class SlabScatterResponse:
    """Primary and scattered photons per incident photon in (energy, U, V) layout."""

    primary: np.ndarray
    scatter: np.ndarray
    scattered_energy_kev: np.ndarray


@dataclass(frozen=True)
class ComptonPencilSlab:
    """Normal monoenergetic pencil beam at (U,V) = (0,0) and a fixed downstream panel.

    The homogeneous slab extends indefinitely transverse to the beam. The
    incident beam is unpolarized. Electrons scatter as free, stationary
    particles and the supplied total attenuation controls both flight paths.
    Only histories with zero or exactly one interaction reach the result.
    The detector counts all photons crossing its active area in the supplied
    energy windows. Distances are mm and linear attenuation is inverse mm.
    """

    energy_kev: float
    thickness_mm: float
    air_gap_mm: float
    electron_density_mm3: float
    attenuation_energies_kev: ArrayLike
    attenuation_mm_inv: ArrayLike
    u_edges_mm: ArrayLike
    v_edges_mm: ArrayLike
    energy_edges_kev: ArrayLike

    def __post_init__(self):
        for name in ("energy_kev", "thickness_mm", "air_gap_mm", "electron_density_mm3"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
            if name in ("energy_kev", "air_gap_mm") and value == 0:
                raise ValueError(f"{name} must be positive.")

        for name in ("attenuation_energies_kev", "u_edges_mm", "v_edges_mm", "energy_edges_kev"):
            values = _ascending(getattr(self, name), name, positive=name.endswith("kev"))
            object.__setattr__(self, name, values)
        if np.iscomplexobj(self.attenuation_mm_inv):
            raise ValueError("attenuation_mm_inv must be real.")
        total = np.array(self.attenuation_mm_inv, dtype=np.float64, copy=True)
        if total.shape != self.attenuation_energies_kev.shape or not (np.isfinite(total) & (total >= 0)).all():
            raise ValueError("attenuation_mm_inv must match the energy table and contain finite nonnegative values.")
        total.flags.writeable = False
        object.__setattr__(self, "attenuation_mm_inv", total)

        extent_u = max(abs(self.u_edges_mm[0]), abs(self.u_edges_mm[-1]))
        extent_v = max(abs(self.v_edges_mm[0]), abs(self.v_edges_mm[-1]))
        smallest_cosine = self.air_gap_mm / math.hypot(self.air_gap_mm, extent_u, extent_v)
        lowest_energy, _ = _compton(self.energy_kev, smallest_cosine)
        if self.attenuation_energies_kev[0] > lowest_energy or self.attenuation_energies_kev[-1] < self.energy_kev:
            raise ValueError("The attenuation table must cover incident and scattered energies at the detector.")
        if self._compton_coefficient() > self._attenuation(self.energy_kev) * (1 + 1e-8):
            raise ValueError("The incident total attenuation must include the free-electron Compton coefficient.")

    @property
    def shape(self):
        return (len(self.energy_edges_kev) - 1, len(self.u_edges_mm) - 1, len(self.v_edges_mm) - 1)

    def _attenuation(self, energy):
        return np.interp(energy, self.attenuation_energies_kev, self.attenuation_mm_inv)

    def _compton_coefficient(self):
        if not self.electron_density_mm3:
            return 0.0
        cosine, weights = np.polynomial.legendre.leggauss(48)
        _, cross_section = _compton(self.energy_kev, cosine)
        return self.electron_density_mm3 * _ELECTRON_RADIUS_MM**2 * (2 * math.pi * np.dot(weights, cross_section))

    def _primary(self, probability):
        primary = np.zeros(self.shape)
        index = tuple(
            int(_bin(edges, value))
            for edges, value in zip((self.energy_edges_kev, self.u_edges_mm, self.v_edges_mm), (self.energy_kev, 0, 0))
        )
        if all(0 <= coordinate < size for coordinate, size in zip(index, self.shape)):
            primary[index] = probability
        return primary

    def _quadrature_grid(self, depth_order, pixel_order):
        z, depth_weights = np.polynomial.legendre.leggauss(depth_order)
        z, depth_weights = _intervals(np.array([0.0, self.thickness_mm]), z, depth_weights)
        x, pixel_weights = np.polynomial.legendre.leggauss(pixel_order)
        u, u_weights = _intervals(self.u_edges_mm, x, pixel_weights)
        v, v_weights = _intervals(self.v_edges_mm, x, pixel_weights)
        return z[0], depth_weights[0], u, u_weights, v, v_weights

    def quadrature(self, *, depth_order=16, pixel_order=12, device="cpu") -> SlabScatterResponse:
        """Integrate first-collision transport and return NumPy detector arrays.

        ``device="cuda"`` evaluates quadrature in bounded detector blocks on
        the GPU. The default retains the NumPy CPU implementation.
        """
        for order in (depth_order, pixel_order):
            if isinstance(order, bool) or not isinstance(order, Integral) or order < 1:
                raise ValueError("Quadrature orders must be positive integers.")
        device = ExecutionConfig(device=device).resolve_device()
        if device.type == "cuda":
            return self._quadrature_cuda(depth_order, pixel_order, device)

        scatter = np.zeros(self.shape)
        deposited = np.zeros_like(scatter)
        mu = self._attenuation(self.energy_kev)
        primary = self._primary(math.exp(-mu * self.thickness_mm))
        if not self.thickness_mm or not self.electron_density_mm3:
            return SlabScatterResponse(primary, scatter, deposited)

        z, depth_weights, u, u_weights, v, v_weights = self._quadrature_grid(depth_order, pixel_order)
        radius_sq = u[:, :, None, None]**2 + v[None, None, :, :]**2
        area = u_weights[:, :, None, None] * v_weights[None, None, :, :]
        multiplier = self.electron_density_mm3 * _ELECTRON_RADIUS_MM**2

        for depth, dz in zip(z, depth_weights):
            remaining = self.thickness_mm - depth
            normal = remaining + self.air_gap_mm
            distance_sq = radius_sq + normal**2
            cosine = normal / np.sqrt(distance_sq)
            energy, cross_section = _compton(self.energy_kev, cosine)
            # Solid angle of a detector differential area viewed from the collision.
            solid_angle = (cosine / distance_sq) * area
            survival = np.exp(-mu * depth - self._attenuation(energy) * (remaining / cosine))
            contribution = (multiplier * dz) * cross_section * survival * solid_angle
            windows = _bin(self.energy_edges_kev, energy)
            for window in range(len(scatter)):
                accepted = np.where(windows == window, contribution, 0)
                scatter[window] += accepted.sum(axis=(1, 3))
                deposited[window] += (energy * accepted).sum(axis=(1, 3))
        return SlabScatterResponse(primary, scatter, deposited)

    def _quadrature_cuda(self, depth_order, pixel_order, device):
        windows, pixels_u, pixels_v = self.shape
        scatter = torch.zeros((windows, pixels_u * pixels_v), dtype=torch.float64, device=device)
        deposited = torch.zeros_like(scatter)
        mu = self._attenuation(self.energy_kev)
        primary = self._primary(math.exp(-mu * self.thickness_mm))
        if self.thickness_mm and self.electron_density_mm3:
            z, depth_weights, *detector_grid = self._quadrature_grid(depth_order, pixel_order)
            u, u_weights, v, v_weights = (torch.tensor(table, device=device) for table in detector_grid)
            energies = torch.tensor(self.attenuation_energies_kev, device=device)
            coefficients = torch.tensor(self.attenuation_mm_inv, device=device)
            window_edges = torch.tensor(self.energy_edges_kev, device=device)
            multiplier = self.electron_density_mm3 * _ELECTRON_RADIUS_MM**2
            block_size = max(1, _QUADRATURE_SAMPLES_PER_BLOCK // pixel_order**2)
            for start in range(0, pixels_u * pixels_v, block_size):
                stop = min(pixels_u * pixels_v, start + block_size)
                pixels = torch.arange(start, stop, device=device)
                iu, iv = pixels // pixels_v, pixels % pixels_v
                radius_sq = u[iu, :, None].square() + v[iv, None, :].square()
                area = u_weights[iu, :, None] * v_weights[iv, None, :]
                for depth, dz in zip(z, depth_weights):
                    remaining = self.thickness_mm - depth
                    normal = remaining + self.air_gap_mm
                    distance_sq = radius_sq + normal**2
                    cosine = normal / distance_sq.sqrt()
                    energy, cross_section = _compton(self.energy_kev, cosine)
                    solid_angle = (cosine / distance_sq) * area
                    mu_scatter = _torch_attenuation(energy, energies, coefficients)
                    survival = (-mu * depth - mu_scatter * (remaining / cosine)).exp()
                    contribution = (multiplier * dz) * cross_section * survival * solid_angle
                    energy_window = _torch_bin(window_edges, energy)
                    for window in range(windows):
                        accepted = torch.where(energy_window == window, contribution, 0)
                        scatter[window, start:stop].add_(accepted.sum(dim=(-2, -1)))
                        deposited[window, start:stop].add_((energy * accepted).sum(dim=(-2, -1)))
        return SlabScatterResponse(
            primary, scatter.reshape(self.shape).cpu().numpy(), deposited.reshape(self.shape).cpu().numpy(),
        )

    def monte_carlo(self, histories, *, seed=0, batch_size=200_000, device="cpu") -> SlabScatterResponse:
        """Track first interactions and detected photons in batches.

        ``device="cuda"`` samples and scores histories on the GPU. The seed
        controls the random stream on the selected backend. Both return
        NumPy detector arrays.
        """
        for name, value in (("histories", histories), ("batch_size", batch_size)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        device = ExecutionConfig(device=device).resolve_device()
        if device.type == "cuda":
            return self._monte_carlo_cuda(histories, seed, batch_size, device)
        scatter = np.zeros(math.prod(self.shape))
        deposited = np.zeros_like(scatter)
        mu = self._attenuation(self.energy_kev)
        if not mu or not self.thickness_mm:
            return SlabScatterResponse(self._primary(1), scatter.reshape(self.shape), deposited.reshape(self.shape))

        compton_fraction = min(1.0, self._compton_coefficient() / mu)
        rng = np.random.default_rng(seed)
        direct = 0
        for start in range(0, histories, batch_size):
            depth = rng.exponential(1 / mu, min(batch_size, histories - start))
            collided = depth < self.thickness_mm
            direct += len(depth) - np.count_nonzero(collided)
            depth = depth[collided]
            depth = depth[rng.random(len(depth)) < compton_fraction]
            if not len(depth):
                continue

            # Rejection from uniform cos(theta) with the forward cross section
            # as the envelope. Azimuth is independent and uniform.
            cosine = np.empty(len(depth))
            pending = np.arange(len(depth))
            while len(pending):
                trial = rng.uniform(-1, 1, len(pending))
                _, cross_section = _compton(self.energy_kev, trial)
                accepted = rng.random(len(pending)) < cross_section
                cosine[pending[accepted]] = trial[accepted]
                pending = pending[~accepted]
            forward = cosine > 0
            cosine, depth = cosine[forward], depth[forward]
            energy, _ = _compton(self.energy_kev, cosine)
            azimuth = rng.uniform(-math.pi, math.pi, len(cosine))
            remaining = self.thickness_mm - depth
            radial = (remaining + self.air_gap_mm) * np.sqrt(1 - cosine**2) / cosine
            indices = (
                _bin(self.energy_edges_kev, energy),
                _bin(self.u_edges_mm, radial * np.cos(azimuth)),
                _bin(self.v_edges_mm, radial * np.sin(azimuth)),
            )
            on_panel = np.logical_and.reduce([(idx >= 0) & (idx < size) for idx, size in zip(indices, self.shape)])
            on_panel_indices = np.flatnonzero(on_panel)
            probability = np.exp(-self._attenuation(energy[on_panel]) * (remaining[on_panel] / cosine[on_panel]))
            detected = on_panel_indices[rng.random(len(probability)) < probability]
            linear = np.ravel_multi_index(tuple(idx[detected] for idx in indices), self.shape)
            np.add.at(scatter, linear, 1)
            np.add.at(deposited, linear, energy[detected])

        return SlabScatterResponse(
            self._primary(direct / histories), scatter.reshape(self.shape) / histories,
            deposited.reshape(self.shape) / histories,
        )

    def _monte_carlo_cuda(self, histories, seed, batch_size, device):
        windows, pixels_u, pixels_v = self.shape
        scatter = torch.zeros(math.prod(self.shape), dtype=torch.int64, device=device)
        deposited = torch.zeros_like(scatter, dtype=torch.float64)
        mu = self._attenuation(self.energy_kev)
        if not mu or not self.thickness_mm:
            zeros = deposited.reshape(self.shape).cpu().numpy()
            return SlabScatterResponse(self._primary(1), zeros, zeros.copy())

        compton_fraction = min(1.0, self._compton_coefficient() / mu)
        rng = _torch_generator(device, seed)
        edges = tuple(
            torch.tensor(table, device=device) for table in (self.energy_edges_kev, self.u_edges_mm, self.v_edges_mm)
        )
        energies = torch.tensor(self.attenuation_energies_kev, device=device)
        coefficients = torch.tensor(self.attenuation_mm_inv, device=device)
        direct = torch.zeros((), dtype=torch.int64, device=device)
        for start in range(0, histories, batch_size):
            batch = min(batch_size, histories - start)
            random = torch.rand((2, batch), dtype=torch.float64, device=device, generator=rng)
            depth = -torch.log1p(-random[0]) / mu
            collided = depth < self.thickness_mm
            direct += (~collided).sum()
            depth = depth[collided & (random[1] < compton_fraction)]
            if not depth.numel():
                continue

            cosine = _torch_sample_cosine(self.energy_kev, len(depth), device, rng)
            forward = cosine > 0
            cosine, depth = cosine[forward], depth[forward]
            energy, _ = _compton(self.energy_kev, cosine)
            random = torch.rand((2, len(cosine)), dtype=torch.float64, device=device, generator=rng)
            azimuth = (2 * random[0] - 1) * math.pi
            remaining = self.thickness_mm - depth
            radial = (remaining + self.air_gap_mm) * (1 - cosine.square()).sqrt() / cosine
            window, u, v = (_torch_bin(edge, value) for edge, value in zip(
                edges, (energy, radial * azimuth.cos(), radial * azimuth.sin()),
            ))
            on_panel = (window >= 0) & (window < windows) & (u >= 0) & (u < pixels_u) & (v >= 0) & (v < pixels_v)
            candidate = on_panel.nonzero().squeeze(1)
            mu_scatter = _torch_attenuation(energy[candidate], energies, coefficients)
            probability = (-mu_scatter * (remaining[candidate] / cosine[candidate])).exp()
            detected = candidate[random[1, candidate] < probability]
            linear = (window[detected] * pixels_u + u[detected]) * pixels_v + v[detected]
            scatter.scatter_add_(0, linear, torch.ones_like(linear))
            deposited.scatter_add_(0, linear, energy[detected])

        return SlabScatterResponse(
            self._primary(direct.item() / histories),
            (scatter.to(torch.float64).reshape(self.shape) / histories).cpu().numpy(),
            (deposited.reshape(self.shape) / histories).cpu().numpy(),
        )
