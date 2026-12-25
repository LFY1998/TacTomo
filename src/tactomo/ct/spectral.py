"""Polychromatic transmission and detector readout for circular CT."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral, Real

import torch

from tactomo.core import ExecutionConfig, ImagingSystem, TensorType
from tactomo.core.tensors import as_tensor, prepare_tensor, restore_tensor

from ._count_decomposition import fit_count_covariance
from ._count_rng import independent_count_generator
from ._decomposition import fit_material_paths, fit_nonlinear_material_paths, fit_panel_material_paths
from ._joint_reconstruction import fit_nonnegative_image
from .config import ReconstructionConfig
from .detector_spread import DetectorSpread, _DetectorSpread
from .focal import FocalSpot, _project_focal_view_chunk
from .geometry import CTGeometry
from .pileup import PulsePileup, _PileupReadout
from .preprocessing import FlatFieldCalibration, _intensity_fields, _normalized_intensity, intensity_to_line_integrals
from .rate_response import RateDependentResponse, _RateDependentReadout
from .scatter import GaussianScatter, _ScatterBlur
from .scatter_redistribution import AdaptiveScatter, RedistributionScatter, _RedistributionBlur
from .simulator import CTSimulator
from .source_field import AnodeHeelEffect
from .source_filter import BowtieFilter
from .types import TensorLayout


@dataclass(frozen=True)
class XRayFilter:
    """A uniform source filter with one linear attenuation coefficient per energy bin."""

    attenuation_mm_inv: TensorType
    thickness_mm: float


@dataclass(frozen=True)
class XRaySpectrum:
    """Energy-bin centers (E,) and on-axis photons per exposure (S,E), before configured filters.

    `field` describes relative fluence across the fixed detector coordinates.
    Supply an anode model or factors with shape `(U[,V], E)` or `(S, U[,V], E)`.
    The same field is used in all views. The filter stack can contain both
    uniform layers and fan-angle-dependent bowtie filters.
    """

    energy_kev: TensorType
    photons: TensorType
    filters: tuple[XRayFilter | BowtieFilter, ...] = ()
    field: AnodeHeelEffect | TensorType | None = None


@dataclass(frozen=True)
class PhotonCountingDetector:
    """Probabilities of assigning an incident photon to each exclusive bin.

    Use (K,E) for a shared response or (S,K,E) for exposure-specific responses.
    The default is one ideal counting bin. Probabilities can sum to less than
    one (lost photons). PulsePileup provides its own energy thresholds and
    detection efficiency. RateDependentResponse uses an empirical response
    calibrated at several absorbed rates. Gain converts pulse counts to
    readout units, also used for the electronic offset and read noise.
    """

    response: TensorType | None = None
    dark_offset: float = 0.0
    read_noise_std: float = 0.0
    pileup: PulsePileup | None = None
    gain: float = 1.0
    rate_response: RateDependentResponse | None = None


@dataclass(frozen=True)
class EnergyIntegratingDetector:
    """Full energy deposition with an optional energy-dependent efficiency (E,).

    Gain converts deposited keV to readout units, also used for the
    electronic offset and read noise. Optional spread distributes each
    pixel's deposited energy before electronic gain, dark offset and noise.
    A localized fraction of events instead deposits its full energy at
    one randomly chosen pixel, using the same spread probabilities.
    """

    efficiency: TensorType | None = None
    dark_offset: float = 0.0
    read_noise_std: float = 0.0
    gain: float = 1.0
    spread: DetectorSpread | None = None
    localized_fraction: float = 0.0


def _table(name: str, values: TensorType, ndim: int | tuple[int, ...]) -> torch.Tensor:
    tensor = as_tensor(values)
    ranks = (ndim,) if isinstance(ndim, int) else ndim
    if tensor.layout != torch.strided or tensor.is_complex() or tensor.ndim not in ranks or not tensor.numel():
        expected = " or ".join(f"{rank}D" for rank in ranks)
        raise ValueError(f"{name} must be a nonempty real {expected} array.")
    tensor = tensor.detach().to(dtype=torch.float32, device="cpu", copy=True)
    if not bool((torch.isfinite(tensor) & (tensor >= 0)).all()):
        raise ValueError(f"{name} must contain finite, nonnegative values.")
    return tensor


def _scalar(name: str, value: float, *, nonnegative: bool = False) -> float:
    if (
        isinstance(value, bool) or not isinstance(value, Real)
        or not math.isfinite(value) or abs(value) > torch.finfo(torch.float32).max
        or (nonnegative and value < 0)
    ):
        raise ValueError(f"{name} must be finite float32" + (" and nonnegative." if nonnegative else "."))
    return float(value)


def _panel_spectra(field, bowties, geometry, spectra, panel):
    if field is None and not bowties:
        return None
    if isinstance(field, AnodeHeelEffect):
        field = field.relative_fluence(geometry)
    factors = None
    if field is not None:
        factors = _table("spectrum.field", field, (len(panel) + 1, len(panel) + 2))
        if factors.shape == (*panel, spectra.shape[-1]):
            factors = factors.unsqueeze(0)
        elif factors.shape != (spectra.shape[0], *panel, spectra.shape[-1]):
            raise ValueError(f"spectrum.field must match detector shape {panel} and spectrum shape {tuple(spectra.shape)}.")
    for layer in bowties:
        transmission = layer.transmission(geometry)
        if factors is None:
            factors = transmission.unsqueeze(0)
        else:
            factors.mul_(transmission)
    incident = (factors * spectra.reshape(spectra.shape[0], *((1,) * len(panel)), spectra.shape[-1])).movedim(0, -2)
    if not torch.isfinite(incident.sum(-1)).all() or not (incident > 0).any():
        raise ValueError("The field must deliver finite incident fluence and illuminate the detector.")
    return incident.contiguous()


def _energy_transmission(paths, attenuation):
    return (-(paths @ attenuation)).exp()


def _invert_material_table(table, values, maximum, *, nonlinear):
    if nonlinear:
        tolerance = 8 * torch.finfo(table.dtype).eps * table.abs().amax(dim=-1, keepdim=True)
        if (table.diff(dim=-1) < -tolerance).any():
            raise ValueError("The counting calibration requires a monotonic response in every channel.")
        table = table.cummax(dim=-1).values
    if (table[..., 0] >= table[..., -1]).any():
        raise ValueError("Single-material calibration requires a decreasing signal in every channel.")
    size = table.shape[-1]
    values = values.clamp(table[..., :1], table[..., -1:])
    high = torch.searchsorted(table.contiguous(), values.contiguous()).clamp(1, size - 1)
    left, right = table.gather(-1, high - 1), table.gather(-1, high)
    fraction = (values - left) / (right - left).clamp_min(torch.finfo(table.dtype).tiny)
    return (high - 1 + fraction) * (maximum / (size - 1))


class _ReplayTransmission(torch.autograd.Function):
    """Save material paths and recompute energy transmission for derivatives."""

    generate_vmap_rule = True

    @staticmethod
    def forward(paths, attenuation):
        return _energy_transmission(paths, attenuation)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, gradient):
        paths, attenuation = ctx.saved_tensors
        with torch.autocast(device_type=paths.device.type, enabled=False):
            optical_gradient = -gradient * _energy_transmission(paths, attenuation)
            grad_paths = optical_gradient @ attenuation.mT if ctx.needs_input_grad[0] else None
            grad_attenuation = None
            if ctx.needs_input_grad[1]:
                grad_attenuation = paths.flatten(0, -2).mT @ optical_gradient.flatten(0, -2)
        return grad_paths, grad_attenuation

    @staticmethod
    def jvp(ctx, grad_paths, grad_attenuation):
        paths, attenuation = ctx.saved_tensors
        direction = 0 if grad_paths is None else grad_paths @ attenuation
        if grad_attenuation is not None:
            direction = direction + paths @ grad_attenuation
        return -_energy_transmission(paths, attenuation) * direction


def _transmission(paths, attenuation):
    if (
        torch.is_grad_enabled() and (paths.requires_grad or attenuation.requires_grad)
        and not torch.compiler.is_compiling()
    ):
        return _ReplayTransmission.apply(paths, attenuation)
    return _energy_transmission(paths, attenuation)


class SpectralCT(ImagingSystem[TensorType, TensorType]):
    """Simulate primary X-ray transmission from material fractions on the CT grid.

    Input channels in BCHW or BCXYZ correspond to materials, in the order
    of the rows in `attenuation_mm_inv` (M,E). Measurements have layout BSKAU
    or BSKAUV, where S is source exposure and K is detector readout bin.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        geometry: CTGeometry,
        *,
        spectrum: XRaySpectrum,
        attenuation_mm_inv: TensorType,
        detector: PhotonCountingDetector | EnergyIntegratingDetector = EnergyIntegratingDetector(),
        scatter: GaussianScatter | RedistributionScatter | AdaptiveScatter | None = None,
        focal_spot: FocalSpot | None = None,
        layout: TensorLayout | str = TensorLayout.BCHW,
        reconstruction: ReconstructionConfig | None = None,
        execution: ExecutionConfig | None = None,
        ray_chunk_size: int = 16384,
    ) -> None:
        super().__init__()
        if not isinstance(spectrum, XRaySpectrum):
            raise TypeError("spectrum must be an XRaySpectrum.")
        if not isinstance(detector, (PhotonCountingDetector, EnergyIntegratingDetector)):
            raise TypeError("detector must be a PhotonCountingDetector or EnergyIntegratingDetector.")
        if scatter is not None and not isinstance(scatter, (GaussianScatter, RedistributionScatter, AdaptiveScatter)):
            raise TypeError("scatter must be a GaussianScatter, RedistributionScatter, or AdaptiveScatter.")
        if focal_spot is not None and not isinstance(focal_spot, FocalSpot):
            raise TypeError("focal_spot must be a FocalSpot.")
        if layout not in (TensorLayout.BCHW, TensorLayout.BCXYZ):
            raise ValueError("SpectralCT layout must be 'BCHW' or 'BCXYZ', with C as the material axis.")
        if isinstance(ray_chunk_size, bool) or not isinstance(ray_chunk_size, Integral) or ray_chunk_size < 1:
            raise ValueError("ray_chunk_size must be a positive integer.")
        execution = ExecutionConfig() if execution is None else execution
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._ct = CTSimulator(
            geometry, layout=layout, reconstruction=reconstruction, execution=replace(execution, output="torch"),
        )
        if geometry.unit not in ("mm", "cm"):
            raise ValueError("SpectralCT requires CT geometry in millimeters or centimeters.")
        self._millimeters = 10.0 if geometry.unit == "cm" else 1.0
        self._execution = execution
        self._ray_chunk_size = int(ray_chunk_size)
        self._focal_samples = () if focal_spot is None else focal_spot._geometry_samples(geometry)
        panel = self._ct.projection_shape[1:]
        spacing = geometry.detector_spacing
        pitch = (spacing,) if len(panel) == 1 and spacing is not None else spacing
        pitch_mm = None if pitch is None else tuple(p * self._millimeters for p in pitch)
        spread = isinstance(detector, EnergyIntegratingDetector) and detector.spread is not None
        if pitch_mm is None and (scatter is not None or spread):
            raise ValueError("Panel scatter and detector spread require a common orthogonal detector pixel grid.")

        energy = _table("energy_kev", spectrum.energy_kev, 1)
        if energy[0] <= 0 or (energy[1:] <= energy[:-1]).any():
            raise ValueError("energy_kev must be positive and strictly increasing.")
        spectra = _table("photons", spectrum.photons, 2)
        attenuation = _table("attenuation_mm_inv", attenuation_mm_inv, 2)
        if spectra.shape[1] != energy.numel() or attenuation.shape[1] != energy.numel():
            raise ValueError("Each spectrum and material must have one value per energy bin.")
        if (spectra.sum(-1) <= 0).any():
            raise ValueError("Each exposure must contain incident photons.")
        bowties = []
        for layer in spectrum.filters:
            if isinstance(layer, BowtieFilter):
                if len(layer.attenuation_mm_inv) != energy.numel():
                    raise ValueError("Each bowtie filter must have one coefficient per energy bin.")
                bowties.append(layer)
                continue
            if not isinstance(layer, XRayFilter):
                raise TypeError("spectrum.filters must contain XRayFilter or BowtieFilter objects.")
            coefficient = _table("filter attenuation_mm_inv", layer.attenuation_mm_inv, 1)
            if coefficient.shape != energy.shape:
                raise ValueError("Each filter must have one coefficient per energy bin.")
            width = _scalar("thickness_mm", layer.thickness_mm, nonnegative=True)
            spectra.mul_(torch.exp(-coefficient * width))
        incident = _panel_spectra(spectrum.field, bowties, geometry, spectra, panel)

        redistributes = isinstance(scatter, (RedistributionScatter, AdaptiveScatter))
        self._scatter = None
        if scatter is not None:
            scatter_model = (
                _RedistributionBlur(scatter, panel, pitch_mm, energy.numel()) if redistributes
                else _ScatterBlur(scatter, panel, pitch_mm)
            )
            self._scatter = scatter_model.to(self.device)

        photon_rates = None
        efficiency = None
        self._pileup = None
        self._rate_readout = None
        self._detector_spread = None
        self._localized_fraction = 0.0
        if isinstance(detector, PhotonCountingDetector):
            if detector.rate_response is not None:
                if not isinstance(detector.rate_response, RateDependentResponse):
                    raise TypeError("rate_response must be a RateDependentResponse.")
                if detector.pileup is not None or detector.response is not None:
                    raise ValueError("RateDependentResponse replaces response and pileup.")
                model = _RateDependentReadout(energy, spectra, detector.rate_response)
                response = model._single_photon_response
                self._rate_readout = model.to(self.device)
            elif detector.pileup is not None:
                if not isinstance(detector.pileup, PulsePileup):
                    raise TypeError("pileup must be a PulsePileup.")
                if detector.response is not None:
                    raise ValueError("PulsePileup uses its own thresholds and efficiency instead of response.")
                pileup = _PileupReadout(energy, spectra, detector.pileup)
                response = pileup._single_photon_response
                self._pileup = pileup.to(self.device)
            else:
                response = torch.ones_like(energy[None, :]) if detector.response is None else _table(
                    "counting response", detector.response, (2, 3),
                )
            if response.ndim == 3 and response.shape[0] != spectra.shape[0]:
                raise ValueError("Exposure-dependent counting response must match the number of exposures.")
            if response.shape[-1] != energy.numel() or (response.sum(-2) > 1 + 1e-6).any():
                raise ValueError("Counting response must have E columns with probabilities summing to at most one.")
        else:
            efficiency = torch.ones_like(energy) if detector.efficiency is None else _table(
                "detector efficiency", detector.efficiency, 1,
            )
            if efficiency.shape != energy.shape or (efficiency > 1).any():
                raise ValueError("Detector efficiency must have one probability in [0,1] per energy bin.")
            photon_rates = (spectra * efficiency).to(self.device)
            response = (efficiency * energy)[None, :]
            if detector.spread is not None:
                if not isinstance(detector.spread, DetectorSpread):
                    raise TypeError("spread must be a DetectorSpread.")
                self._detector_spread = _DetectorSpread(detector.spread, panel, pitch_mm).to(
                    device=self.device, dtype=torch.float32,
                )
            self._localized_fraction = _scalar("localized_fraction", detector.localized_fraction, nonnegative=True)
            if self._localized_fraction > 1 or (self._localized_fraction and self._detector_spread is None):
                raise ValueError("localized_fraction must be in [0, 1] and a positive value requires spread.")

        weights = spectra[:, None, :] * response
        if not torch.isfinite(weights.sum(-1)).all():
            raise ValueError("The open-beam detector signal exceeds the float32 range.")
        self.dark_offset = _scalar("dark_offset", detector.dark_offset)
        self.read_noise_std = _scalar("read_noise_std", detector.read_noise_std, nonnegative=True)
        self.gain = torch.tensor(_scalar("gain", detector.gain), dtype=torch.float32, device="cpu").item()
        if self.gain <= 0:
            raise ValueError("gain must be representable as a positive float32 value.")
        self.register_buffer("energy_kev", energy.to(self.device))
        self.register_buffer("_attenuation", attenuation.to(self.device))
        self.register_buffer("_weights", weights.to(self.device))
        self.register_buffer("_photon_rates", photon_rates)
        self.register_buffer("_panel_spectra", incident.to(self.device) if incident is not None else None)
        self.register_buffer("_scatter_spectra", spectra.to(self.device) if redistributes and incident is None else None)
        self.register_buffer(
            "_scatter_response", response.expand(spectra.shape[0], -1, -1).contiguous().to(self.device)
            if (redistributes or incident is not None) and self._counting_readout is None else None,
        )
        self.register_buffer(
            "_scatter_efficiency", efficiency.to(self.device)
            if (redistributes or incident is not None) and efficiency is not None else None,
        )
        if (incident is not None or self.gain != 1 or self.dark_offset != 0) and not torch.isfinite(self._air_scan()).all():
            raise ValueError("The open-beam detector readout exceeds the float32 range after gain and dark offset.")

    @property
    def device(self) -> torch.device:
        return self._ct.device

    @property
    def layout(self) -> TensorLayout:
        return self._ct.layout

    @property
    def measurement_layout(self) -> str:
        return "BSK" + self._ct.projection_layout[2:]

    @property
    def measurement_shape(self) -> tuple[int, ...]:
        """Shape of a measurement excluding the batch dimension."""
        return (*self._weights.shape[:2], *self._ct.projection_shape)

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @property
    def _counting_readout(self):
        return self._rate_readout if self._rate_readout is not None else self._pileup

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        # A surrounding network may call half() on every child. Detector
        # weights can exceed the range of FP16 before the first projection.
        calibration = [(self, self._buffers.copy())]
        if recurse:
            for model in (self._scatter, self._counting_readout, self._detector_spread):
                if model is not None:
                    calibration.append((model, model._buffers.copy()))
        super()._apply(fn, recurse=recurse)
        for module, buffers in calibration:
            for name, source in buffers.items():
                target = module._buffers[name]
                if source is not None and target.dtype != source.dtype:
                    module._buffers[name] = source.to(device=target.device)
        return self

    def _input(self, data: TensorType, *, dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.device]:
        tensor = as_tensor(data)
        if tensor.is_complex():
            raise TypeError("CT material fractions and detector signals must be real.")
        destination = tensor.device if isinstance(data, torch.Tensor) else self.device
        return prepare_tensor(tensor, self._execution, device=self.device, dtype=dtype), destination

    def _readout(
        self, fraction: torch.Tensor, mixing: torch.Tensor, sample: bool, count_generator, read_noise_generator,
    ) -> torch.Tensor:
        readout = self._counting_readout
        if readout is not None:
            signal = readout.sample(fraction, count_generator) if sample else readout.means(fraction)
            signal = signal.flatten(-2)
        elif sample and self._photon_rates is not None:
            # Photons deposit their energy after sampling. The resulting signal
            # is compound Poisson, with variance sum(E**2 * rate).
            rates = fraction.unsqueeze(-2) * self._photon_rates
            signal = self._sample_deposited_energy(rates, count_generator)
        else:
            signal = fraction @ mixing
            if sample:
                signal = torch.poisson(signal, generator=count_generator)
        return self._electronic_readout(signal, sample, read_noise_generator)

    def _electronic_readout(self, signal, sample, generator):
        if not (sample and self._localized_fraction):
            signal = self._spread_flat_panels(signal)
        if self.gain != 1:
            signal = signal * self.gain
        if sample and self.read_noise_std:
            noise = torch.randn(signal.shape, dtype=signal.dtype, device=signal.device, generator=generator)
            signal = signal + self.read_noise_std * noise
        return signal + self.dark_offset

    def _sample_deposited_energy(self, rates, generator):
        fraction = self._localized_fraction
        if fraction == 0:
            return torch.poisson(rates, generator=generator) @ self.energy_kev
        # Poisson thinning and superposition give one independent rate per
        # destination cell and energy for the randomly localized events.
        flattened = rates.flatten(1, -3).flatten(-2)
        localized = self._spread_flat_panels(flattened).reshape_as(rates).clamp_min(0)
        signal = torch.poisson(localized * fraction, generator=generator) @ self.energy_kev
        if fraction < 1:
            deposited = torch.poisson(rates * (1 - fraction), generator=generator) @ self.energy_kev
            shared = self._spread_flat_panels(deposited.flatten(1, -2)).reshape_as(signal)
            signal = signal + shared
        return signal

    def _spread_flat_panels(self, signal):
        if self._detector_spread is None:
            return signal
        batch, rays, channels = signal.shape
        panel = self._ct.projection_shape[1:]
        views = rays // math.prod(panel)
        shaped = signal.transpose(1, 2).reshape(batch, channels, views, *panel)
        return self._detector_spread(shaped).flatten(2).transpose(1, 2)

    def _absolute_photon_signal(self, photons, sample, generator):
        readout = self._counting_readout
        if isinstance(self._scatter, _RedistributionBlur) and self._scatter.has_footprints and (sample or readout is not None):
            # FFT convolution is linear, with possible signed roundoff in empty bins.
            photons = photons.clamp_min(0)
        if readout is not None:
            signal = readout.photon_sample(photons, generator) if sample else readout.photon_means(photons)
        elif sample and self._scatter_efficiency is not None:
            return self._sample_deposited_energy(photons * self._scatter_efficiency, generator)
        else:
            signal = torch.einsum("...se,ske->...sk", photons, self._scatter_response)
            if sample:
                signal = torch.poisson(signal, generator=generator)
        return signal.flatten(-2)

    def _scatter_photon_readout(self, shaped, incident, sample, count_generator, read_noise_generator, scatter_only):
        # Store scattered photons independently of source spectra. A bin may
        # receive down-scattered photons despite having no primary photons.
        scattered = self._scatter(shaped, incident).flatten(1, -3)
        if scatter_only and self._counting_readout is None:
            return self._absolute_photon_signal(scattered, False, None)
        primary = (shaped.unsqueeze(-2) * incident).flatten(1, -3)
        signal = self._absolute_photon_signal(primary + scattered, sample, count_generator)
        if scatter_only:
            return signal - self._absolute_photon_signal(primary, False, None)
        return self._electronic_readout(signal, sample, read_noise_generator)

    def _field_readout(self, transmission, ray_start, sample, count_generator, read_noise_generator, panel_weights):
        spectra = self._panel_spectra.flatten(0, -3)
        count = transmission.shape[-2]
        if panel_weights is not None:
            shaped = transmission.unflatten(-2, (-1, spectra.shape[0]))
            signal = torch.einsum("...de,dce->...dc", shaped, panel_weights).flatten(1, 2)
            if sample:
                signal = torch.poisson(signal, generator=count_generator)
        elif count > spectra.shape[0]:
            shaped = transmission.unflatten(-2, (-1, spectra.shape[0]))
            signal = self._absolute_photon_signal(shaped.unsqueeze(-2) * spectra, sample, count_generator)
            signal = signal.flatten(1, 2)
        else:
            offset = ray_start % spectra.shape[0]
            incident = spectra[offset:offset + count]
            signal = self._absolute_photon_signal(transmission.unsqueeze(-2) * incident, sample, count_generator)
        return self._electronic_readout(signal, sample, read_noise_generator)

    def _focal_transmissions(self, scene, attenuation, rays_per_view, chunk):
        projector = self._ct.projector
        cosine, sine = projector._angle_tensors()
        views_per_chunk = max(1, chunk // rays_per_view)
        for start in range(0, cosine.numel(), views_per_chunk):
            view_slice = slice(start, start + views_per_chunk)
            angles = (cosine[view_slice], sine[view_slice])
            average = None
            for u, v, radial, weight in self._focal_samples:
                paths = _project_focal_view_chunk(projector, scene, angles, u, v, radial).flatten(2)
                # A detector integrates photon survival probabilities across the
                # focal spot. Averaging path lengths here would bias thick rays.
                component = _transmission(paths.mT.to(attenuation.dtype), attenuation) * weight
                average = component if average is None else average + component
            yield average

    def _scan(self, image: TensorType, *, sample: bool, generator=None, scatter_only: bool = False) -> TensorType:
        scene, destination = self._input(image, dtype=torch.float32)
        scene = self._prepare_scene(scene)
        signal = self._scan_tensor(scene, sample=sample, generator=generator, scatter_only=scatter_only)
        return restore_tensor(signal, self._execution, device=destination)

    def _prepare_scene(self, scene):
        shape = (self._attenuation.shape[0], *self._ct.image_shape)
        if scene.layout != torch.strided or scene.is_nested or scene.is_quantized:
            raise TypeError("Material images must be dense strided tensors.")
        if scene.ndim != len(self.layout.value) or scene.shape[1:] != shape:
            raise ValueError(f"Material image in {self.layout.value} must have trailing shape {shape}.")
        return scene.resolve_neg().contiguous()

    def _scan_tensor(self, scene, *, sample=False, generator=None, scatter_only=False):
        paths = self._ct.projector._project_norm(scene).flatten(2) if not self._focal_samples else None
        count_generator = independent_count_generator(scene, generator) if sample and self.read_noise_std else generator
        # Disable AMP for attenuation exponents and measurements in photon/energy units.
        with torch.autocast(device_type=self.device.type, enabled=False):
            attenuation = self._attenuation * self._millimeters
            mixing = self._weights.flatten(0, 1).T.contiguous()
            chunk = self._ray_chunk_size
            panel = self._ct.projection_shape[1:]
            rays_per_view = math.prod(panel)
            if self._scatter is not None or self._detector_spread is not None:
                chunk = max(1, chunk // rays_per_view) * rays_per_view
            elif self._panel_spectra is not None and chunk >= rays_per_view:
                chunk = chunk // rays_per_view * rays_per_view
            panel_weights = None
            if (
                self._panel_spectra is not None and self._scatter is None and self._counting_readout is None
                and (not sample or self._scatter_efficiency is None)
                and min(self._ct.projection_shape[0], chunk // rays_per_view) >= self.measurement_shape[1]
            ):
                # For multi-view blocks, reuse the weighted spectra and avoid
                # building photons for each view. The number of windows bounds
                # this table to at most the size of one photon block.
                spectra = self._panel_spectra.flatten(0, -3)
                panel_weights = (spectra.unsqueeze(-2) * self._scatter_response).flatten(1, 2)
            if paths is None:
                transmissions = self._focal_transmissions(scene, attenuation, rays_per_view, chunk)
            else:
                if self._panel_spectra is not None and chunk < rays_per_view:
                    # Keep small blocks inside one view so backward can reuse
                    # slices of the fixed field instead of gathered copies.
                    path_blocks = (
                        block for view in paths.split(rays_per_view, dim=-1) for block in view.split(chunk, dim=-1)
                    )
                else:
                    path_blocks = paths.split(chunk, dim=-1)
                transmissions = (
                    _transmission(block.mT.to(attenuation.dtype), attenuation)
                    for block in path_blocks
                )
            blocks = []
            ray_start = 0
            for transmittance in transmissions:
                if self._scatter is not None:
                    views = transmittance.shape[-2] // rays_per_view
                    shaped = transmittance.reshape(scene.shape[0], views, *panel, attenuation.shape[-1])
                    incident = self._panel_spectra if self._panel_spectra is not None else self._scatter_spectra
                    if incident is not None:
                        signal = self._scatter_photon_readout(
                            shaped, incident, sample, count_generator, generator, scatter_only,
                        )
                        blocks.append(self._spread_flat_panels(signal) if scatter_only else signal)
                        continue
                    scatter = self._scatter(shaped).flatten(1, -2)
                    if scatter_only:
                        readout = self._counting_readout
                        if readout is None:
                            blocks.append(self._spread_flat_panels(scatter @ mixing))
                        else:
                            total = readout.means(transmittance + scatter)
                            primary = readout.means(transmittance)
                            blocks.append((total - primary).flatten(-2))
                        continue
                    transmittance = transmittance + scatter
                if self._panel_spectra is None:
                    blocks.append(self._readout(transmittance, mixing, sample, count_generator, generator))
                else:
                    blocks.append(self._field_readout(
                        transmittance, ray_start, sample, count_generator, generator, panel_weights,
                    ))
                    ray_start += transmittance.shape[-2]
            signal = torch.cat(blocks, dim=1).transpose(1, 2)
            if scatter_only and self.gain != 1:
                signal = signal * self.gain
        return signal.reshape(scene.shape[0], *self.measurement_shape)

    def simulate(self, image: TensorType) -> TensorType:
        """Return expected detector signal for nonnegative material fractions."""
        return self._scan(image, sample=False)

    def scatter_signal(self, image: TensorType) -> TensorType:
        """Return the change in detector signal when scatter is included."""
        if self._scatter is None:
            raise ValueError("Configure a scatter model to compute its detector contribution.")
        return self._scan(image, sample=False, scatter_only=True)

    @torch.no_grad()
    def sample(self, image: TensorType, *, generator: torch.Generator | None = None) -> TensorType:
        """Draw a stochastic detector readout, including the configured read noise."""
        return self._scan(image, sample=True, generator=generator)

    def _open_beam(self) -> torch.Tensor:
        if self._panel_spectra is not None:
            spectra = self._panel_spectra
            with torch.autocast(device_type=self.device.type, enabled=False):
                signal = torch.cat([
                    self._absolute_photon_signal(block, False, None)
                    for block in spectra.flatten(0, -3).split(self._ray_chunk_size)
                ])
            open_beam = signal.T.reshape(1, *self.measurement_shape[:2], 1, *spectra.shape[:-2])
        else:
            readout = self._counting_readout
            if readout is None:
                signal = self._weights.sum(-1)
            else:
                with torch.autocast(device_type=self.device.type, enabled=False):
                    signal = readout.means(torch.ones_like(self.energy_kev))
            open_beam = signal.reshape(1, *signal.shape, *((1,) * len(self._ct.projection_shape)))
        if self._detector_spread is not None:
            panel = self._ct.projection_shape[1:]
            with torch.autocast(device_type=self.device.type, enabled=False):
                open_beam = self._detector_spread(open_beam.expand(*open_beam.shape[:4], *panel))
        return open_beam

    def _air_scan(self) -> torch.Tensor:
        signal = self._open_beam()
        if self.gain != 1:
            signal = signal * self.gain
        return signal + self.dark_offset

    def air_scan(self) -> TensorType:
        """Return the expected open-beam signal, broadcastable over rays and batches."""
        return restore_tensor(self._air_scan(), self._execution, device=self.device)

    def _primary_signal(self, data: torch.Tensor, scatter: TensorType | None) -> torch.Tensor:
        if data.shape[1:] != self.measurement_shape:
            raise ValueError(f"Expected {self.measurement_layout} with trailing shape {self.measurement_shape}.")
        if scatter is None:
            return data
        estimate, _ = self._input(scatter)
        try:
            shape = torch.broadcast_shapes(estimate.shape, data.shape)
        except RuntimeError as exc:
            raise ValueError("Scatter estimate must broadcast to the measurement shape.") from exc
        if shape != data.shape:
            raise ValueError("Scatter estimate must broadcast to the measurement shape without adding axes.")
        return data - estimate

    def _calibration_fields(self, calibration):
        if calibration is None:
            return self._air_scan(), self.dark_offset
        if not isinstance(calibration, FlatFieldCalibration):
            raise TypeError("calibration must be a FlatFieldCalibration.")
        return tuple(
            value if isinstance(value, Real) else self._input(value)[0]
            for value in (calibration.flat, calibration.dark)
        )

    def _reference_signal(self, data, scatter, calibration):
        primary = self._primary_signal(data, scatter)
        if calibration is None:
            corrected = primary - self.dark_offset
            return corrected / self.gain if self.gain != 1 else corrected
        flat, dark = self._calibration_fields(calibration)
        return _normalized_intensity(primary, flat=flat, dark=dark) * self._open_beam()

    def _line_integrals(self, data: torch.Tensor, scatter, calibration, *, minimum_transmission=1e-6) -> torch.Tensor:
        primary = self._primary_signal(data, scatter)
        flat, dark = self._calibration_fields(calibration)
        return intensity_to_line_integrals(primary, flat=flat, dark=dark, minimum_transmission=minimum_transmission)

    def line_integrals(
        self, measurements: TensorType, *, scatter: TensorType | None = None,
        calibration: FlatFieldCalibration | None = None,
    ) -> TensorType:
        """Subtract optional scatter and apply open-beam and dark calibration."""
        data, destination = self._input(measurements)
        return restore_tensor(self._line_integrals(data, scatter, calibration), self._execution, device=destination)

    def _panel_equivalent_paths(self, signal, transmission, maximum):
        spectra = self._panel_spectra.flatten(0, -3)
        batches, exposures, channels, views = signal.shape[:4]
        # Reuse each pixel's lookup table across all views and batches.
        values = -signal.reshape(batches, exposures * channels, views, spectra.shape[0]).permute(3, 1, 0, 2)
        values = values.to(transmission.dtype).flatten(-2)
        table_size = transmission.shape[0]
        pixels_per_chunk = max(1, self._ray_chunk_size // table_size)
        nonlinear = self._counting_readout is not None
        paths = []
        for pixel_block, count_block in zip(spectra.split(pixels_per_chunk), values.split(pixels_per_chunk)):
            photons = transmission[:, None, None, :] * pixel_block
            table = -self._absolute_photon_signal(photons, False, None).permute(1, 2, 0)
            paths.append(_invert_material_table(table, count_block, maximum, nonlinear=nonlinear))
        paths = torch.cat(paths).unflatten(-1, (batches, views)).permute(2, 1, 3, 0)
        return paths.reshape_as(signal)

    def material_equivalent_paths(
        self,
        measurements: TensorType,
        *,
        material_index: int,
        max_path_mm: float,
        table_size: int = 1025,
        scatter: TensorType | None = None,
        calibration: FlatFieldCalibration | None = None,
    ) -> TensorType:
        """Linearize each channel using the known response of one basis material.

        The returned lengths are in mm. Signal outside the calibration range
        saturates at zero or max_path_mm. The within-range interpolation is
        differentiable with respect to the detector signal.
        """
        if self._detector_spread is not None:
            raise ValueError("Single-ray calibration requires a detector without spatial spread.")
        if (
            isinstance(material_index, bool) or not isinstance(material_index, Integral)
            or not 0 <= material_index < self._attenuation.shape[0]
        ):
            raise ValueError("material_index must select a row in the material table.")
        maximum = _scalar("max_path_mm", max_path_mm)
        if maximum <= 0 or isinstance(table_size, bool) or not isinstance(table_size, Integral) or table_size < 2:
            raise ValueError("max_path_mm must be positive and table_size must be at least two.")
        data, destination = self._input(measurements)
        signal = self._reference_signal(data, scatter, calibration)
        with torch.autocast(device_type=self.device.type, enabled=False):
            lengths = torch.linspace(0, maximum, table_size, device=self.device, dtype=self._weights.dtype)
            transmission = torch.exp(-lengths[:, None] * self._attenuation[material_index])
            if self._panel_spectra is not None:
                paths = self._panel_equivalent_paths(signal, transmission, maximum)
                return restore_tensor(paths, self._execution, device=destination)
            readout = self._counting_readout
            if readout is None:
                table = -(transmission @ self._weights.flatten(0, 1).T).T
            else:
                table = -readout.means(transmission).flatten(-2).T
            values = (-signal).to(table.dtype).flatten(1, 2).transpose(0, 1)
            values = values.reshape(table.shape[0], -1)
            equivalent = _invert_material_table(table, values, maximum, nonlinear=readout is not None)
        equivalent = equivalent.reshape(table.shape[0], data.shape[0], *data.shape[3:]).transpose(0, 1)
        return restore_tensor(equivalent.reshape(data.shape), self._execution, device=destination)

    def _reconstruct_tensor(self, data, *, scatter=None, calibration=None, minimum_transmission=1e-6):
        corrected = self._line_integrals(data, scatter, calibration, minimum_transmission=minimum_transmission)
        return self._ct.reconstruct(corrected.flatten(1, 2)).unflatten(1, self._weights.shape[:2])

    def reconstruct(
        self, measurements: TensorType, *, scatter: TensorType | None = None,
        calibration: FlatFieldCalibration | None = None,
    ) -> TensorType:
        """Reconstruct an apparent attenuation image for each exposure and readout bin."""
        data, destination = self._input(measurements)
        image = self._reconstruct_tensor(data, scatter=scatter, calibration=calibration)
        return restore_tensor(image, self._execution, device=destination)

    def _count_material_paths(self, data, scatter, calibration, covariance, iterations):
        readout = self._counting_readout
        dtype = data.dtype if data.dtype == torch.float64 and readout is None else self._weights.dtype
        primary = self._primary_signal(data, scatter).to(dtype=dtype)
        if calibration is None:
            raw = primary - self.dark_offset
            scale = primary.new_tensor(self.gain)
        else:
            flat, dark = self._calibration_fields(calibration)
            reference, dark = _intensity_fields(primary, flat=flat, dark=dark)
            raw = primary - dark
            air = self._open_beam().to(dtype=dtype)
            scale = reference / torch.where(air > 0, air, 1.0)
        signal = raw.flatten(1, 2).movedim(1, -1)
        scale = scale.expand_as(raw).flatten(1, 2).movedim(1, -1)
        covariance = as_tensor(covariance).detach()
        channels = signal.shape[-1]
        shape = (*signal.shape[:-1], channels, channels)
        if (
            covariance.layout != torch.strided or covariance.is_nested or covariance.is_quantized
            or covariance.is_complex() or covariance.shape[-2:] != shape[-2:]
        ):
            raise ValueError("count_covariance must contain real matrices of shape (S*K, S*K).")
        covariance = covariance.to(device=data.device, dtype=dtype)
        try:
            covariance = torch.broadcast_to(covariance, shape)
        except RuntimeError as exc:
            raise ValueError("count_covariance must broadcast to (B, A, U[, V], S*K, S*K).") from exc
        return fit_count_covariance(
            signal, scale, covariance, self._attenuation.to(dtype=dtype), self._weights.flatten(0, 1).to(dtype=dtype),
            readout, self._panel_spectra,
            self._scatter_response.to(dtype=dtype) if self._scatter_response is not None else None,
            self._ray_chunk_size, iterations,
        )

    def _material_paths(self, data: torch.Tensor, scatter, calibration, iterations: int, covariance=None) -> torch.Tensor:
        if self._detector_spread is not None:
            raise ValueError("Raywise material decomposition requires a detector without spatial spread.")
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
            raise ValueError("Material decomposition iterations must be a positive integer.")
        if self._pileup is not None:
            self._pileup.validate_material_inverse(self._panel_spectra)
        with torch.autocast(device_type=self.device.type, enabled=False):
            if covariance is not None:
                return self._count_material_paths(data, scatter, calibration, covariance, int(iterations))
            reference = self._reference_signal(data, scatter, calibration)
            readout = self._counting_readout
            signal = reference.to(self._weights.dtype).flatten(3).flatten(1, 2)
            if self._panel_spectra is not None:
                paths = self._fit_panel_paths(signal, int(iterations), readout)
            elif readout is None:
                paths = fit_material_paths(
                    signal, self._attenuation, self._weights.flatten(0, 1), self._ray_chunk_size, int(iterations),
                )
            else:
                paths = fit_nonlinear_material_paths(
                    signal, self._attenuation, readout, self._ray_chunk_size, int(iterations),
                )
        return paths.reshape(data.shape[0], self._attenuation.shape[0], *self._ct.projection_shape)

    def _fit_panel_paths(self, signal, iterations, readout):
        spectra = self._panel_spectra.flatten(0, -3)
        signal = signal.unflatten(-1, (-1, spectra.shape[0]))
        pixels_per_chunk = self._ray_chunk_size
        paths = []
        for incident, block in zip(spectra.split(pixels_per_chunk), signal.split(pixels_per_chunk, dim=-1)):
            views_per_chunk = max(1, self._ray_chunk_size // incident.shape[0])
            if readout is None:
                weights = (incident.unsqueeze(-2) * self._scatter_response).flatten(1, 2)
                paths.append(fit_panel_material_paths(block, self._attenuation, weights, views_per_chunk, iterations))
            else:
                paths.append(fit_nonlinear_material_paths(
                    block, self._attenuation, readout, views_per_chunk, iterations,
                    incident_spectrum=incident,
                ))
        return torch.cat(paths, dim=-1).flatten(-2)

    def decompose_material_paths(
        self, measurements: TensorType, *, iterations: int = 12, scatter: TensorType | None = None,
        calibration: FlatFieldCalibration | None = None,
        count_covariance: TensorType | None = None,
    ) -> TensorType:
        """Estimate nonnegative material path lengths (mm) from spectral readouts.

        With count_covariance, minimize raw-readout Mahalanobis residuals.
        Positive-definite (S*K, S*K) matrices may be shared or broadcast over
        (B, A, U[, V]). The channel order is exposure first, then detector bin.
        The covariance is fixed and includes the acquisition's noise before
        dark/flat and scatter correction, in squared detector readout units.
        """
        data, destination = self._input(measurements)
        paths = self._material_paths(data, scatter, calibration, iterations, count_covariance)
        return restore_tensor(paths, self._execution, device=destination)

    def reconstruct_materials(
        self, measurements: TensorType, *, iterations: int = 12, scatter: TensorType | None = None,
        calibration: FlatFieldCalibration | None = None,
        count_covariance: TensorType | None = None,
    ) -> TensorType:
        """Decompose spectral readouts per ray, then reconstruct each material map."""
        data, destination = self._input(measurements)
        paths = self._material_paths(data, scatter, calibration, iterations, count_covariance) / self._millimeters
        return restore_tensor(self._ct.reconstruct(paths), self._execution, device=destination)

    @torch.inference_mode(False)
    @torch.no_grad()
    def reconstruct_materials_joint(
        self,
        measurements: TensorType,
        *,
        initial: TensorType | None = None,
        calibration: FlatFieldCalibration | None = None,
        weights: TensorType | None = None,
        smoothness: float = 0.0,
        iterations: int = 40,
    ) -> TensorType:
        """Fit nonnegative material images against the full detector model.

        The loss is half the mean squared residual in flat/dark-normalized
        readout units. Optional nonnegative weights broadcast to the raw
        measurements. Zero weights exclude measurements. Smoothness is a
        quadratic penalty on neighboring material fractions per millimeter.
        All configured physical effects participate in the mean prediction.
        The optimizer uses gradients internally and returns a detached image.
        """
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
            raise ValueError("Joint reconstruction iterations must be a positive integer.")
        smoothness = _scalar("smoothness", smoothness, nonnegative=True)
        data, destination = self._input(measurements, dtype=torch.float32)
        if data.layout != torch.strided or data.is_nested or data.is_quantized:
            raise TypeError("Detector measurements must be dense strided tensors.")
        if data.ndim != len(self.measurement_layout) or data.shape[1:] != self.measurement_shape or not data.shape[0]:
            raise ValueError(f"Expected a nonempty {self.measurement_layout} with trailing shape {self.measurement_shape}.")

        active = None
        root_weight = None
        if weights is not None:
            weight, _ = self._input(weights, dtype=torch.float32)
            if weight.layout != torch.strided or weight.is_nested or weight.is_quantized:
                raise TypeError("Joint reconstruction weights must be dense strided arrays.")
            try:
                shape = torch.broadcast_shapes(weight.shape, data.shape)
            except RuntimeError as exc:
                raise ValueError("Joint reconstruction weights must broadcast to the measurement shape.") from exc
            if shape != data.shape:
                raise ValueError("Joint reconstruction weights must broadcast without adding measurement axes.")
            active = weight > 0
            if not bool((torch.isfinite(weight) & (weight >= 0)).all()) or not bool(active.any()):
                raise ValueError("Weights must be finite and nonnegative with at least one positive value.")
            root_weight = weight.sqrt()

        valid_data = torch.isfinite(data)
        if not bool((valid_data if active is None else valid_data | ~active).all()):
            raise ValueError("Joint reconstruction measurements must be finite on fitted rays.")
        flat, dark = self._calibration_fields(calibration)
        calibrated = _normalized_intensity(data, flat=flat, dark=dark, active=active)
        open_beam = self._open_beam() * self.gain
        valid_beam = torch.isfinite(open_beam) & (open_beam > 0)
        if not bool(valid_beam.all()):
            if active is None or not bool((valid_beam | ~active).all()):
                raise ValueError("Joint reconstruction requires positive modeled open-beam signal on fitted rays.")
            open_beam = torch.where(valid_beam, open_beam, 1.0)

        image_shape = (data.shape[0], self._attenuation.shape[0], *self._ct.image_shape)
        if initial is None:
            seed = data.new_zeros(image_shape)
        else:
            seed = self._prepare_scene(self._input(initial, dtype=torch.float32)[0])
            if seed.shape != image_shape or not bool((torch.isfinite(seed) & (seed >= 0)).all()):
                raise ValueError("Initial material images must match the batch size and be finite and nonnegative.")
            if seed.is_inference():
                seed = seed.clone()
        geometry = self._ct.geometry
        if len(self._ct.image_shape) == 2:
            spacing = (geometry.pixel_size,) * 2
        else:
            spacing = geometry.voxel_size
        axes = tuple((axis, pitch * self._millimeters)
                     for axis, pitch in enumerate(spacing, start=2) if image_shape[axis] > 1)

        def objective(image):
            residual = (self._scan_tensor(image) - self.dark_offset) / open_beam - calibrated
            if root_weight is not None:
                residual = residual * root_weight
            loss = 0.5 * residual.square().mean()
            if smoothness and axes:
                penalty = sum((image.diff(dim=axis) / pitch).square().mean() for axis, pitch in axes)
                loss = loss + 0.5 * smoothness * penalty
            return loss

        fitted = fit_nonnegative_image(objective, seed, int(iterations))
        return restore_tensor(fitted, self._execution, device=destination)
