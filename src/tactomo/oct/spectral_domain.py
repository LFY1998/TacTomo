"""Complex sample fields and calibrated spectral interferograms for SD-OCT."""

from __future__ import annotations

import math
from dataclasses import replace
from numbers import Complex
from typing import Literal, NamedTuple, Sequence

import numpy as np
import torch

from ..core import ExecutionConfig, TensorLinearSystem, TensorType
from ..core.tensors import as_tensor, prepare_tensor, restore_tensor
from .geometry import OCTCalibration, SpectralGeometry, _spectral_vector


def _dense_tensor(value, name):
    tensor = as_tensor(value)
    if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized:
        raise TypeError(f"{name} must be a dense, unquantized array.")
    return tensor


def _spectral_field(values, spectral_size, name, *, device):
    if isinstance(values, Complex):
        field = torch.full((spectral_size,), complex(values), dtype=torch.complex128, device=device)
    else:
        field = _dense_tensor(values, name).detach().to(device=device, dtype=torch.complex128)
        if field.ndim == 0:
            field = field.expand(spectral_size)
        elif tuple(field.shape) != (spectral_size,):
            raise ValueError(f"{name} must be a scalar or have shape ({spectral_size},).")
        field = field.clone()
    if not bool(torch.isfinite(field.to(torch.complex64)).all()):
        raise ValueError(f"{name} values must be finite and representable in complex64.")
    return field


def _power(field):
    return field.real.square() + field.imag.square()


def _amplitude_spectrum(values, spectral_size, name, *, device):
    field = _spectral_field(values, spectral_size, name, device=device)
    if not bool(((field.imag == 0) & (field.real >= 0)).all()):
        raise ValueError(f"{name} must contain real, nonnegative amplitudes.")
    return field.real


def _matched_bins(geometry, reference, transfer):
    """Find distinct, resolvable Fourier bins on a uniform detector grid."""
    count = geometry.n_wavenumbers
    # Small operators fit in a dense table and avoid the FFT setup overhead.
    if count * geometry.n_depths < 65536 or 2 * geometry.n_depths >= count:
        return None
    k = np.asarray(geometry.wavenumbers)
    depths = np.asarray(geometry.depths)
    dk = (k[-1] - k[0]) / (count - 1)
    phase_step = 2 * geometry.refractive_index * dk * depths
    bins = np.rint(phase_step * (count / math.tau))
    if np.any(bins == 0) or np.any(2 * np.abs(bins) >= count) or np.any(np.diff(bins) == 0):
        return None
    # Bound the phase error over the full band, including detector jitter.
    residual = np.max(np.abs(phase_step - bins * (math.tau / count))) * (count - 1)
    jitter = np.max(np.abs(k - (k[0] + dk * np.arange(count))))
    if residual + 2 * geometry.refractive_index * depths[-1] * jitter > 1e-10:
        return None
    flat = (transfer == transfer[0]).all() & (reference == reference[0]).all()
    if not bool(flat & (transfer[0] != 0) & (reference[0] != 0)):
        return None
    return torch.as_tensor(bins.astype(np.int64) % count, device=transfer.device)


class _InterferogramPlan(NamedTuple):
    basis: torch.Tensor
    reference: torch.Tensor
    versions: tuple[int | None, int | None]
    factors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    resolved_precisions: tuple[bool, bool]
    stream: torch.cuda.Stream | None
    ready: torch.cuda.Event | None


class SpectralDomainOCT(TensorLinearSystem):
    """Single-scattering spectral-domain OCT with independent lateral samples.

    The linear operator predicts the complex sample spectrum. Interferogram
    intensity also includes the fixed reference and the sample power term.
    The optional sample_transfer represents fixed wavelength-dependent field
    gain and phase in the sample arm. An explicit background is the zero-sample
    detector readout, including reference power and electronic offset.
    """

    supports_cuda_graph = True
    is_complex = True

    @torch.inference_mode(False)
    def __init__(
        self,
        geometry: SpectralGeometry,
        *,
        layout: Literal["Z", "XZ", "BXZ"] = "XZ",
        reference: complex | TensorType = 1.0,
        sample_transfer: complex | TensorType = 1.0,
        background: float | Sequence[float] | TensorType | None = None,
        execution: ExecutionConfig | None = None,
    ):
        super().__init__()
        if not isinstance(geometry, SpectralGeometry):
            raise TypeError("geometry must be a SpectralGeometry.")
        if not isinstance(layout, str) or layout not in ("Z", "XZ", "BXZ"):
            raise ValueError("SpectralDomainOCT layout must be 'Z', 'XZ', or 'BXZ'.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._geometry, self._layout, self._execution = geometry, layout, execution
        device = execution.resolve_device()
        self.register_buffer("_placement", torch.empty(0, device=device, dtype=torch.bool), persistent=False)
        wavenumbers = torch.tensor(geometry.wavenumbers, dtype=torch.float64, device=device)
        depths = torch.tensor(geometry.depths, dtype=torch.float64, device=device)
        reference = _spectral_field(reference, geometry.n_wavenumbers, "Reference field", device=device)
        transfer = _spectral_field(sample_transfer, geometry.n_wavenumbers, "Sample transfer", device=device)
        self._bins = _matched_bins(geometry, reference, transfer)
        round_trip = 2 * geometry.refractive_index * wavenumbers
        if self._bins is None:
            basis = torch.polar(wavenumbers.new_ones(()), round_trip[:, None] * depths)
            basis.mul_(transfer[:, None])
        else:
            # On a matched Fourier grid only the phase at the first detector
            # sample remains after factoring out the inverse FFT.
            basis = torch.polar(wavenumbers.new_ones(()), round_trip[0] * depths)
            basis.mul_(transfer[0])
        # Preserve complex constants when the surrounding module moves devices
        # or requests an unrelated real parameter dtype.
        self._basis = basis.to(torch.complex64), basis
        self._reference = reference.to(torch.complex64), reference
        self._background = None
        if background is not None:
            values = _spectral_vector("background", background, geometry.n_wavenumbers)
            background64 = torch.tensor(values, dtype=torch.float64, device=device)
            background32 = background64.float()
            if not bool(torch.isfinite(background32).all()):
                raise ValueError("background must be representable in float32.")
            self._background = background32, background64
        self._cached_interferogram = None

    @classmethod
    @torch.inference_mode(False)
    def from_calibration(
        cls,
        calibration: OCTCalibration,
        depths: Sequence[float] | TensorType,
        *,
        layout: Literal["Z", "XZ", "BXZ"] = "XZ",
        reference_amplitude: float | TensorType = 1.0,
        sample_amplitude: float | TensorType = 1.0,
        execution: ExecutionConfig | None = None,
    ) -> SpectralDomainOCT:
        """Use the detector order, zero-sample background and phase of a calibrated scanner.

        Depths are in mm. Arm amplitudes are real and nonnegative in the
        calibration's pixel order. They set the signal scale independently of
        the measured background, which can include an electronic offset.
        """
        if not isinstance(calibration, OCTCalibration):
            raise TypeError("calibration must be an OCTCalibration.")
        geometry = SpectralGeometry(calibration.wavenumbers, depths, refractive_index=calibration.refractive_index)
        execution = ExecutionConfig() if execution is None else execution
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")
        device = execution.resolve_device()
        count = geometry.n_wavenumbers
        reference = _amplitude_spectrum(reference_amplitude, count, "Reference amplitude", device=device)
        transfer = _amplitude_spectrum(sample_amplitude, count, "Sample amplitude", device=device)
        phase = calibration.dispersion_phase_rad
        if phase is not None:
            transfer = torch.polar(transfer, transfer.new_tensor(phase))
        return cls(
            geometry,
            layout=layout,
            reference=reference,
            sample_transfer=transfer,
            background=calibration.background,
            execution=execution,
        )

    @property
    def geometry(self) -> SpectralGeometry:
        return self._geometry

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def measurement_layout(self) -> str:
        return self.layout[:-1] + "K"

    @property
    def image_shape(self) -> tuple[int]:
        return (self.geometry.n_depths,)

    @property
    def measurement_shape(self) -> tuple[int]:
        return (self.geometry.n_wavenumbers,)

    @property
    def device(self) -> torch.device:
        return self._placement.device

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._bins is not None:
            self._bins = self._bins.to(self.device)
        self._basis = tuple(value.to(self.device) for value in self._basis)
        self._reference = tuple(value.to(self.device) for value in self._reference)
        if self._background is not None:
            self._background = tuple(value.to(self.device) for value in self._background)
        self._cached_interferogram = None
        return self

    def __getstate__(self):
        state = super().__getstate__()
        state["_cached_interferogram"] = None
        return state

    @torch.inference_mode(False)
    @torch.no_grad()
    def _interferogram_plan(self):
        basis = self._basis[1]
        reference = self._reference[1]
        versions = tuple(None if tensor.is_inference() else tensor._version for tensor in (basis, reference))
        cached = self._cached_interferogram
        stream = torch.cuda.current_stream(reference.device) if reference.is_cuda else None
        if (
            cached is None or cached.basis is not basis or cached.reference is not reference
            or cached.versions != versions or None in versions
        ):
            weighted_basis = 2 * reference.conj()[:, None] * basis
            design = torch.cat((weighted_basis.real, -weighted_basis.imag), dim=1)
            left, singular, right = torch.linalg.svd(design, full_matrices=False)
            relative_cutoffs = singular.new_tensor([
                max(design.shape) * torch.finfo(dtype).eps for dtype in (torch.float32, torch.float64)
            ])
            # A real spectrum must resolve both reflectivity quadratures.
            resolved = tuple((singular[-1] > relative_cutoffs * singular[0]).tolist())
            background = _power(reference) if self._background is None else self._background[1]
            factors = (background, left, singular, right)
            ready = stream.record_event() if stream is not None else None
            cached = _InterferogramPlan(basis, reference, versions, factors, resolved, stream, ready)
            self._cached_interferogram = cached
        if stream is not None and stream != cached.stream:
            stream.wait_event(cached.ready)
            for tensor in cached.factors:
                tensor.record_stream(stream)
        return cached

    def _prepare(self, data, *, measured=False, intensity=False):
        tensor = _dense_tensor(data, "Interferogram" if intensity else "OCT data")
        spec = self.measurement_spec if measured else self.image_spec
        spec.validate_shape(tensor, name="Data")
        if intensity:
            if tensor.is_complex():
                raise TypeError("An interferogram must be real-valued.")
            valid = torch.isfinite(tensor)
            if self._background is None:
                valid = valid & (tensor >= 0)
            if not bool(valid.all()):
                requirement = "finite and nonnegative" if self._background is None else "finite"
                raise ValueError(f"An interferogram must be {requirement}.")
        original_device = tensor.device if isinstance(data, torch.Tensor) else self.device
        double_precision = tensor.dtype in (torch.float64, torch.complex128)
        dtype = torch.float64 if intensity else self.compute_dtype(tensor.dtype)
        tensor = prepare_tensor(tensor, self._execution, device=self.device, dtype=dtype)
        return tensor, original_device, int(double_precision)

    def _encode(self, scatterers, precision):
        basis = self._basis[precision]
        if self._bins is None:
            return scatterers @ basis.T
        packed = scatterers.new_zeros((*scatterers.shape[:-1], self.geometry.n_wavenumbers))
        if not scatterers.numel():
            return packed + scatterers.sum()
        packed.index_copy_(-1, self._bins, scatterers * basis)
        return torch.fft.ifft(packed, norm="forward")

    def _frequency_bins(self, measurements):
        if not measurements.numel():
            return measurements.index_select(-1, self._bins)
        if measurements.is_complex():
            return torch.fft.fft(measurements).index_select(-1, self._bins)
        spectrum = torch.fft.rfft(measurements)
        if self.geometry.wavenumbers[0] > self.geometry.wavenumbers[-1]:
            return spectrum.index_select(-1, self.geometry.n_wavenumbers - self._bins).conj()
        return spectrum.index_select(-1, self._bins)

    def _adjoint(self, measurements, precision):
        basis = self._basis[precision]
        if self._bins is None:
            return measurements @ basis.conj()
        return self._frequency_bins(measurements) * basis.conj()

    def simulate(self, reflectivity: TensorType) -> TensorType:
        """Encode the complex sample field at the calibrated wavenumbers."""
        scatterers, device, precision = self._prepare(reflectivity)
        spectrum = self._encode(scatterers, precision)
        return restore_tensor(spectrum, self._execution, device=device)

    def adjoint(self, spectrum: TensorType) -> TensorType:
        """Apply the Euclidean Hermitian adjoint of the complex field transform."""
        measurements, device, precision = self._prepare(spectrum, measured=True)
        image = self._adjoint(measurements, precision)
        return restore_tensor(image, self._execution, device=device)

    def reconstruct(self, spectrum: TensorType) -> TensorType:
        """Reconstruct a depth profile by the normalized matched filter."""
        measurements, device, precision = self._prepare(spectrum, measured=True)
        image = self._adjoint(measurements, precision) / self.geometry.n_wavenumbers
        return restore_tensor(image, self._execution, device=device)

    def interferogram(self, reflectivity: TensorType) -> TensorType:
        """Return the detector readout for interfering sample and reference fields."""
        scatterers, device, precision = self._prepare(reflectivity)
        field = self._encode(scatterers, precision)
        reference = self._reference[precision]
        if self._background is None:
            intensity = _power(field + reference)
        else:
            intensity = self._background[precision] + _power(field) + 2 * (reference.conj() * field).real
        return restore_tensor(intensity, self._execution, device=device)

    def reconstruct_interferogram(self, intensity: TensorType) -> TensorType:
        """Fit background-subtracted intensity in the weak-scattering approximation."""
        measured, device, precision = self._prepare(intensity, measured=True, intensity=True)
        depths = self.geometry.n_depths
        if self.geometry.n_wavenumbers < 2 * depths:
            raise ValueError("Interferogram reconstruction requires at least two wavenumbers per depth.")

        dtype = torch.complex128 if precision else torch.complex64
        if self._bins is not None:
            # Neither DC nor a reflected depth frequency overlaps a selected
            # bin. The real least-squares columns are orthogonal and equal norm.
            reference = self._reference[1]
            background = _power(reference) if self._background is None else self._background[1]
            gain = self.geometry.n_wavenumbers * reference[0].conj() * self._basis[1]
            image = self._frequency_bins(measured - background) / gain
            return restore_tensor(image.to(dtype), self._execution, device=device)

        plan = self._interferogram_plan()
        if not plan.resolved_precisions[precision]:
            raise ValueError("Interferogram geometry and reference must resolve both reflectivity quadratures.")
        background, left, singular, right = plan.factors
        centered = measured - background
        coefficients = ((centered @ left) / singular) @ right
        image = torch.complex(coefficients[..., :depths], coefficients[..., depths:])
        return restore_tensor(image.to(dtype), self._execution, device=device)
