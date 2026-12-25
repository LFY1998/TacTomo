"""Paired ordinary reconstructions for simulating CT metal artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import restore_tensor

from .preprocessing import FlatFieldCalibration
from .spectral import SpectralCT


@dataclass(frozen=True)
class MetalArtifactSimulation:
    """Readouts and reconstructed images for a paired spectral CT experiment.

    Readouts use detector units and the scanner's ``BSKAU`` or ``BSKAUV``
    layout. Reconstruction axes are ``BSKHW`` or ``BSKXYZ`` and values are
    apparent linear attenuation in the scanner's inverse spatial unit.
    ``metal_trace`` uses ``BAU`` or ``BAUV`` and identifies nominal rays that
    traverse at least one of the selected metal materials. Finite-source
    sub-rays, scatter, and detector spread can affect additional readings.
    """

    expected_readout: TensorType
    sampled_readout: TensorType
    reference_readout: TensorType
    noiseless_reconstruction: TensorType
    noisy_reconstruction: TensorType
    reference_reconstruction: TensorType
    metal_trace: TensorType


def _material_indices(values: int | Sequence[int], count: int) -> tuple[int, ...]:
    if isinstance(values, Integral):
        values = (values,)
    elif isinstance(values, Sequence):
        values = tuple(values)
    else:
        raise TypeError("metal_material_indices must be an integer or a sequence of integers.")
    if not values or any(isinstance(index, bool) or not isinstance(index, Integral) for index in values):
        raise ValueError("metal_material_indices must contain at least one integer material index.")
    indices = tuple(map(int, values))
    if any(not 0 <= index < count for index in indices) or len(set(indices)) != len(indices):
        raise ValueError("metal_material_indices must contain unique indices in the scanner's material table.")
    return indices


def _prepare_scene(scanner, value, name):
    tensor, destination = scanner._input(value, dtype=torch.float32)
    tensor = scanner._prepare_scene(tensor)
    if not bool((torch.isfinite(tensor) & (tensor >= 0)).all()):
        raise ValueError(f"{name} must contain finite, nonnegative material fractions.")
    return tensor, destination


def simulate_metal_artifacts(
    scanner: SpectralCT,
    scene: TensorType,
    *,
    metal_material_indices: int | Sequence[int],
    reference_scene: TensorType | None = None,
    replacement_material_index: int | None = None,
    generator: torch.Generator | None = None,
    minimum_transmission: float = 1e-6,
) -> MetalArtifactSimulation:
    """Generate paired metal-affected and metal-free acquisitions and images.

    Configure the scanner with the acquisition spectrum, detector physics,
    and reconstruction to simulate. ``scene`` uses the scanner's material
    layout and contains the metal. Supply a matching metal-free
    ``reference_scene`` or a ``replacement_material_index`` that receives
    the metal fractions voxel by voxel in the reference. The latter assumes
    one material fills the implant space.

    The noiseless metal acquisition isolates artifacts from the configured
    mean physics. The sampled readout adds the scanner's detector noise.
    The reference uses the same noiseless acquisition and reconstruction
    of the metal-free scene, so it can retain nonmetal artifacts. Set a
    generator on the scanner's compute device for repeatable sampling.
    ``minimum_transmission`` sets the transmission floor before the logarithm
    for all three reconstructions. The scanner's execution policy controls
    output format and gradients for noiseless outputs.
    """
    if not isinstance(scanner, SpectralCT):
        raise TypeError("scanner must be a SpectralCT.")
    if (reference_scene is None) == (replacement_material_index is None):
        raise ValueError("Supply exactly one of reference_scene or replacement_material_index.")

    metal_scene, destination = _prepare_scene(scanner, scene, "scene")
    count = metal_scene.shape[1]
    indices = _material_indices(metal_material_indices, count)
    channel_index = torch.tensor(indices, device=metal_scene.device, dtype=torch.long)
    metal_fraction = metal_scene.index_select(1, channel_index).sum(dim=1, keepdim=True)

    if reference_scene is None:
        index = replacement_material_index
        if (
            isinstance(index, bool) or not isinstance(index, Integral)
            or not 0 <= index < count or index in indices
        ):
            raise ValueError("replacement_material_index must select a nonmetal material in the scanner's table.")
        reference = metal_scene.index_fill(1, channel_index, 0)
        reference[:, index:index + 1] = reference[:, index:index + 1] + metal_fraction
    else:
        reference, _ = _prepare_scene(scanner, reference_scene, "reference_scene")
        if reference.shape != metal_scene.shape:
            raise ValueError("reference_scene must match scene in batch size and material layout.")
        if bool(reference.index_select(1, channel_index).any()):
            raise ValueError("reference_scene must be zero in the selected metal material channels.")

    expected = scanner._scan_tensor(metal_scene)
    reference_expected = scanner._scan_tensor(reference)
    calibration = FlatFieldCalibration(flat=scanner._air_scan(), dark=scanner.dark_offset)
    reconstruct_options = {"calibration": calibration, "minimum_transmission": minimum_transmission}
    noiseless = scanner._reconstruct_tensor(expected, **reconstruct_options)
    reference_image = scanner._reconstruct_tensor(reference_expected, **reconstruct_options)
    with torch.no_grad():
        observed = scanner._scan_tensor(metal_scene, sample=True, generator=generator)
        noisy = scanner._reconstruct_tensor(observed, **reconstruct_options)
        trace = scanner._ct.project(metal_fraction).squeeze(1) > 0

    execution = scanner.execution
    return MetalArtifactSimulation(
        expected_readout=restore_tensor(expected, execution, device=destination),
        sampled_readout=restore_tensor(observed, execution, device=destination),
        reference_readout=restore_tensor(reference_expected, execution, device=destination),
        noiseless_reconstruction=restore_tensor(noiseless, execution, device=destination),
        noisy_reconstruction=restore_tensor(noisy, execution, device=destination),
        reference_reconstruction=restore_tensor(reference_image, execution, device=destination),
        metal_trace=restore_tensor(trace, execution, device=destination),
    )
