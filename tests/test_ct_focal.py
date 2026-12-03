import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ConeBeamGeometry,
    FanBeamGeometry,
    FocalSpot,
    GaussianScatter,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
)


def _physical_rays(geometry, spot):
    cone = isinstance(geometry, ConeBeamGeometry)
    scale_mm = 10 if geometry.unit == "cm" else 1
    if cone:
        panel = geometry.detector_size
        pitch = geometry.detector_spacing
        offsets = geometry.detector_offset
        box = 0.5 * np.array(geometry.volume_size) * geometry.voxel_size * scale_mm
    else:
        panel = (geometry.n_detectors,)
        pitch = (geometry.detector_spacing,)
        offsets = (geometry.detector_offset,)
        box = 0.5 * np.array(geometry.img_size_2d[::-1]) * geometry.pixel_size * scale_mm

    rays = np.empty((len(spot.offsets_mm), geometry.n_angles, *panel))
    for view, angle in enumerate(geometry.angles):
        radial = np.array([math.cos(angle), math.sin(angle)])
        tangent = np.array([-radial[1], radial[0]])
        if cone:
            radial = np.append(radial, 0.0)
            tangent = np.append(tangent, 0.0)
        for cell in np.ndindex(panel):
            center = geometry.detector_distance * scale_mm * radial
            for axis in range(len(panel)):
                basis = tangent if axis == 0 else np.array([0.0, 0.0, 1.0])
                center += ((cell[axis] - (panel[axis] - 1) / 2) * pitch[axis] + offsets[axis]) * scale_mm * basis
            for sample, ((u, v), shift) in enumerate(zip(spot.offsets_mm, spot.radial_offsets_mm)):
                source = (shift - geometry.source_distance * scale_mm) * radial + u * tangent
                if cone:
                    source[2] += v
                direction = center - source
                lower, upper = 0.0, 1.0
                for dim in range(box.size):
                    if abs(direction[dim]) < 1e-12:
                        if abs(source[dim]) > box[dim]:
                            lower = upper
                        continue
                    alpha = (-box[dim] - source[dim]) / direction[dim]
                    beta = (box[dim] - source[dim]) / direction[dim]
                    lower = max(lower, min(alpha, beta))
                    upper = min(upper, max(alpha, beta))
                rays[(sample, view, *cell)] = max(0.0, upper - lower) * np.linalg.norm(direction)
    return rays


def _geometry(cone):
    if cone:
        return ConeBeamGeometry(
            (10, 8, 6), 7, (11, 9), (1.9, 1.4), 29.0, 17.0,
            angle_range=(0.3, 2.2), detector_offset=(0.31, -0.23), voxel_size=(0.9, 1.1, 0.7),
        )
    return FanBeamGeometry(
        (8, 10), 7, 11, 2.9, 1.7, 0.19,
        angle_range=(0.3, 2.2), detector_offset=0.031, pixel_size=0.09, unit="cm",
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cone", [False, True])
@pytest.mark.parametrize("radial_offsets", [None, (-2.0, 3.0, -4.0)])
def test_focal_transmission_and_gradient_match_independent_fixed_detector_rays(device, cone, radial_offsets):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    geometry = _geometry(cone)
    spot = FocalSpot(
        ((-3.6, 1.1 if cone else 0.0), (0.0, 0.0), (4.0, -2.1 if cone else 0.0)), (2, 1, 5),
        radial_offsets_mm=radial_offsets,
    )
    paths = _physical_rays(geometry, spot)
    photons = np.array([[60.0, 25.0], [14.0, 120.0]])
    attenuation = np.array([[0.22, 0.095], [0.11, 0.051]])
    material_fractions = np.array([0.8, 1.3])
    effective_attenuation = material_fractions @ attenuation
    survival = np.exp(-paths[..., None] * effective_attenuation)
    expected = (np.tensordot(spot.weights, survival, axes=1) @ photons.T)
    mean_path = np.tensordot(spot.weights, paths, axes=1)
    collapsed = np.exp(-mean_path[..., None] * effective_attenuation) @ photons.T
    assert np.max(np.abs(expected - collapsed)) > 0.5

    layout = "BCXYZ" if cone else "BCHW"
    spatial = geometry.volume_size if cone else geometry.img_size_2d
    scanner = SpectralCT(
        geometry, layout=layout, spectrum=XRaySpectrum(torch.tensor([40.0, 80.0]), photons),
        attenuation_mm_inv=attenuation, focal_spot=spot,
        detector=PhotonCountingDetector(dark_offset=2.5),
        execution=ExecutionConfig(device=device, differentiable=True), ray_chunk_size=13,
    )
    fractions = torch.tensor(material_fractions, dtype=torch.float32, device=device, requires_grad=True)
    scene = fractions.reshape(1, 2, *((1,) * len(spatial))).expand((1, 2, *spatial))
    observed = scanner.simulate(scene)
    reference = np.moveaxis(expected, -1, 0)[None, :, None] + 2.5
    torch.testing.assert_close(observed, torch.as_tensor(reference, device=device, dtype=observed.dtype),
                               atol=3e-4, rtol=2e-5)

    gradient_expected = [
        -np.sum(np.tensordot(spot.weights, paths[..., None] * survival * coefficient, axes=1) @ photons.T)
        for coefficient in attenuation
    ]
    gradient, = torch.autograd.grad(observed.sum(), fractions)
    torch.testing.assert_close(gradient, torch.as_tensor(gradient_expected, device=device, dtype=gradient.dtype),
                               atol=0.01, rtol=3e-5)


def test_rectangular_focal_spot_quadrature_and_invalid_geometries():
    focal = FocalSpot.rectangle(6.0, 4.0, samples_u=3, samples_v=2)
    assert focal.offsets_mm == ((-2.0, -1.0), (-2.0, 1.0), (0.0, -1.0), (0.0, 1.0), (2.0, -1.0), (2.0, 1.0))
    assert focal.weights == pytest.approx((1 / 6,) * 6)
    config = {
        "spectrum": XRaySpectrum(torch.tensor([45.0]), torch.ones(1, 1)),
        "attenuation_mm_inv": torch.tensor([[0.1]]),
        "focal_spot": focal,
        "execution": ExecutionConfig(device="cpu"),
    }
    with pytest.raises(ValueError, match="requires|require"):
        SpectralCT(ParallelBeamGeometry((8, 10), 8, 9, 1.0), **config)
    with pytest.raises(ValueError, match="tangent"):
        SpectralCT(_geometry(False), **config)
    with pytest.raises(ValueError, match="positive"):
        FocalSpot(((0.0, 0.0),), (0.0,))
    with pytest.raises(ValueError, match="offsets"):
        FocalSpot(((0.0, 0.0, 0.0),))
    with pytest.raises(ValueError, match="radial offsets"):
        FocalSpot(((0.0, 0.0),), radial_offsets_mm=(1, 2))


def test_tilted_rectangle_uses_anode_length_and_signed_tangent():
    first = FocalSpot.tilted_rectangle(6.0, 30.0, 2.0, samples_u=3, samples_v=2)
    mirrored = FocalSpot.tilted_rectangle(6.0, -30.0, 2.0, samples_u=3, samples_v=2)
    offsets = np.asarray(first.offsets_mm)
    np.testing.assert_allclose(offsets[:, 0], (-1, -1, 0, 0, 1, 1))
    np.testing.assert_allclose(offsets[:, 1], (-0.5, 0.5) * 3)
    np.testing.assert_allclose(first.radial_offsets_mm, (math.sqrt(3),) * 2 + (0, 0) + (-math.sqrt(3),) * 2)
    np.testing.assert_allclose(mirrored.offsets_mm, offsets * (-1, 1))
    assert mirrored.radial_offsets_mm == first.radial_offsets_mm
    assert FocalSpot.tilted_rectangle(6, -90, 2) == FocalSpot.rectangle(6, 2)
    with pytest.raises(ValueError, match="anode_angle"):
        FocalSpot.tilted_rectangle(6, 0)


@pytest.mark.parametrize("cone", [False, True])
def test_radial_source_must_be_on_incident_side_of_detector(cone):
    geometry = _geometry(cone)
    source_detector_mm = (geometry.source_distance + geometry.detector_distance) * (10 if geometry.unit == "cm" else 1)
    with pytest.raises(ValueError, match="positive distance to the detector"):
        SpectralCT(
            geometry, layout="BCXYZ" if cone else "BCHW",
            spectrum=XRaySpectrum(torch.tensor([55.0]), torch.ones(1, 1)),
            attenuation_mm_inv=torch.tensor([[0.1]]),
            focal_spot=FocalSpot(((0.0, 0.0),), radial_offsets_mm=(source_detector_mm,)),
        )


def test_centered_subsource_matches_existing_point_model_with_scatter():
    geometry = replace(_geometry(True), n_angles=4)
    config = {
        "layout": "BCXYZ",
        "spectrum": XRaySpectrum(torch.tensor([45.0, 85.0]), torch.tensor([[11.0, 19.0]])),
        "attenuation_mm_inv": torch.tensor([[0.15, 0.08]]),
        "detector": PhotonCountingDetector(),
        "scatter": GaussianScatter(fraction=0.2, sigma_mm=1.9),
        "execution": ExecutionConfig(device="cpu"),
        "ray_chunk_size": 160,
    }
    point = SpectralCT(geometry, **config)
    centered = SpectralCT(geometry, focal_spot=FocalSpot.rectangle(0.0), **config)
    scene = torch.rand((2, 1, *geometry.volume_size), generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(point.simulate(scene), centered.simulate(scene))
    torch.testing.assert_close(point.scatter_signal(scene), centered.scatter_signal(scene))
