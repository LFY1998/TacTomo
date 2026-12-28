"""Computed tomography simulation, projection, and reconstruction."""

from .bowtie_calibration import BowtieProfileFit, fit_bowtie_profiles
from .calibration import fit_spectral_response
from .components import ConeBeamProjector, FanBeamProjector, ParallelBeamFilter, ParallelBeamProjector
from .config import CGLSConfig, FBPConfig, FDKConfig, OSSARTConfig, ReconstructionConfig
from .continuous import ContinuousCTProjector, CTRayBatch
from .detector_calibration import (
    PhotonCountingGainCalibration,
    PhotonCountingRateCalibration,
    PhotonCountingResponseCalibration,
    fit_photon_counting_gain,
    fit_photon_counting_rate,
    fit_rate_dependent_response,
)
from .detector_spread import DetectorSpread
from .differentiable import project_with_poses
from .focal import FocalSpot
from .focal_calibration import (
    RectangularFocalSpotFit,
    TiltedFocalSpotFit,
    fit_rectangular_focal_spot_mtf,
    fit_tilted_focal_spot,
)
from .geometry import ConeBeamGeometry, CTGeometry, FanBeamGeometry, ParallelBeamGeometry
from .noise_calibration import DetectorNoiseCalibration, fit_detector_noise
from .pileup import PulsePileup
from .pose_fit import PoseFit, fit_ct_poses
from .preprocessing import FlatFieldCalibration, intensity_to_line_integrals
from .pulse_calibration import interpolate_pulse_height_response
from .rate_response import RateDependentResponse
from .reconstruction import (
    iter_fdk,
    iter_fdk_adjoint,
    CGLSReconstructor,
    ConeBeamSARTReconstructor,
    FanBeamSARTReconstructor,
    FBPReconstructor,
    FDKReconstructor,
    ParallelBeamSARTReconstructor,
    SARTReconstructor,
)
from .scatter import GaussianScatter
from .scatter_footprint import ScatterFootprint
from .scatter_redistribution import AdaptiveScatter, RedistributionScatter, ScatterTransition
from .simulator import CTSimulator
from .source_field import AnodeHeelEffect
from .source_filter import BowtieFilter
from .spectral import EnergyIntegratingDetector, PhotonCountingDetector, SpectralCT, XRayFilter, XRaySpectrum
from .types import FilterType, GeometryType, PhysicalUnit, ReconstructionMethod, TensorLayout

__all__ = [
    "AdaptiveScatter",
    "AnodeHeelEffect",
    "BowtieFilter",
    "BowtieProfileFit",
    "CGLSConfig",
    "CGLSReconstructor",
    "CTGeometry",
    "CTRayBatch",
    "CTSimulator",
    "ConeBeamGeometry",
    "ConeBeamProjector",
    "ConeBeamSARTReconstructor",
    "ContinuousCTProjector",
    "DetectorNoiseCalibration",
    "DetectorSpread",
    "EnergyIntegratingDetector",
    "FBPConfig",
    "FBPReconstructor",
    "FDKConfig",
    "FDKReconstructor",
    "FanBeamGeometry",
    "FanBeamProjector",
    "FanBeamSARTReconstructor",
    "FilterType",
    "FlatFieldCalibration",
    "FocalSpot",
    "GaussianScatter",
    "GeometryType",
    "OSSARTConfig",
    "ParallelBeamFilter",
    "ParallelBeamGeometry",
    "ParallelBeamProjector",
    "ParallelBeamSARTReconstructor",
    "PhotonCountingDetector",
    "PhotonCountingGainCalibration",
    "PhotonCountingRateCalibration",
    "PhotonCountingResponseCalibration",
    "PhysicalUnit",
    "PoseFit",
    "fit_ct_poses",
    "PulsePileup",
    "RateDependentResponse",
    "RectangularFocalSpotFit",
    "ReconstructionConfig",
    "ReconstructionMethod",
    "RedistributionScatter",
    "SARTReconstructor",
    "ScatterFootprint",
    "ScatterTransition",
    "SpectralCT",
    "TensorLayout",
    "TiltedFocalSpotFit",
    "XRayFilter",
    "XRaySpectrum",
    "fit_bowtie_profiles",
    "fit_detector_noise",
    "fit_photon_counting_gain",
    "fit_photon_counting_rate",
    "fit_rate_dependent_response",
    "fit_rectangular_focal_spot_mtf",
    "fit_spectral_response",
    "fit_tilted_focal_spot",
    "intensity_to_line_integrals",
    "iter_fdk",
    "iter_fdk_adjoint",
    "project_with_poses",
    "interpolate_pulse_height_response",
]
