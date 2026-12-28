# TacTomo

TacTomo is a PyTorch library for imaging simulation and reconstruction across CT, MRI, SPECT, PET, ultrasound, and optical coherence tomography (OCT). Define an ideal acquisition for simulation or supply measured geometry and detector parameters for the same imaging model.

[简体中文](README.zh-CN.md) · [Documentation](docs/README.md) · [Latest release](https://github.com/LFY1998/TacTomo/releases/latest) · [Validation](docs/RELEASE_VALIDATION.md)

## Install

Use Python 3.10+ and a PyTorch 2.4+ build for your device. Install the [v0.3.0 release](https://github.com/LFY1998/TacTomo/releases/tag/v0.3.0) with

```bash
python -m pip install https://github.com/LFY1998/TacTomo/releases/download/v0.3.0/tactomo-0.3.0-py3-none-any.whl
```

**CUDA kernels compile on first use.** TacTomo finds NVRTC in compatible CUDA PyTorch environments, compiles for the local GPU and caches the result. No separate Toolkit, host compiler or CuPy is needed on this path. For ideal fan and parallel CT training, `python -m tactomo.acceleration --warmup ct/planar_regular` prepares projection and its adjoint. Add `ct/fbp` if you also need filtered backprojection. See [first-call and sparse-view measurements](benchmark_results/startup_and_sparse.md).

CT selects kernels from the workload and GPU resources. For repeated scans, [benchmark launch settings](examples/autotune_ct.py) on representative data before training. See [L40 timings, memory use and accuracy](benchmark_results/adaptive_runtime.md), including small scans and large FDK volumes.

Native CPU CT on Linux and macOS needs a C++17 compiler on first use or a compatible prebuilt CPU library. See [source installation, cache and offline deployment](docs/PACKAGING.md).

## Project and reconstruct a CT image

This example simulates a 2D fan-beam scan, reconstructs it with filtered backprojection (FBP), and sends a reconstruction loss back to the input image. `HW` declares a single 2D image. Use `device="cuda"` with a CUDA installation.

```python
import torch
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FBPConfig, FanBeamGeometry

geometry = FanBeamGeometry(
    image_size=64, n_angles=120, n_detectors=128,
    source_distance=120.0, detector_distance=80.0,
    detector_spacing=1.0, pixel_size=0.75,
)
scanner = CTSimulator(
    geometry,
    layout="HW",
    reconstruction=FBPConfig(),
    execution=ExecutionConfig(device="cpu", differentiable=True),
)

axis = torch.linspace(-1, 1, 64, device=scanner.device)
image = (axis[:, None].square() + axis[None, :].square() < 0.4**2).float()
image.requires_grad_()

sinogram = scanner.project(image)
reconstruction = scanner.reconstruct(sinogram)
(reconstruction - image.detach()).square().mean().backward()

print(tuple(sinogram.shape), tuple(reconstruction.shape))  # (120, 128) (64, 64)
```

## Reconstruct a subset of measured data

Combine [linear operators](docs/OPERATORS.md) with the [weighted CGLS solver](docs/SOLVERS.md). Use the [operator checks](docs/OPERATOR_VALIDATION.md) to verify the adjoint and gradients.

Continue the CT example to reconstruct 30 views. The same selection acts on predicted and measured data. Repeated indices keep their order and contribute additively in the adjoint.

```python
from tactomo.operators import select_measurements
from tactomo.solvers import cgls

views = select_measurements(scanner, range(0, 120, 4), axis="A")
measured = views.transform_measurements(sinogram.detach())
estimate, info = cgls(views, measured, regularization=0.01, max_iterations=10, return_info=True)
print(views.measurement_spec, info.relative_normal_residual)
```

Each linear system declares its sample dimensions, independent batch axes and scalar field. A [standalone single-pixel camera](examples/coded_camera.py) demonstrates how to extend TacTomo using only public interfaces.

For a fixed acquisition, call [`prepare(views)`](docs/ACCELERATION.md) once outside the training loop. The plan replays the forward and adjoint with CUDA Graphs on supported GPUs and uses eager execution on CPU. Keep the plan open through backward. See the [sparse CT training example](examples/prepared_training.py) and [latency and memory measurements](benchmark_results/prepared_performance.md).

For [large acquisitions](docs/SCALING.md), split independent batches, CT views or non-Cartesian MRI samples across devices. Stream reconstructed Z slabs with `iter_fdk` or reuse a fixed solver with `prepare_cgls`. See [2048³ memory and training measurements](benchmark_results/scale_runtime.md).

Use [PDHG and FISTA](docs/INVERSE_PROBLEMS.md) for reconstruction with TV or L1 penalties. For fixed measurements on disk, [stream the data loss and image gradient](docs/STREAMING_DATA.md) from a `BlockSource`. To estimate CT source or detector shifts, use [differentiable poses](docs/DIFFERENTIABLE_CT.md). See [measured 2DeteCT results and a two-GPU FDK test](benchmark_results/inverse_platform.md).

TacTomo also supports [file-backed iterative reconstruction](docs/STREAMING_DATA.md#从磁盘迭代重建), [Poisson counts](docs/POISSON_SOLVER.md) and [implicitly differentiated data consistency](docs/IMPLICIT_RIDGE.md). See [calibration results on CT and MRI acquisitions](benchmark_results/streamed_training.md).

## Imaging models

| Modality | Simulation and reconstruction | Measured inputs |
| --- | --- | --- |
| [CT](docs/QUICKSTART.md) | 2D parallel and fan beam, 3D cone beam, FBP, FDK, and OS-SART | Per-view geometry, dark and flat fields, spectra and detector response |
| [MRI](docs/MRI.md) | 2D multi-coil Cartesian and non-Cartesian encoding, NUFFT, and CG-SENSE | Sampling masks or k-space trajectories, coil sensitivities, and noise covariance |
| [SPECT](docs/SPECT.md) | Single-slice parallel-hole acquisition with attenuation, collimator response, and ML-EM | View angles, detector offsets and distances, dwell time, and attenuation |
| [PET](docs/PET.md) | Single-slice coincidence and time-of-flight modeling with ML-EM | Detector positions, coincidence pairs, sensitivity, and timing offsets |
| [Ultrasound](docs/ULTRASOUND.md) | 2D pulse-echo and plane-wave RF simulation and beamforming at a fixed sound speed | Element positions, transmit angles, and receive-channel timing |
| [OCT](docs/OCT.md) | Spectral-domain interferogram simulation, mirror calibration, and FFT depth reconstruction | Wavenumber mapping, background, dispersion, and refractive index |

![Six synthetic TacTomo imaging examples showing the reference and reconstructed images for CT, MRI, SPECT, PET, ultrasound, and OCT](docs/assets/tactomo-gallery.png)

The gallery shows synthetic reference and reconstructed images, with RMSE in each phantom's native units. From a checkout, run `python examples/multimodal_phantoms.py --device cpu --verify` to reproduce the numerical checks. [Example source](examples/multimodal_phantoms.py)

Measured-data validation includes 2DeteCT raw CT data, Bonn spiral MRI, and PICMUS plane-wave RF. [Validation guide](docs/RELEASE_VALIDATION.md) · [CUDA and Taichi benchmark](benchmark_results/native_cuda.md)

## CT with scanner calibration

- Import **per-view ray vectors** for all three CT geometries, or projection matrices for fan beam and cone beam. OS-SART uses the calibrated projector and its matched adjoint. Use [FBP or FDK on verified regular trajectories](docs/CT_ANALYTIC_CALIBRATION.md), or [refine planar poses by gradient descent](examples/refine_ct_geometry.py). [Geometry and coordinate conventions](docs/API_REFERENCE.md)
- Reconstruct **multi-turn helical CT** with 3D OS-SART from an ideal trajectory or measured per-view poses. [Helical CT example](docs/QUICKSTART.md#螺旋-ct-重建)
- Simulate **polyenergetic transmission**, filtration, focal-spot blur, scatter, photon-counting or energy-integrating detector response, and noise. Calibrate raw readings for material decomposition or fit them directly with a joint material model. [Spectral CT guide](docs/CT_PHYSICS.md)
- Stream **views and volume slabs** for large cone-beam FDK reconstructions. Choose CPU output to reduce GPU memory use. [FDK memory and device settings](docs/API_REFERENCE.md#大体积-fdk) · [Accuracy and performance](docs/DEVELOPMENT_GUIDE.md)

`ExecutionConfig` selects the compute device, output type, and gradient mode for supported paths. Modality-specific measurement preparation is available under `tactomo.<modality>.tools`. Shared visualization and metrics live in `tactomo.tools`. [Architecture](docs/ARCHITECTURE.md) · [Imaging tools](docs/TOOLS.md)

## Development

Install from the repository with `python -m pip install -e '.[test,viz]'` and run `python -m pytest`. The [developer guide](docs/DEVELOPMENT_GUIDE.md) includes benchmarks and installation checks. If upgrading from the Taichi version, use the [API migration table](docs/API_REFERENCE.md#从旧版迁移).

TacTomo is licensed under the [MIT License](LICENSE).
