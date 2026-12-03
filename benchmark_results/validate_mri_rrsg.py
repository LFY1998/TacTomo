"""Validate non-Cartesian MRI on the ISMRM RRSG radial brain acquisition.

    git clone https://github.com/ISMRM/rrsg_challenge_01 /tmp/rrsg_challenge_01
    git -C /tmp/rrsg_challenge_01 checkout 830b6b91748676d5056c7b425103d59092c337c4
    python -m pip install h5py scipy pyfftw scikit-image
    python benchmark_results/validate_mri_rrsg.py --reference-root /tmp/rrsg_challenge_01

The challenge's consolidated Python reference and supplied Walsh coil maps
come from that checkout. Both implementations use the reference's density
weights, identical sampling subsets and CG iteration count. A separate run
fits coil maps using only the retained spokes and scores omitted raw samples.
Image metrics also show the effect of matching the reference's grid rounding.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI, estimate_coil_sensitivities


REFERENCE_COMMIT = "830b6b91748676d5056c7b425103d59092c337c4"
REFERENCE_DATA_SHA256 = "15baa30ea28848eecda11b13fced7eebe5c8680b289f885f472e60348c2e5325"
REFERENCE_REPO = "https://github.com/ISMRM/rrsg_challenge_01"
PAPER = "https://doi.org/10.1002/mrm.28569"
IMAGE_SHAPE = (300, 300)
N_SPOKES = 96
N_READOUT = 512
N_COILS = 12
CALIBRATION_RADIUS = 0.12
SUPPORT_THRESHOLD = 0.02


def load_reference(root):
    data_path = root / "testdata" / "rawdata_brain.h5"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != REFERENCE_DATA_SHA256:
        raise ValueError("The consolidated RRSG brain HDF5 does not match the pinned reference data.")
    python_source = root / "python"
    sys.path.insert(0, str(python_source))
    try:
        from rrsg_cgreco import linop, recon, solver
        from rrsg_cgreco._helper_fun.est_coils import estimate_coil_sensitivities as official_coil_maps
    except ImportError as exc:
        raise RuntimeError("The RRSG checkout and its Python dependencies are required. See --help.") from exc
    if not Path(recon.__file__).resolve().is_relative_to(python_source.resolve()):
        raise RuntimeError("The imported RRSG reference does not come from --reference-root.")
    return data_path, python_source / "default.txt", (linop, recon, solver, official_coil_maps)


def canonical_trajectory(trajectory_spoke_read_xyz):
    # The file encodes x, y, z in cycles per FOV. TacTomo indexes the
    # image with (row, column) = (y, x) and uses cycles per pixel.
    return (trajectory_spoke_read_xyz[..., [1, 0]] / IMAGE_SHAPE[0]).reshape(-1, 2)


def run_reference(data_path, config_path, modules, factor, iterations):
    linop, recon, solver, official_coil_maps = modules
    measured, trajectory, noise, metadata, supplied = recon.read_data(str(data_path), factor)
    if (supplied is None or noise is not None or metadata["image_dimension"] != IMAGE_SHAPE[0]
            or measured.shape[0] != N_COILS or measured.shape[-1] != N_READOUT):
        raise ValueError("Unexpected RRSG brain coil maps, noise metadata or grid dimensions.")
    params = recon.setup_parameter_dict(str(config_path), measured, trajectory, metadata)
    params["Optimizer"]["max_iter"] = iterations
    official_coil_maps(measured, trajectory, params, coils=supplied)
    operator = linop.MRIImagingModel(params, trajectory)
    reference = solver.CGReco(params["Data"], params["Optimizer"])
    reference.set_operator(operator)
    sqrt_dcf = params["FFT"]["dens_cor"]
    solutions, residuals = reference.optimize(measured * sqrt_dcf)
    return measured, trajectory, sqrt_dcf**2, reference, solutions[-1].T, float(residuals[-1])


def system(trajectory, maps, execution):
    return NonCartesianMRI(
        IMAGE_SHAPE, trajectory, coil_sensitivities=maps, layout="HW", backend="nufft", execution=execution,
    )


def kspace_nrmse(predicted, observed):
    return float(100 * torch.linalg.vector_norm(predicted - observed) / torch.linalg.vector_norm(observed))


def omitted_spoke_errors(model, image, observed, spoke_indices):
    predicted = model.simulate(image).reshape(N_COILS, -1, N_READOUT)
    observed = observed.reshape(N_COILS, -1, N_READOUT)
    parity_errors = {}
    for parity, label in enumerate(("even_acquisition_index", "odd_acquisition_index")):
        select = np.flatnonzero(spoke_indices % 2 == parity)
        if select.size:
            parity_errors[label] = kspace_nrmse(predicted[:, select], observed[:, select])
    return kspace_nrmse(predicted, observed), parity_errors


def compare_images(predicted, reference):
    p = np.abs(predicted).astype(np.float64)
    r = np.abs(reference).astype(np.float64)
    magnitude_gain = float(np.vdot(p, r) / np.vdot(p, p))
    complex_gain = np.vdot(predicted, reference) / np.vdot(predicted, predicted)
    return {
        "magnitude_pearson_r": float(np.corrcoef(p.ravel(), r.ravel())[0, 1]),
        "magnitude_scale_aligned_nrmse_pct": float(100 * np.linalg.norm(magnitude_gain * p - r) / np.linalg.norm(r)),
        "complex_phase_amplitude_aligned_nrmse_pct": float(
            100 * np.linalg.norm(complex_gain * predicted - reference) / np.linalg.norm(reference),
        ),
        "magnitude_scale_to_reference": magnitude_gain,
        "complex_scale_to_reference": [float(complex_gain.real), float(complex_gain.imag)],
    }


def reference_display(reference, image):
    # Both image comparisons use the reference's intensity scaling and
    # circular k-space filter. Data-space errors use unfiltered solutions.
    with redirect_stdout(sys.stderr):
        return reference.kspace_filter((image.cpu().numpy().T / reference.incor)[None])[0].T


def map_agreement(fitted, supplied):
    fit_support = torch.linalg.vector_norm(fitted, dim=0) > 0
    supplied_support = torch.linalg.vector_norm(supplied, dim=0) > 0
    shared = fit_support & supplied_support
    # Coil-map phase is arbitrary up to a common voxel-wise phase. The
    # magnitude of the normalized inner product is invariant to that choice.
    overlap = (fitted[:, shared] * supplied[:, shared].conj()).sum(dim=0).abs()
    return {
        "support_jaccard": float(shared.sum() / (fit_support | supplied_support).sum()),
        "coil_vector_overlap_median": float(torch.quantile(overlap, 0.5)),
        "coil_vector_overlap_p10": float(torch.quantile(overlap, 0.1)),
    }


def save_figure(path, images):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, len(images), squeeze=False, figsize=(3.1 * len(images), 8.5), layout="constrained")
    for column, (factor, (reference, prediction, gain)) in enumerate(images.items()):
        ref = np.abs(reference)
        pred = gain * np.abs(prediction)
        vmax = float(np.quantile(ref, 0.995))
        ax[0, column].set_title(f"{len(range(0, N_SPOKES, factor))} spokes")
        ax[0, column].imshow(ref, cmap="gray", vmin=0, vmax=vmax)
        ax[1, column].imshow(pred, cmap="gray", vmin=0, vmax=vmax)
        error = ax[2, column].imshow(abs(ref - pred) / vmax, cmap="magma", vmin=0, vmax=0.2)
        for side in ax[:, column]:
            side.set_xticks([])
            side.set_yticks([])
    for axes, label in zip(ax[:, 0], ("RRSG CG-SENSE", "TacTomo CG-SENSE", "Absolute difference")):
        axes.set_ylabel(label)
    fig.colorbar(error, ax=ax[2, :], label="Fraction of display maximum", shrink=0.65)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate(root, factors, iterations, device, threads, figure):
    if threads is not None:
        torch.set_num_threads(threads)
    data_path, config, modules = load_reference(root)
    device = torch.device(device)
    execution = ExecutionConfig(device=device)
    recon = modules[1]
    all_spokes, all_trajectory, _, _, _ = recon.read_data(str(data_path), 1)
    if all_spokes.shape != (N_COILS, N_SPOKES, N_READOUT) or np.any(all_trajectory[..., 2] != 0):
        raise ValueError("Unexpected RRSG brain acquisition dimensions or nonplanar trajectory.")

    rows, images = {}, {}
    for factor in factors:
        with redirect_stdout(sys.stderr):
            measured, trajectory, dcf, reference, reference_image, normal_residual = run_reference(
                data_path, config, modules, factor, iterations,
            )
        observed = torch.as_tensor(measured.reshape(N_COILS, -1), device=device)
        coordinates = torch.as_tensor(canonical_trajectory(trajectory), device=device)
        weights = torch.as_tensor(dcf.reshape(-1), dtype=observed.real.dtype, device=device)
        # Rows and columns are transposed in the consolidated Python reference
        # NUFFT. Match the supplied maps to the file's y,x axes explicitly.
        maps = torch.as_tensor(reference.operator.coils.transpose(0, 2, 1).copy(), device=device)
        model = system(coordinates, maps, execution)
        image = model.reconstruct(observed, iterations=iterations, tolerance=0, sample_weights=weights)
        postprocessed = reference_display(reference, image)
        agreement = compare_images(postprocessed, reference_image)
        # The RRSG gridding positions use the fractional oversampling factor
        # before the FFT grid is rounded up. Isolate its effective FOV change.
        grid_factor = float(reference.operator.NUFFT.overgridfactor * IMAGE_SHAPE[0] / reference.operator.grid_size)
        grid_matched = system(coordinates * grid_factor, maps, execution).reconstruct(
            observed, iterations=iterations, tolerance=0, sample_weights=weights,
        )
        row = {
            "retained_spokes": int(measured.shape[1]),
            "selected_spokes_zero_based": list(range(0, N_SPOKES, factor)),
            "reference_squared_relative_normal_residual": normal_residual,
            "reference_grid_size": int(reference.operator.grid_size),
            "display_image_agreement": agreement,
            "reference_grid_image_agreement": {
                "trajectory_scale_due_to_reference_grid_rounding": grid_factor,
                **compare_images(reference_display(reference, grid_matched), reference_image),
            },
            "supplied_maps_fit_kspace_nrmse_pct": kspace_nrmse(model.simulate(image), observed),
        }
        if factor > 1:
            held_out = np.ones(N_SPOKES, dtype=bool)
            held_out[::factor] = False
            test_data = torch.as_tensor(all_spokes[:, held_out].reshape(N_COILS, -1), device=device)
            test_coordinates = torch.as_tensor(canonical_trajectory(all_trajectory[held_out]), device=device)
            fitted = estimate_coil_sensitivities(
                observed, trajectory=coordinates, image_shape=IMAGE_SHAPE, sample_weights=weights,
                calibration_radius=CALIBRATION_RADIUS, support_threshold=SUPPORT_THRESHOLD,
            )
            fitted_model = system(coordinates, fitted, execution)
            fitted_image = fitted_model.reconstruct(observed, iterations=iterations, tolerance=0, sample_weights=weights)
            omitted_indices = np.flatnonzero(held_out)
            row["omitted_spokes"] = int(held_out.sum())
            error, by_parity = omitted_spoke_errors(
                system(test_coordinates, maps, execution), image, test_data, omitted_indices,
            )
            fitted_error, fitted_by_parity = omitted_spoke_errors(
                system(test_coordinates, fitted, execution), fitted_image, test_data, omitted_indices,
            )
            row["supplied_maps_omitted_kspace_nrmse_pct"] = error
            row["supplied_maps_omitted_kspace_nrmse_by_parity_pct"] = by_parity
            row["train_only_coils"] = {
                **map_agreement(fitted, maps),
                "fit_kspace_nrmse_pct": kspace_nrmse(fitted_model.simulate(fitted_image), observed),
                "omitted_kspace_nrmse_pct": fitted_error,
                "omitted_kspace_nrmse_by_parity_pct": fitted_by_parity,
            }
        rows[str(factor)] = row
        if figure:
            images[factor] = reference_image, postprocessed, agreement["magnitude_scale_to_reference"]
    if figure:
        save_figure(figure, images)
    return {
        "source_paper": PAPER,
        "reference_source": f"{REFERENCE_REPO}/tree/{REFERENCE_COMMIT}",
        "reference_data_sha256": REFERENCE_DATA_SHA256,
        "device": str(device),
        "image_shape_yx": list(IMAGE_SHAPE),
        "acquisition_readout_spokes_coils": [N_READOUT, N_SPOKES, N_COILS],
        "trajectory_conversion": "(kx,ky,kz) in cycles/FOV to (ky,kx)/300 in cycles/pixel, preserving readout order",
        "readout_direction": "Acquisition reversed alternate spokes. Omitted-data errors also report each spoke-index parity.",
        "iterations": iterations,
        "regularization": 0.0,
        "weighting": "RRSG inverse gridded sampling density, computed from the retained sample coordinates",
        "coil_calibration": {
            "supplied": "RRSG Walsh maps formed from all acquired spokes, used for the reference comparison",
            "train_only": "Smooth central k-space adjoint and unit-RSS normalization using retained data only",
            "taper_radius_cycles_per_pixel": CALIBRATION_RADIUS,
            "relative_support_threshold": SUPPORT_THRESHOLD,
        },
        "results_by_sampling_factor": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-root", required=True, type=Path, help="Checkout of the consolidated RRSG repository.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--factors", type=int, nargs="+", default=(1, 2, 4, 8), help="Keep every nth acquired spoke.")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--figure", type=Path, help="Optional PNG comparison (requires Matplotlib).")
    parser.add_argument("--output", type=Path, help="Write a JSON report to this path.")
    args = parser.parse_args()
    if args.iterations < 1 or (args.torch_threads is not None and args.torch_threads < 1):
        parser.error("Iteration and thread counts must be positive.")
    if any(factor < 1 or factor > N_SPOKES for factor in args.factors) or len(set(args.factors)) != len(args.factors):
        parser.error(f"Factors must be unique integers from 1 to {N_SPOKES}.")
    report = evaluate(args.reference_root.resolve(), args.factors, args.iterations, args.device, args.torch_threads, args.figure)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
