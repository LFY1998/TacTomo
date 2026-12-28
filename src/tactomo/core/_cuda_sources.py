"""CUDA module definitions shared by the runtime and the standalone image builder."""

from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
SOURCES = {
    "ct/planar": "ct/kernels/planar.cu",
    "ct/cone": "ct/kernels/cone.cu",
    "ct/fdk_filter": "ct/kernels/fdk_filter.cu",
    "ct/sart_masks": "ct/kernels/sart_masks.cu",
    "mri/nufft": "mri/_nufft.cu",
    "oct/fft_regridding": "oct/_fft_regridding.cu",
    "ultrasound/plane_wave": "ultrasound/_plane_wave.cu",
}
# Offline bundles keep one complete image per source. JIT compiles only
# the entry points needed by this workload, keyed by their exact source.
FDK_LENGTHS = (256, 512, 1024, 2048)
JIT_GROUPS = {
    "ct/planar": {
        "ct/planar_regular": "TACTOMO_PLANAR_REGULAR",
        "ct/planar_calibrated": "TACTOMO_PLANAR_CALIBRATED",
        "ct/planar_focal": "TACTOMO_PLANAR_FOCAL",
        "ct/fbp": "TACTOMO_PLANAR_FBP",
    },
    "ct/fdk_filter": {
        f"ct/fdk_filter_{n}": f"TACTOMO_FDK_LENGTH {n}" for n in FDK_LENGTHS
    },
}
_UNITS = {
    unit: (module, define) for module, group in JIT_GROUPS.items() for unit, define in group.items()
}


def source_module(unit):
    return _UNITS[unit][0] if unit in _UNITS else unit


OPTIONS = ("--std=c++17",)
# Keep the template expressions identical to mri/_nufft_cuda.py. NVRTC
# instantiates these kernels and provides the symbols for the driver loader.
NUFFT = [
    f"resample<{scalar}, {components}, {spread}>"
    for scalar in ("float", "double")
    for components in (1, 2)
    for spread in ("false", "true")
] + [
    f"center_image<{scalar}, {crop}>"
    for scalar in ("float", "double")
    for crop in ("false", "true")
] + ["spread_tiles<32, 128>", "gather_complex"]


def source_bytes(module):
    path = PACKAGE / SOURCES[source_module(module)]
    code = path.read_text(encoding="utf-8")
    if '#include "_portability.h"' in code:
        header = path.with_name("_portability.h").read_text(encoding="utf-8")
        code = code.replace('#include "_portability.h"', header.removeprefix("#pragma once\n"))
    if module in _UNITS:
        code = f"#define {_UNITS[module][1]}\n" + code
    return code.encode()
