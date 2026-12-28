"""Measure sequential first calls with cold, disk-cached and process-local kernels.

Run twice in separate processes with the same initially empty TACTOMO_CACHE_DIR.
The first call to an operation includes any setup it triggers after input creation.
"""

import json
from statistics import median
from time import perf_counter

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry
from tactomo.ct.components.filters import FDKFilter


def measure(operation):
    def timed():
        torch.cuda.synchronize()
        start = perf_counter()
        result = operation()
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        return elapsed, result

    first, value = timed()
    if not torch.isfinite(value).all():
        raise ArithmeticError("Nonfinite first output")
    del value
    for _ in range(3):
        operation()
    return {"first_ms": first, "median_ms": median(timed()[0] for _ in range(21))}


def main():
    torch.set_num_threads(4)
    torch.manual_seed(83)
    execution = ExecutionConfig(device="cuda", differentiable=True)
    geometry = FanBeamGeometry(512, 1200, 912, 600, 400, detector_spacing=1.2)
    scanner = CTSimulator(geometry, layout="HW", execution=execution)
    image = torch.randn(scanner.image_shape, device="cuda")
    data = torch.randn(scanner.projection_shape, device="cuda")
    # One representative detector width. Do not include the cone backprojector.
    cone = ConeBeamGeometry((64, 64, 32), 120, (640, 98), (0.75, 0.75), 160.0, 96.0)
    projections = torch.randn(1, 1, 120, 640, 98, device="cuda")
    row_filter = FDKFilter()
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "fan_project": measure(lambda: scanner.project(image)),
        "fan_adjoint": measure(lambda: scanner.adjoint(data)),
        "fan_fbp": measure(lambda: scanner.reconstruct(data)),
        "fdk_filter": measure(lambda: row_filter(projections, cone)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
