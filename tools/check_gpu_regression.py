"""Record or compare steady-state TacTomo timings and allocation peaks on the same GPU."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _run(script, *options):
    command = [sys.executable, str(ROOT / script), *options]
    return subprocess.check_output(command, cwd=ROOT, text=True)


def measure():
    import torch

    device = torch.cuda.get_device_properties(0)
    runtime = {
        "name": device.name, "uuid": str(device.uuid), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "backend": os.getenv("TACTOMO_CUDA_BACKEND", "auto"),
        "threads": os.environ["OMP_NUM_THREADS"],
    }
    metrics = {}
    results = json.loads(_run("benchmark_results/benchmark_solve_plan.py"))["results"]
    for name, case in results.items():
        for method in ("eager", "prepared", "adjoint"):
            if method in case:
                metrics[f"{name}.{method}.ms"] = case[method]["ms"]
                metrics[f"{name}.{method}.mib"] = case[method]["peak_mib"]
        metrics[f"{name}.setup.mib"] = case["setup_peak_mib"]
    implicit = json.loads(_run("benchmark_results/benchmark_implicit_ridge.py"))["results"]
    for method in ("unrolled", "checkpoint", "implicit"):
        metrics[f"ridge.{method}.ms"] = implicit[method]["median_ms"]
        metrics[f"ridge.{method}.mib"] = implicit[method]["peak_mib"]
    training = json.loads(_run("examples/graph_ct_training.py"))
    for name, timing in training["median_ms"].items():
        metrics[f"training.{name}.ms"] = timing
    pipeline = _run("benchmark_results/benchmark_fdk_pipeline.py", "--case", "medium", "--case", "sparse")
    for line in pipeline.splitlines():
        case = json.loads(line)
        if "case" in case:
            metrics[f"fdk.{case['case']}.ms"] = case["median_ms"]
            metrics[f"fdk.{case['case']}.mib"] = max(case["peak_mib"])
    if "fdk.medium.ms" not in metrics or "fdk.sparse.ms" not in metrics:
        raise RuntimeError("Incomplete FDK measurements.")
    return {"runtime": runtime, "metrics": metrics}


def compare(reference, current, *, time_pct, memory_pct, memory_slack_mib):
    if reference["runtime"] != current["runtime"]:
        raise ValueError("GPU or runtime mismatch. Establish a new reference on this machine.")
    before, after = reference["metrics"], current["metrics"]
    if not before or before.keys() != after.keys():
        raise ValueError("Missing or mismatched benchmark cases.")
    if any(not math.isfinite(n) or n < 0 for n in (time_pct, memory_pct, memory_slack_mib)):
        raise ValueError("Thresholds must be finite and nonnegative.")
    regressions = []
    for k, old in before.items():
        new = after[k]
        memory = k.endswith(".mib")
        if not memory and not k.endswith(".ms"):
            raise ValueError(f"Unknown metric unit: {k}")
        if any(not math.isfinite(n) or n < 0 or (n == 0 and not memory) for n in (old, new)):
            raise ValueError(f"Invalid measurement for {k}")
        allowance = old * (memory_pct if memory else time_pct) / 100
        if memory:
            allowance = max(allowance, memory_slack_mib)
        if new > old + allowance:
            regressions.append({"metric": k, "reference": old, "current": new, "limit": old + allowance})
    return regressions


def summarize(reports):
    """Retain raw trials and use one median per metric across processes."""
    first = reports[0]
    for report in reports:
        compare(first, report, time_pct=0, memory_pct=0, memory_slack_mib=0)
    samples = [entry["metrics"] for entry in reports]
    return {"runtime": {**first["runtime"], "rounds": len(samples)},
            "metrics": {k: statistics.median(r[k] for r in samples) for k in samples[0]},
            "trials": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file, never overwrites a reference")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--rounds", type=int, default=3, help="Independent subprocess runs per benchmark")
    parser.add_argument("--time-pct", type=float, default=20)
    parser.add_argument("--memory-pct", type=float, default=10)
    parser.add_argument("--memory-slack-mib", type=float, default=2)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive.")
    if args.output.exists():
        parser.error("Choose a new output file.")
    reference = json.loads(args.baseline.read_text()) if args.baseline else None
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    result = summarize([measure() for _ in range(args.rounds)])
    changes = compare(reference if args.baseline else result, result, time_pct=args.time_pct,
                      memory_pct=args.memory_pct, memory_slack_mib=args.memory_slack_mib)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps({"result": result, "regressions": changes}, indent=2, allow_nan=False))
    if changes:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
