"""The performance check refuses incomparable hosts, samples or partial reports."""

import runpy
from pathlib import Path

import pytest


def test_regression_comparison():
    tools = Path(__file__).resolve().parents[1] / "tools"
    compare = runpy.run_path(str(tools / "check_gpu_regression.py"))["compare"]
    options = dict(time_pct=20, memory_pct=10, memory_slack_mib=2)
    reference = dict(runtime={"uuid": "a"}, metrics={"solver.ms": 1, "solver.mib": 0.2})
    current = dict(runtime={"uuid": "a"}, metrics={"solver.ms": 1.15, "solver.mib": 2})
    assert not compare(reference, current, **options)
    current["metrics"] = {"solver.ms": 1.5, "solver.mib": 3}
    assert len(compare(reference, current, **options)) == 2
    for wrong in (dict(current, runtime={"uuid": "b"}), dict(current, metrics={}),
                  dict(current, metrics={"solver.ms": float("nan"), "solver.mib": 0.01})):
        with pytest.raises(ValueError):
            compare(reference, wrong, **options)


def test_median_and_independent_samples():
    script = Path(__file__).resolve().parents[1] / "tools" / "check_gpu_regression.py"
    summarize = runpy.run_path(str(script))["summarize"]
    samples = [dict(runtime={"uuid": "a"}, metrics={"mri.ms": t}) for t in (1.1, 3, 1.2)]
    report = summarize(samples)
    assert report["metrics"]["mri.ms"] == 1.2 and len(report["trials"]) == 3
    assert report["runtime"]["rounds"] == 3
    samples[1]["runtime"]["uuid"] = "b"
    with pytest.raises(ValueError, match="mismatch"):
        summarize(samples)
