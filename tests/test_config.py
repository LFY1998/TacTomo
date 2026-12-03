from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import FBPConfig, FDKConfig, FilterType, OSSARTConfig


def test_execution_config_normalizes_device_and_is_immutable():
    defaults = ExecutionConfig()
    assert defaults.device is None
    config = replace(defaults, device="cuda:2", differentiable=True)
    assert config.device == torch.device("cuda:2")
    assert config.output == "torch"
    with pytest.raises(FrozenInstanceError):
        config.differentiable = False


@pytest.mark.parametrize(
    ("settings", "error", "match"),
    [
        ({"device": "cuda:-1"}, ValueError, "Invalid PyTorch device"),
        ({"device": "cpu:wrong"}, ValueError, "Invalid PyTorch device"),
        ({"device": 0}, TypeError, "device must be"),
        ({"output": "list"}, ValueError, "output must be"),
        ({"differentiable": True, "output": "numpy"}, ValueError, "requires output"),
        ({"differentiable": "false"}, TypeError, "differentiable must be a bool"),
        ({"copy_input": True}, TypeError, "unexpected keyword argument 'copy_input'"),
    ],
)
def test_execution_config_rejects_invalid_settings(settings, error, match):
    with pytest.raises(error, match=match):
        ExecutionConfig(**settings)


def test_execution_config_resolves_only_supported_devices():
    config = ExecutionConfig(device="mps")
    assert config.device == torch.device("mps")
    with pytest.raises(ValueError, match="unsupported"):
        config.resolve_device()


@pytest.mark.parametrize("config_type", [FBPConfig, FDKConfig])
def test_analytical_config_normalizes_filter_strings(config_type):
    assert config_type().filter_type is FilterType.RAMP
    assert config_type("hann").filter_type is FilterType.HANN
    assert config_type(" Shepp_Logan ").filter_type is FilterType.SHEPP_LOGAN
    assert config_type(FilterType.HAMMING).filter_type is FilterType.HAMMING
    with pytest.raises(ValueError, match="Unknown filter type .* ramp.*hann"):
        config_type("unknown")


def test_ossart_config_accepts_numpy_scalars():
    config = OSSARTConfig(
        n_subsets=np.int64(4), shuffle_seed=np.int32(12), tolerance=np.float32(0)
    )
    assert type(config.n_subsets) is int
    assert type(config.shuffle_seed) is int
    assert type(config.tolerance) is float


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("target_subset_size", False, ValueError),
        ("tolerance", True, ValueError),
        ("relaxation_decay", float("inf"), ValueError),
        ("relaxation_min", float("nan"), ValueError),
        ("shuffle_subsets", "false", TypeError),
        ("shuffle_seed", 12.5, ValueError),
        ("shuffle_seed", True, ValueError),
    ],
)
def test_ossart_config_rejects_invalid_settings(field, value, error):
    with pytest.raises(error, match=field):
        OSSARTConfig(**{field: value})
