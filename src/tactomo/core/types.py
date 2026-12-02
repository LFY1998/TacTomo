"""Shared data types used at imaging system boundaries."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

TensorType = np.ndarray | torch.Tensor
OutputFormat = Literal["numpy", "torch"]
