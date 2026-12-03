"""Poisson maximum-likelihood expectation maximization for count operators."""

from collections.abc import Callable

import torch


def poisson_mlem(
    transport: Callable[..., torch.Tensor],
    observed: torch.Tensor,
    estimate: torch.Tensor,
    background: torch.Tensor,
    sensitivity: torch.Tensor,
    iterations: int,
    *,
    validate_initial_prediction: Callable[[torch.Tensor], None],
) -> torch.Tensor:
    """Update validated inputs using the transport and its matched transpose."""
    detectable = sensitivity > 0
    estimate = torch.where(detectable, estimate, 0.0)
    normalization = torch.where(detectable, sensitivity, 1.0)
    for iteration in range(iterations):
        predicted = transport(estimate) + background
        if iteration == 0:
            validate_initial_prediction(predicted)
        positive = predicted > 0
        safe_prediction = torch.where(positive, predicted, 1.0)
        ratio = torch.where(positive, observed / safe_prediction, 0.0)
        estimate = estimate * (transport(ratio, transpose=True) / normalization)
    return estimate
