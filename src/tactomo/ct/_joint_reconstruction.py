"""Memory-bounded projected gradient descent for the spectral CT readout."""

import torch


def _gradient_at(objective, image):
    with torch.enable_grad():
        image = image.detach().requires_grad_()
        loss = objective(image)
        gradient, = torch.autograd.grad(loss, image)
    return loss.detach(), gradient


@torch.no_grad()
def fit_nonnegative_image(objective, initial, iterations):
    """Use a spectral step estimate and accept only projected descent steps."""
    current = initial
    previous = None
    previous_gradient = None
    step = None
    for _ in range(iterations):
        loss, gradient = _gradient_at(objective, current)
        if not bool(torch.isfinite(loss) & torch.isfinite(gradient).all()):
            raise ValueError("Joint spectral reconstruction reached nonfinite readout residuals or gradients.")
        if previous is None:
            peak = float(gradient.abs().amax())
            if peak == 0:
                break
            step = 0.1 / peak
        else:
            displacement = current - previous
            curvature = (displacement * (gradient - previous_gradient)).sum()
            if float(curvature) > 0:
                proposal = float(displacement.square().sum() / curvature)
                step = min(4 * step, max(step / 4, proposal))

        # The directional decrease is computed after the nonnegative projection.
        for _ in range(16):
            candidate = (current - step * gradient).clamp_min_(0)
            direction = candidate - current
            decrease = (gradient * direction).sum()
            if float(decrease) >= 0:
                return current
            target = loss + 1e-4 * decrease
            if bool(objective(candidate) <= target):
                previous, current = current, candidate
                previous_gradient = gradient
                break
            step *= 0.5
        else:
            break
    return current
