"""Keep CUDA counting draws independent of other random draws."""

import torch


def independent_count_generator(reference: torch.Tensor, generator: torch.Generator | None) -> torch.Generator | None:
    """Return a separately seeded generator for a CUDA counting draw."""
    if not reference.is_cuda:
        return generator
    # CUDA Poisson and binomial kernels reserve a fixed Philox offset even
    # though their rejection samplers consume a variable number of values.
    # Reuse of that stream can correlate counting and electronic noise.
    seed = torch.empty((), dtype=torch.int64, device=reference.device).random_(generator=generator).item()
    return torch.Generator(device=reference.device).manual_seed(seed)
