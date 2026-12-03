"""Stationary sampling for extending dead time with a fixed pulse integration window."""

import torch


_BLOCK_BATCH = 64
_PIXEL_BATCH = 4096


def _exp_wait(reference, shape, generator):
    return reference.new_empty(shape).exponential_(generator=generator)


def _next_occupied_blocks(after, occupancy, count, generator):
    """Draw nonempty blocks of one dead time, in units of that dead time."""
    rate = occupancy[:, None]
    shape = (len(occupancy), count)
    # The number of skipped empty blocks has survival exp(-rate * k).
    jumps = (_exp_wait(rate, shape, generator) / rate).floor() + 1
    index = after[:, None] + jumps.cumsum(-1)
    uniform = torch.rand(shape, dtype=rate.dtype, device=rate.device, generator=generator)
    first = -torch.log1p(uniform * torch.expm1(-rate)) / rate
    # Conditional on the first arrival, the process in its suffix is Poisson.
    last = torch.maximum(first, 1 - _exp_wait(rate, shape, generator) / rate)
    return index, first, last


def _before_boundary(index, first, exposure):
    full_blocks = exposure.floor()
    return (index < full_blocks) | ((index == full_blocks) & (first < exposure - full_blocks))


def _pulse_multiplicity(first, last, next_first, next_last, adjacent, occupancy, window, generator):
    end = first + window
    known = 1 + ((last > first) & (last < end)).long()
    length = (torch.minimum(last, end) - first).clamp_min_(0)
    # The pulse can cross one block boundary. The endpoint arrivals are
    # already known, and the interiors are Poisson conditional on them.
    next_end = end - 1
    has_next = adjacent & (next_first < next_end)
    known = known + has_next.long() + (has_next & (next_last > next_first) & (next_last < next_end)).long()
    length = length + torch.where(has_next, (torch.minimum(next_last, next_end) - next_first).clamp_min_(0), 0)
    return known + torch.poisson(occupancy * length, generator=generator).long()


def _mark_cdf(intensity):
    probabilities = intensity.double().cumsum(-1)
    total = probabilities[:, -1:]
    probabilities = probabilities[:, :-1] / torch.where(total > 0, total, 1)
    offsets = torch.arange(len(intensity), dtype=probabilities.dtype, device=intensity.device)
    # Offset each row so a search in the concatenated CDF addresses its own pixel.
    cdf = torch.cat((probabilities, torch.ones_like(total)), dim=-1) + offsets[:, None]
    return cdf.flatten(), offsets


def _mark_pulse_heights(pixel, multiplicity, cdf, offsets, indices, cutoff, generator):
    if len(indices) == 1:
        return (multiplicity * indices[0]).clamp_max_(cutoff)
    pulse = torch.arange(len(pixel), device=pixel.device).repeat_interleave(multiplicity)
    left = offsets[pixel[pulse]]
    uniform = torch.rand(len(pulse), dtype=offsets.dtype, device=offsets.device, generator=generator)
    query = torch.minimum(left + uniform, torch.nextafter(left + 1, left))
    mark = torch.searchsorted(cdf, query, right=True).remainder_(len(indices))
    height = multiplicity.new_zeros(len(pixel)).scatter_add_(0, pulse, indices[mark])
    return height.clamp_max_(cutoff)


def _sample_pixel_block(occupancy, exposure, window, generator, *, mark_intensity, indices, edges, cutoff, block_batch):
    if mark_intensity is None:
        result = torch.zeros(len(occupancy), dtype=torch.int64, device=occupancy.device)
    else:
        result = torch.zeros((len(occupancy), len(edges)), dtype=torch.int64, device=occupancy.device)
        cdf, offsets = _mark_cdf(mark_intensity)

    # A single full block precedes the exposure, including when T < dead time.
    # A negative last-arrival position means that this history block is empty.
    previous_index = torch.full_like(occupancy, -1)
    previous_last = 1 - _exp_wait(occupancy, occupancy.shape, generator) / occupancy
    leading = tuple(value[:, 0] for value in _next_occupied_blocks(previous_index, occupancy, 1, generator))
    while _before_boundary(leading[0], leading[1], exposure).any():
        following = _next_occupied_blocks(leading[0], occupancy, block_batch, generator)
        index, first, last = (torch.cat((value[:, None], batch), dim=-1) for value, batch in zip(leading, following))
        older_index = torch.cat((previous_index[:, None], index[:, :-2]), dim=-1)
        older_last = torch.cat((previous_last[:, None], last[:, :-2]), dim=-1)
        accepted = (index[:, :-1] != older_index + 1) | (first[:, :-1] >= older_last)
        accepted = accepted & _before_boundary(index[:, :-1], first[:, :-1], exposure[:, None])
        if mark_intensity is None:
            result += accepted.sum(-1)
        else:
            pixel, block = accepted.nonzero(as_tuple=True)
            if pixel.numel():
                next_block = block + 1
                adjacent = index[pixel, next_block] == index[pixel, block] + 1
                multiplicity = _pulse_multiplicity(
                    first[pixel, block], last[pixel, block], first[pixel, next_block], last[pixel, next_block],
                    adjacent, occupancy[pixel], window, generator,
                )
                height = _mark_pulse_heights(pixel, multiplicity, cdf, offsets, indices, cutoff, generator)
                channel = torch.searchsorted(edges, height, right=True) - 1
                visible = channel >= 0
                result.flatten().scatter_add_(0, (pixel * len(edges) + channel.clamp_min(0)), visible.long())
        previous_index, previous_last = index[:, -2], last[:, -2]
        leading = tuple(value[:, -1] for value in following)
    return result


def sample_paralyzable(incident, dead_fraction, window, generator, *, mark_intensity=None, indices=None, edges=None):
    """Sample triggers or integrate their correlated height marks.

    Only the first photon of a dead-time-length block can trigger. To
    accept it, compare its position with the last photon of the preceding
    block. Independent empty blocks are skipped by geometric jumps.
    """
    exposure = dead_fraction.reciprocal().expand_as(incident).reshape(-1)
    occupancy = (incident.double() * dead_fraction).reshape(-1)
    if (exposure >= 2**53 - _BLOCK_BATCH).any():
        raise ValueError("Exposure/dead-time ratio exceeds the paralyzable sampler's integer range.")
    if mark_intensity is None:
        result = torch.zeros(incident.numel(), dtype=torch.float64, device=incident.device)
        output_shape = incident.shape
        cutoff = 0
    else:
        result = incident.new_zeros((incident.numel(), len(edges)))
        output_shape = (*incident.shape, len(edges))
        mark_intensity = mark_intensity.reshape(incident.numel(), -1)
        cutoff = int(edges[-1])

    valid_pixels = (occupancy > 0).nonzero().flatten()
    for pixel in valid_pixels.split(_PIXEL_BATCH):
        if not pixel.numel():
            continue
        duration = exposure[pixel]
        block_batch = min(_BLOCK_BATCH, int(duration.max().ceil()))
        result[pixel] = _sample_pixel_block(
            occupancy[pixel], duration, window, generator, mark_intensity=None if mark_intensity is None else mark_intensity[pixel],
            indices=indices, edges=edges, cutoff=cutoff, block_batch=block_batch,
        ).to(result.dtype)
    return result.reshape(output_shape)
