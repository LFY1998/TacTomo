"""Geometry and timing for two-dimensional pulse-echo imaging."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Sequence


def _finite(name, value, *, positive=False):
    if (
        isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        or (positive and value <= 0)
    ):
        requirement = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be a {requirement} real number.")
    return float(value)


def _pair(name, values):
    try:
        pair = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain exactly two values.") from exc
    if len(pair) != 2:
        raise ValueError(f"{name} must contain exactly two values.")
    return pair


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _positions(name, values):
    try:
        positions = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain at least one (x, z) coordinate.") from exc
    if not positions:
        raise ValueError(f"{name} must contain at least one (x, z) coordinate.")
    return tuple(tuple(_finite(name, v) for v in _pair(name, coordinate)) for coordinate in positions)


def _receive_delay(values, count):
    if values is None:
        return None
    try:
        delay = tuple(_finite("receive_delay", value) for value in values)
    except TypeError as exc:
        raise ValueError("receive_delay must provide one delay in seconds per receive channel.") from exc
    if len(delay) != count:
        raise ValueError("receive_delay must provide one delay in seconds per receive channel.")
    return delay


def _grid(shape, spacing, origin):
    height, width = (_positive_integer("image_shape", n) for n in _pair("image_shape", shape))
    dz, dx = (_finite("pixel_spacing", d, positive=True) for d in _pair("pixel_spacing", spacing))
    source = origin if origin is not None else (-(width - 1) * dx * 0.5, 0.0)
    x0, z0 = (_finite("image_origin", v) for v in _pair("image_origin", source))
    if not math.isfinite(x0 + (width - 1) * dx) or not math.isfinite(z0 + (height - 1) * dz):
        raise ValueError("Image coordinates must be finite.")
    return (height, width), (dz, dx), (x0, z0)


def _check_recording_window(origin, sample_rate, count):
    if not math.isfinite(origin + (count - 1) / sample_rate):
        raise ValueError("Recording times must be finite.")


@dataclass(frozen=True, kw_only=True)
class PulseEchoGeometry:
    """A transverse grid, per-element locations, and fixed acquisition clock.

    Element positions and image origin use (x, z) coordinates in meters.
    Image shape and spacing follow (z, x). The image origin is the center of
    pixel (0, 0), and the default centers X and starts Z at zero.
    Positive receive delays describe echoes appearing later in the RF data.
    """

    image_shape: tuple[int, int]
    pixel_spacing: tuple[float, float]
    transmit_positions: Sequence[tuple[float, float]]
    sample_rate: float
    n_samples: int
    receive_positions: Sequence[tuple[float, float]] | None = None
    sound_speed: float = 1540.0
    image_origin: tuple[float, float] | None = None
    time_origin: float = 0.0
    receive_delay: Sequence[float] | None = None

    def __post_init__(self):
        shape, spacing, origin = _grid(self.image_shape, self.pixel_spacing, self.image_origin)
        tx = _positions("transmit_positions", self.transmit_positions)
        rx = tx if self.receive_positions is None else _positions("receive_positions", self.receive_positions)
        sample_rate = _finite("sample_rate", self.sample_rate, positive=True)
        sound_speed = _finite("sound_speed", self.sound_speed, positive=True)
        count = _positive_integer("n_samples", self.n_samples)
        time_origin = _finite("time_origin", self.time_origin)
        _check_recording_window(time_origin, sample_rate, count)

        object.__setattr__(self, "image_shape", shape)
        object.__setattr__(self, "pixel_spacing", spacing)
        object.__setattr__(self, "transmit_positions", tx)
        object.__setattr__(self, "receive_positions", rx)
        object.__setattr__(self, "sample_rate", sample_rate)
        object.__setattr__(self, "sound_speed", sound_speed)
        object.__setattr__(self, "n_samples", count)
        object.__setattr__(self, "image_origin", origin)
        object.__setattr__(self, "time_origin", time_origin)
        object.__setattr__(self, "receive_delay", _receive_delay(self.receive_delay, len(rx)))

    @property
    def measurement_shape(self) -> tuple[int, int, int]:
        return len(self.transmit_positions), len(self.receive_positions), self.n_samples


@dataclass(frozen=True, kw_only=True)
class PlaneWaveGeometry:
    """Cartesian image grid and ordered plane-wave channel acquisition.

    Angles are radians from +Z toward +X. Time zero is when the transmitted
    plane passes (0, 0), with a configurable first sample time per angle.
    Positions are (x, z) in meters and image axes are (z, x).
    Receive delay is a per-channel offset in seconds, shared across firings.
    Positive values describe echoes appearing later in the RF data.
    """

    image_shape: tuple[int, int]
    pixel_spacing: tuple[float, float]
    transmit_angles: Sequence[float]
    receive_positions: Sequence[tuple[float, float]]
    sample_rate: float
    n_samples: int
    sound_speed: float = 1540.0
    image_origin: tuple[float, float] | None = None
    time_origin: float | Sequence[float] = 0.0
    receive_delay: Sequence[float] | None = None

    def __post_init__(self):
        shape, spacing, origin = _grid(self.image_shape, self.pixel_spacing, self.image_origin)
        try:
            angles = tuple(_finite("transmit_angles", value) for value in self.transmit_angles)
        except TypeError as exc:
            raise ValueError("transmit_angles must be a nonempty sequence of angles in radians.") from exc
        if not angles or any(abs(value) >= math.pi / 2 for value in angles):
            raise ValueError("transmit_angles must lie strictly between -pi/2 and pi/2 radians.")
        rx = _positions("receive_positions", self.receive_positions)
        sample_rate = _finite("sample_rate", self.sample_rate, positive=True)
        sound_speed = _finite("sound_speed", self.sound_speed, positive=True)
        count = _positive_integer("n_samples", self.n_samples)
        value = self.time_origin
        if isinstance(value, Real):
            origins = (_finite("time_origin", value),) * len(angles)
        else:
            try:
                origins = tuple(_finite("time_origin", time) for time in value)
            except TypeError as exc:
                raise ValueError("time_origin must be a single time or a sequence with one time per transmit angle.") from exc
            if len(origins) != len(angles):
                raise ValueError("time_origin must have one time per transmit angle.")
        for time in origins:
            _check_recording_window(time, sample_rate, count)

        object.__setattr__(self, "image_shape", shape)
        object.__setattr__(self, "pixel_spacing", spacing)
        object.__setattr__(self, "image_origin", origin)
        object.__setattr__(self, "transmit_angles", angles)
        object.__setattr__(self, "receive_positions", rx)
        object.__setattr__(self, "sample_rate", sample_rate)
        object.__setattr__(self, "sound_speed", sound_speed)
        object.__setattr__(self, "n_samples", count)
        object.__setattr__(self, "time_origin", origins)
        object.__setattr__(self, "receive_delay", _receive_delay(self.receive_delay, len(rx)))

    @property
    def measurement_shape(self) -> tuple[int, int, int]:
        return len(self.transmit_angles), len(self.receive_positions), self.n_samples
