"""The six colour behaviours as generators of motion primitives.

Each behaviour is an endless generator yielding `Drive` (fixed v, w for a time) or `Turn`
(rotate by an angle, closed on the measured yaw). An `Executor` plays the primitives one
control tick at a time, so nothing blocks: the safety layer can preempt any tick.

Motions (from the original course report):

- red: zigzag, short forward legs with alternating 45 degree turns (the first one half size)
- green: forward legs with 90 degree turns in the order left, right, right, left
- blue: forward leg, then turn to a random heading
- yellow: alternating arcs (the first one half length)
- orange: like green, with a full 360 degree spin after every forward leg
- purple: forward and back, longer forward
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Union

import numpy as np

from colour_nav.vision import Colour


@dataclass(frozen=True)
class Drive:
    v: float  # m/s, before the speed ramp
    w: float  # rad/s
    seconds: float


@dataclass(frozen=True)
class Turn:
    angle: float  # rad, positive = counter-clockwise
    rate: float = 0.5  # rad/s


Primitive = Union[Drive, Turn]


def red() -> Iterator[Primitive]:
    side = 1
    yield Turn(side * math.pi / 8)
    while True:
        yield Drive(0.05, 0.0, 3.0)
        side = -side
        yield Turn(side * math.pi / 4)


def green() -> Iterator[Primitive]:
    while True:
        for side in (1, -1, -1, 1):
            yield Drive(0.1, 0.0, 3.0)
            yield Turn(side * math.pi / 2)


def blue(rng: np.random.Generator) -> Iterator[Primitive]:
    while True:
        yield Drive(0.25, 0.0, 2.0)
        yield Turn(float(rng.uniform(-math.pi, math.pi)))


def yellow() -> Iterator[Primitive]:
    yield Drive(0.05, 0.2, 1.5)
    side = -1
    while True:
        yield Drive(0.05, side * 0.2, 3.0)
        side = -side


def orange() -> Iterator[Primitive]:
    while True:
        for side in (1, 1, -1, -1):
            yield Drive(0.1, 0.0, 3.0)
            yield Turn(2 * math.pi, rate=0.8)
            yield Turn(side * math.pi / 2)


def purple() -> Iterator[Primitive]:
    while True:
        yield Drive(0.1, 0.0, 3.0)
        yield Drive(-0.1, 0.0, 1.5)


def behaviour_for(colour: Colour, rng: np.random.Generator) -> Iterator[Primitive]:
    return {
        Colour.RED: red,
        Colour.GREEN: green,
        Colour.BLUE: lambda: blue(rng),
        Colour.YELLOW: yellow,
        Colour.ORANGE: orange,
        Colour.PURPLE: purple,
    }[colour]()


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Executor:
    """Plays a primitive stream. `step` is called at the control rate with the elapsed active
    time and the measured yaw, and returns (v, w)."""

    TURN_TOLERANCE = math.radians(2.0)

    def __init__(self, primitives: Iterator[Primitive]):
        self._it = primitives
        self._current: Primitive | None = None
        self._started = 0.0
        self._turned = 0.0
        self._last_yaw: float | None = None

    def _next(self, t: float) -> None:
        self._current = next(self._it)
        self._started = t
        self._turned = 0.0

    def resync(self, yaw: float) -> None:
        """Forget the rotation since the last step (e.g. made by the safety layer), so it does
        not count towards the current turn."""
        self._last_yaw = yaw

    def step(self, t: float, yaw: float) -> tuple[float, float]:
        if self._last_yaw is not None:
            self._turned += wrap(yaw - self._last_yaw)  # accumulate, so 360 degree spins work
        self._last_yaw = yaw
        if self._current is None:
            self._next(t)
        for _ in range(8):  # skip primitives that finish immediately
            p = self._current
            if isinstance(p, Drive):
                if t - self._started < p.seconds:
                    return p.v, p.w
            else:
                remaining = p.angle - self._turned
                if abs(remaining) > self.TURN_TOLERANCE:
                    rate = min(p.rate, max(0.15, abs(remaining) * 2))  # slow down near the target
                    return 0.0, math.copysign(rate, remaining)
            self._next(t)
        return 0.0, 0.0


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Heading from an odometry quaternion. (The 2022 code used pi * w, which is only
    monotonic over half a turn and not an angle.)"""
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
