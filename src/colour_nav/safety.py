"""LiDAR collision avoidance. The 360-sample scan is split into four sectors; when the front
sector sees something inside the stop distance, the colour behaviour is suspended and the
robot turns on the spot towards the more open side."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_RANGE = 3.5  # m, LDS-01 limit; inf readings are clipped to it


@dataclass
class Sectors:
    front: np.ndarray
    left: np.ndarray
    back: np.ndarray
    right: np.ndarray


def split(ranges: np.ndarray, half_front_deg: int = 30) -> Sectors:
    """Sample i is at i degrees counter-clockwise from the robot's heading."""
    r = np.asarray(ranges, dtype=float).copy()
    r[np.isinf(r)] = MAX_RANGE
    r[np.isnan(r)] = 0.0  # no return: assume the worst
    n = len(r)
    deg = np.arange(n) * 360.0 / n
    front = (deg < half_front_deg) | (deg >= 360 - half_front_deg)
    left = (deg >= half_front_deg) & (deg < 145)
    back = (deg >= 145) & (deg < 235)
    right = (deg >= 235) & (deg < 360 - half_front_deg)
    return Sectors(r[front], r[left], r[back], r[right])


@dataclass
class Avoidance:
    """Turn on the spot when the front sector is inside `stop_distance`, and keep turning the
    same way until it is clear beyond `clear_distance`. The hysteresis and the fixed direction
    stop the robot from chattering between turning and driving back into the wall."""

    stop_distance: float = 0.45  # 0.4 m plus 5 cm LiDAR error
    clear_distance: float = 0.7
    turn_rate: float = 0.8  # rad/s
    _direction: float = 0.0  # 0 when not avoiding

    @property
    def active(self) -> bool:
        return self._direction != 0.0

    def command(self, ranges: np.ndarray) -> tuple[float, float] | None:
        """(v, w) that overrides the behaviour, or None when the way ahead is clear."""
        s = split(ranges)
        front = s.front.min()
        if self.active and front >= self.clear_distance:
            self._direction = 0.0
        elif not self.active and front < self.stop_distance:
            self._direction = 1.0 if s.left.mean() >= s.right.mean() else -1.0
        if not self.active:
            return None
        return 0.0, self._direction * self.turn_rate
