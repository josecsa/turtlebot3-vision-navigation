"""Arbitration: LiDAR safety first, then the behaviour of the colour under the robot, with
the original speed ramp (the linear speed grows by 5% per control step up to 2x, and resets
whenever the colour changes)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from colour_nav.behaviours import Executor, behaviour_for
from colour_nav.safety import Avoidance
from colour_nav.vision import Colour

MAX_V = 0.26  # TurtleBot3 Waffle limits
MAX_W = 1.82


@dataclass
class Controller:
    rate_hz: float = 5.0
    ramp_step: float = 0.05
    ramp_max: float = 2.0
    avoidance: Avoidance = field(default_factory=Avoidance)
    resync_after_avoidance: bool = True
    seed: int = 0

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)
        self.colour: Colour | None = None
        self._executor: Executor | None = None
        self._active_t = 0.0
        self.speed = 1.0
        self.avoiding = False

    def step(self, colour: Colour | None, ranges: np.ndarray, yaw: float) -> tuple[float, float]:
        if colour is not None and colour != self.colour:
            self.colour = colour
            self._executor = Executor(behaviour_for(colour, self._rng))
            self._active_t = 0.0
            self.speed = 1.0

        override = self.avoidance.command(ranges)
        was_avoiding, self.avoiding = self.avoiding, override is not None
        if override is not None:
            return override  # behaviour clock is paused while avoiding
        if self._executor is None:
            return 0.0, 0.0
        if was_avoiding and self.resync_after_avoidance:
            self._executor.resync(yaw)

        v, w = self._executor.step(self._active_t, yaw)
        self._active_t += 1.0 / self.rate_hz
        self.speed = min(self.ramp_max, self.speed + self.ramp_step)
        return float(np.clip(v * self.speed, -MAX_V, MAX_V)), float(np.clip(w, -MAX_W, MAX_W))
