import math

import numpy as np

from colour_nav.behaviours import Drive, Executor, Turn, purple, yaw_from_quaternion
from colour_nav.controller import MAX_V, Controller
from colour_nav.sim import Simulation
from colour_nav.vision import Colour


def test_yaw_from_quaternion():
    for yaw in (-3.0, -1.2, 0.0, 0.7, 2.9):
        q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        assert abs(yaw_from_quaternion(*q) - yaw) < 1e-12


def test_purple_alternates_forward_and_back():
    ex = Executor(purple())
    v = [ex.step(t * 0.2, 0.0)[0] for t in range(25)]  # 5 s
    assert v[:15] == [0.1] * 15 and v[15:23] == [-0.1] * 8 and v[23] == 0.1


def test_turn_is_closed_on_yaw_and_counts_full_spins():
    ex = Executor(iter([Turn(2 * math.pi), Drive(0.1, 0.0, 1.0)]))
    yaw, t = 0.0, 0.0
    for _ in range(200):
        v, w = ex.step(t, (yaw + math.pi) % (2 * math.pi) - math.pi)
        if v > 0:
            break
        yaw += w * 0.2
        t += 0.2
    assert v == 0.1
    assert abs(yaw - 2 * math.pi) < math.radians(6)


def test_speed_ramp_resets_on_colour_change():
    c = Controller()
    clear = np.full(360, 3.0)
    for _ in range(30):
        v, _ = c.step(Colour.PURPLE, clear, 0.0)
    assert c.speed == 2.0 and v == min(MAX_V, 0.2)
    c.step(Colour.GREEN, clear, 0.0)
    assert c.speed < 1.1


def test_safety_preempts_behaviour():
    c = Controller()
    blocked = np.full(360, 3.0)
    blocked[:5] = 0.2
    v, w = c.step(Colour.PURPLE, blocked, 0.0)
    assert v == 0 and w != 0 and c.avoiding


def test_ten_minutes_without_collisions():
    r = Simulation(seconds=600, start=(1.0, -1.5, 0.3), seed=1).run()
    assert r.collisions == 0
    assert r.tiles_visited >= 5
    assert r.avoiding.mean() < 0.25
