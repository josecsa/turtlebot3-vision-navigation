import math

import numpy as np
import pytest

from colour_nav.safety import Avoidance, split
from colour_nav.sim import BGR, camera
from colour_nav.vision import Colour, classify


@pytest.mark.parametrize("colour", list(Colour))
def test_each_gazebo_colour_is_recognised(colour):
    assert classify(np.full((24, 32, 3), BGR[colour], np.uint8)) == colour


def test_largest_blob_wins():
    img = np.zeros((40, 40, 3), np.uint8)
    img[:, :25] = BGR[Colour.BLUE]
    img[:, 25:] = BGR[Colour.YELLOW]
    assert classify(img) == Colour.BLUE


def test_no_colour_on_grey():
    assert classify(np.full((24, 32, 3), 128, np.uint8)) is None


def test_camera_sees_the_tile_ahead():
    assert classify(camera(0.0, 0.0, 0.0)) == Colour.PURPLE  # centre tile
    assert classify(camera(0.8, 0.0, 0.0)) == Colour.BLUE  # looking into the east tile


def test_scan_sectors_and_cleaning():
    r = np.full(360, 2.0)
    r[0] = np.inf
    r[90] = np.nan
    s = split(r)
    assert len(s.front) == 60 and len(s.left) == 115 and len(s.back) == 90 and len(s.right) == 95
    assert s.front.max() == 3.5 and s.left.min() == 0.0


def test_avoidance_turns_to_the_open_side_with_hysteresis():
    av = Avoidance()
    r = np.full(360, 3.0)
    assert av.command(r) is None
    r[:10] = 0.3  # wall just ahead
    r[30:145] = 0.5  # left is cramped
    v, w = av.command(r)
    assert v == 0 and w < 0  # turns right
    r[:10] = 0.6  # past stop distance but not yet clear: keep turning the same way
    assert av.command(r)[1] < 0
    r[:10] = 3.0
    assert av.command(r) is None and not av.active


def test_inf_range_is_not_an_obstacle():
    assert Avoidance().command(np.full(360, math.inf)) is None
