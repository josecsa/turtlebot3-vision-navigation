"""Floor colour from the robot camera: HSV thresholds, and the colour with the largest blob
wins. When the robot straddles several tiles, the one that fills most of the view decides."""

from __future__ import annotations

from enum import IntEnum

import cv2
import numpy as np


class Colour(IntEnum):
    RED = 0
    GREEN = 1
    BLUE = 2
    YELLOW = 3
    ORANGE = 4
    PURPLE = 5


# OpenCV HSV ranges (H in 0-179), tuned on the Gazebo materials.
HSV_RANGES: dict[Colour, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    Colour.RED: ((0, 155, 84), (10, 255, 255)),
    Colour.GREEN: ((60, 52, 72), (102, 255, 255)),
    Colour.BLUE: ((103, 80, 2), (126, 255, 255)),
    Colour.YELLOW: ((20, 100, 100), (30, 255, 255)),
    Colour.ORANGE: ((11, 100, 20), (19, 255, 255)),
    Colour.PURPLE: ((145, 155, 70), (153, 255, 255)),
}


def colour_areas(image_bgr: np.ndarray) -> dict[Colour, float]:
    """Area in pixels of the largest blob of each colour."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    areas = {}
    for colour, (lo, hi) in HSV_RANGES.items():
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas[colour] = max((cv2.contourArea(c) for c in contours), default=0.0)
    return areas


def classify(image_bgr: np.ndarray, min_area: float = 50.0) -> Colour | None:
    """The dominant floor colour, or None when no colour covers `min_area` pixels."""
    areas = colour_areas(image_bgr)
    colour = max(areas, key=areas.get)
    return colour if areas[colour] >= min_area else None
