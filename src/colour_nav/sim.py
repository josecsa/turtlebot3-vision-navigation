"""A 2D stand-in for the Gazebo world, so the controller can be run and tested anywhere.

Same arena as the course world: a 6 x 6 m room, nine 2 x 2 m floor tiles, walls on all four
sides. The robot is a TurtleBot3 Waffle (unicycle, 0.2 m radius, the model with the camera).
The LiDAR casts 360 rays against the walls. The camera renders the floor patch in front of
the robot into a small BGR image, which goes through the same `vision.classify` as the real
camera."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from colour_nav.controller import Controller
from colour_nav.vision import Colour, classify

HALF = 3.0  # room half-size (m), walls are 0.1 m thick and centred on it
WALL_FACE = HALF - 0.05
ROBOT_RADIUS = 0.2  # Waffle footprint is 281 x 306 mm

# tile centre -> colour (row-major from +y to -y)
TILES: dict[tuple[int, int], Colour] = {
    (-2, 2): Colour.GREEN, (0, 2): Colour.RED, (2, 2): Colour.YELLOW,
    (-2, 0): Colour.BLUE, (0, 0): Colour.PURPLE, (2, 0): Colour.BLUE,
    (-2, -2): Colour.ORANGE, (0, -2): Colour.PURPLE, (2, -2): Colour.RED,
}  # fmt: skip

# BGR of the Gazebo materials
BGR = {
    Colour.RED: (0, 0, 255),
    Colour.GREEN: (0, 255, 0),
    Colour.BLUE: (255, 0, 0),
    Colour.YELLOW: (0, 255, 255),
    Colour.ORANGE: (0, 128, 255),
    Colour.PURPLE: (255, 0, 255),
}


_COLOUR_GRID = np.array([[TILES[(cx, cy)] for cx in (-2, 0, 2)] for cy in (-2, 0, 2)])  # [row=y][col=x]
_BGR_TABLE = np.array([BGR[Colour(i)] for i in range(len(Colour))], dtype=np.uint8)


def tile_at(x: float, y: float) -> Colour | None:
    if abs(x) > HALF or abs(y) > HALF:
        return None
    cx = int(np.clip(round(x / 2) * 2, -2, 2))
    cy = int(np.clip(round(y / 2) * 2, -2, 2))
    return TILES[(cx, cy)]


def _tiles_at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorised tile lookup: colour index, or -1 outside the room."""
    col = np.clip(np.floor((x + HALF) / 2).astype(int), 0, 2)
    row = np.clip(np.floor((y + HALF) / 2).astype(int), 0, 2)
    out = _COLOUR_GRID[row, col]
    return np.where((np.abs(x) > HALF) | (np.abs(y) > HALF), -1, out)


def lidar(x: float, y: float, yaw: float, n: int = 360, max_range: float = 3.5) -> np.ndarray:
    """Distance to the walls along n rays, ray i at i*360/n degrees from the heading."""
    ang = yaw + np.arange(n) * 2 * math.pi / n
    dx, dy = np.cos(ang), np.sin(ang)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 0, (WALL_FACE - x) / dx, np.where(dx < 0, (-WALL_FACE - x) / dx, np.inf))
        ty = np.where(dy > 0, (WALL_FACE - y) / dy, np.where(dy < 0, (-WALL_FACE - y) / dy, np.inf))
    r = np.minimum(tx, ty)
    return np.where(r > max_range, np.inf, r)


def camera(x: float, y: float, yaw: float, size=(32, 24), ahead=(0.15, 0.55), width=0.4) -> np.ndarray:
    """BGR image of the floor between `ahead[0]` and `ahead[1]` metres in front of the robot."""
    w, h = size
    d = ahead[1] - (ahead[1] - ahead[0]) * np.arange(h) / (h - 1)  # top row is furthest
    lat = width * (0.5 - np.arange(w) / (w - 1))
    D, LAT = np.meshgrid(d, lat, indexing="ij")
    c, s = math.cos(yaw), math.sin(yaw)
    idx = _tiles_at(x + D * c - LAT * s, y + D * s + LAT * c)
    img = np.full((h, w, 3), 128, np.uint8)  # grey outside the room
    inside = idx >= 0
    img[inside] = _BGR_TABLE[idx[inside]]
    return img


@dataclass
class RunResult:
    xy: np.ndarray  # (T, 2)
    yaw: np.ndarray
    colour: list
    avoiding: np.ndarray
    min_clearance: float  # closest the robot body came to a wall (m)
    collisions: int  # control steps with the body touching a wall
    tiles_visited: int


@dataclass
class Simulation:
    seconds: float = 600.0
    rate_hz: float = 5.0
    substeps: int = 10
    start: tuple[float, float, float] = (0.0, 0.0, 0.0)
    seed: int = 0
    controller: Controller = field(default=None)

    def run(self) -> RunResult:
        ctrl = self.controller or Controller(rate_hz=self.rate_hz, seed=self.seed)
        x, y, yaw = self.start
        dt = 1.0 / self.rate_hz
        xy, yaws, cols, avoid = [], [], [], []
        visited = set()
        for _ in range(int(self.seconds * self.rate_hz)):
            colour = classify(camera(x, y, yaw))
            v, w = ctrl.step(colour, lidar(x, y, yaw), yaw)
            for _ in range(self.substeps):  # integrate the unicycle finer than the control rate
                h = dt / self.substeps
                x += v * math.cos(yaw) * h
                y += v * math.sin(yaw) * h
                yaw = (yaw + w * h + math.pi) % (2 * math.pi) - math.pi
                x = float(np.clip(x, -WALL_FACE + ROBOT_RADIUS * 0.5, WALL_FACE - ROBOT_RADIUS * 0.5))
                y = float(np.clip(y, -WALL_FACE + ROBOT_RADIUS * 0.5, WALL_FACE - ROBOT_RADIUS * 0.5))
            xy.append((x, y))
            yaws.append(yaw)
            cols.append(ctrl.colour)
            avoid.append(ctrl.avoiding)
            visited.add((round(x / 2), round(y / 2)))
        xy = np.array(xy)
        clearance = WALL_FACE - np.abs(xy).max(axis=1) - ROBOT_RADIUS
        return RunResult(
            xy=xy,
            yaw=np.array(yaws),
            colour=cols,
            avoiding=np.array(avoid),
            min_clearance=float(clearance.min()),
            collisions=int((clearance < 0).sum()),
            tiles_visited=len(visited),
        )
