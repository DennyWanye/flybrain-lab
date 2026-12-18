"""Only this virtual sensor and the independent scorer have world coordinates."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from .world import HOVER

# One horizontal slice through a virtual pinhole depth image at flight height.
ANGLES = np.arctan(np.linspace(-np.tan(np.deg2rad(50)), np.tan(np.deg2rad(50)), 81))
RANGE = 1.55
RADIUS = 0.10
TICKS = 240
BOUNDS = (-0.60, -1.25, 2.10, 1.25)


def depth(xy, angle, boxes):
    directions = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    directions = np.where(abs(directions) < 1e-10, 1e-10, directions)
    a = (boxes[:, None, :2] - xy) / directions
    b = (boxes[:, None, 2:] - xy) / directions
    enter = np.maximum(np.minimum(a, b).max(2), 0.0)
    leave = np.maximum(a, b).min(2)
    return np.where(leave >= enter, enter, np.inf).min(0)


def walls():
    l, b, r, t = BOUNDS
    return [
        [l - 0.05, b, l, t],
        [r, b, r + 0.05, t],
        [l, b - 0.05, r, b],
        [l, t, r, t + 0.05],
    ]


@dataclass
class Room:
    key: int
    kind: int
    boxes: np.ndarray
    goal: np.ndarray
    mass: float
    motion: np.ndarray
    noise: np.ndarray
    images: np.ndarray
    drops: np.ndarray
    beacon_noise: np.ndarray

    def geometry(self, tick):
        if self.kind != 3:
            return self.boxes
        return np.vstack([self.boxes, self.motion[tick]])

    def image(self, actual, k):
        boxes = self.geometry(k * 12)
        d = depth(actual[:2], ANGLES + actual[8], boxes)
        pixels = np.where(
            (d > RANGE) | self.drops[k], np.nan, np.clip(d + self.images[k], 0, RANGE)
        )
        marker = None
        if self.kind == 4:
            delta = self.goal[:2] - actual[:2]
            s, c = sin(actual[8]), cos(actual[8])
            local = delta @ np.array([[c, -s], [s, c]])
            length = np.linalg.norm(local)
            if (
                length < RANGE
                and abs(np.arctan2(local[1], local[0])) <= ANGLES[-1]
                and depth(
                    actual[:2], np.array([np.arctan2(delta[1], delta[0])]), boxes
                )[0]
                > length
            ):
                marker = local + self.beacon_noise[k]
        return pixels, marker

    def clearances(self, path, k):
        # A circular body and rectangles at the same altitude, measured at 120 Hz.
        pts = path[:, None, :2]

        def squared(b):
            sep = np.maximum(np.maximum(b[..., :2] - pts, pts - b[..., 2:]), 0.0)
            return np.sum(sep * sep, axis=-1).min(1)

        d = squared(self.boxes)
        if self.kind == 3:
            d = np.minimum(d, squared(self.motion[k * 12 + 1 : k * 12 + 13, None]))
        return np.sqrt(d) - RADIUS


def generate(i, trial=False):
    kind = i % 5
    key = (1700000 if trial else 1800000) + i
    rng = np.random.default_rng(key)
    rects = walls()
    goal = np.array([rng.choice([1.2, 1.4, 1.6]), rng.choice([-0.2, 0, 0.2]), 1.0, 0.0])
    goal[:2] += rng.uniform(-0.03, 0.03, 2)
    sign = rng.choice([-1, 1])
    center = rng.uniform(0.57, 0.79)
    motion = np.empty((0, 4))
    if kind == 1:
        # Desk and chair footprints, with a guaranteed wide side passage.
        offset = rng.uniform(-0.13, 0.13)
        rects += [
            [center - 0.14, offset - 0.20, center + 0.14, offset + 0.20],
            [1.02, 0.53 * sign - 0.12, 1.24, 0.53 * sign + 0.12],
        ]
    elif kind == 2:
        mid = sign * rng.uniform(0.11, 0.29)
        half = rng.uniform(0.235, 0.345)
        rects += [[0.48, -1.25, 0.97, mid - half], [0.48, mid + half, 0.97, 1.25]]
    elif kind == 3:
        ts = np.arange(TICKS * 12 + 1) / 120
        y = sign * 1.03 * np.sin((ts - rng.uniform(2.2, 4.8)) * rng.uniform(0.46, 0.78))
        motion = np.column_stack(
            [
                np.full_like(ts, center - 0.085),
                y - 0.085,
                np.full_like(ts, center + 0.085),
                y + 0.085,
            ]
        )
    elif kind == 4:
        # Hide a marker behind a partition. Its coordinates never go to the planner.
        goal[0] = rng.uniform(1.22, 1.57)
        goal[1] = sign * rng.uniform(0.22, 0.55)
        rects += [
            [0.54, -0.33, 0.71, 0.33],
            [1.06, -1.1, 1.28, -0.85],
            [0.98, 0.85, 1.24, 1.11],
        ]
    noise = rng.standard_normal((2 * TICKS + 12, 9)) * [
        0.012,
        0.012,
        0.01,
        0.006,
        0.002,
        0.002,
        0.004,
        0.004,
        0.004,
    ]
    noise[:, :2] += rng.uniform(-0.004, 0.004, 2)
    return Room(
        key,
        kind,
        np.array(rects),
        goal,
        rng.uniform(1.29, 1.31),
        motion,
        noise,
        rng.normal(0, 0.018, (TICKS, len(ANGLES))),
        rng.random((TICKS, len(ANGLES))) < 0.08,
        rng.normal(0, 0.018, (TICKS, 2)),
    )


class Odometry:
    """Estimated displacement from measured velocities, with no global pose fix."""

    def __init__(self):
        self.xy = np.zeros(2)
        self.last = np.zeros(2)
        self.forces = np.full(4, HOVER)

    def update(self, velocity, height, attitude, rates, motor, eps):
        v = velocity + eps[:3]
        self.xy += 0.025 * (self.last + v[:2])
        self.last = v[:2]
        self.forces = motor + (self.forces - motor) * np.exp(-0.05 / 0.03)
        return np.array(
            [
                *self.xy,
                height + eps[3],
                *(v),
                *(attitude + eps[4:7]),
                *(rates + [eps[7], eps[8], eps[7]]),
                *self.forces,
            ]
        )
