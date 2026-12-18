"""Shared online planner. No room geometry, labels, true position or future motion."""

from collections import deque
from heapq import heappop, heappush
from math import cos, sin

import numpy as np
from scipy.ndimage import distance_transform_edt

from .room_sensor import ANGLES


def waypoint(p, target, points):
    # Build a local 10 cm grid from recent visible surfaces only.
    shift = np.array([10, 16])
    grid = np.ones((36, 33), bool)
    if len(points):
        ij = np.rint(points * 10).astype(int) + shift
        ij = ij[((ij >= 0) & (ij < grid.shape)).all(1)]
        grid[ij[:, 0], ij[:, 1]] = False
    d = distance_transform_edt(grid)
    root = tuple(
        np.clip(np.rint(p * 10).astype(int) + shift, 0, np.subtract(grid.shape, 1))
    )
    end = tuple(
        np.clip(np.rint(target * 10).astype(int) + shift, 0, np.subtract(grid.shape, 1))
    )
    if root == end:
        return target.copy()
    q = [(0, 0, root)]
    parent = {root: None}
    seen = {root: 0.0}
    while q:
        _, cost, node = heappop(q)
        if node == end:
            break
        if cost > seen[node]:
            continue
        for dx, dy in ((1, 0), (0, 1), (0, -1), (-1, 0)):
            v = (node[0] + dx, node[1] + dy)
            if not (0 <= v[0] < 36 and 0 <= v[1] < 33):
                continue
            if d[v] < 1.9:
                continue
            z = cost + 1 + max(0.0, 3.0 - d[v]) * 0.65
            if z >= seen.get(v, 1e9):
                continue
            parent[v] = node
            seen[v] = z
            heappush(q, (z + abs(v[0] - end[0]) + abs(v[1] - end[1]), z, v))
    if end not in parent:
        return p.copy()
    path = []
    while node != root:
        path.append(node)
        node = parent[node]
    path.reverse()
    # Only aim across a corner when the shortcut is clear.
    for n in range(min(len(path), 5), 0, -1):
        w = (np.asarray(path[n - 1]) - shift) * 0.1 if n != len(path) else target
        if not len(points):
            return w.copy()
        delta = w - p
        t = np.clip(
            np.sum((points - p) * delta, axis=1) / (delta @ delta + 1.0e-12), 0.0, 1.0
        )
        if np.min(np.sum((points - p - t[:, None] * delta) ** 2, axis=1)) > 0.157**2:
            return w.copy()
    return p.copy()


class Navigator:
    def __init__(self, target):
        self.target = target
        self.scans = deque(maxlen=16)
        self.stage = 0
        self.track = deque(maxlen=4)
        self.wait_until = -1
        self.paused = False
        self.discovery = None
        self.points = np.zeros((0, 2))

    def sense(self, y, image, k):
        distance, marker = image
        ok = np.isfinite(distance)
        angles = ANGLES[ok] + y[8]
        pts = y[:2] + distance[ok, None] * np.column_stack(
            [np.cos(angles), np.sin(angles)]
        )
        # Fit apparent lateral movement to a compact cluster seen in successive
        # strips. No simulator object ID, trajectory, or motion label is used.
        near = pts[
            (pts[:, 0] > y[0] + 0.1)
            & (pts[:, 0] < y[0] + 1.0)
            & (abs(pts[:, 1] - y[1]) < 0.85)
        ]
        if len(near) >= 4:
            near = near[near[:, 0] < near[:, 0].min() + 0.19]
            if len(near) >= 4 and np.ptp(near[:, 1]) < 0.28:
                self.track.append((k, near[:, 0].mean(), np.median(near[:, 1])))
                old = self.track[0]
                _, cx, cy = self.track[-1]
                lateral = cy - y[1]
                dt = (k - old[0]) * 0.1
                if 0.39 <= dt <= 0.61 and abs(cx - old[1]) < 0.12:
                    vel = (cy - old[2]) / dt
                    crossing = (
                        abs(vel) > 0.20
                        and lateral * vel < 0
                        and abs(lateral) < abs(vel) * 2.0 + 0.16
                    )
                    if crossing and cx - y[0] < 0.78 and cx - y[0] > 0.24:
                        self.wait_until = max(
                            self.wait_until, k + int(10 * (abs(lateral / vel) + 0.80))
                        )
            else:
                self.track.clear()
        else:
            self.track.clear()
        self.paused = k < self.wait_until
        if self.paused:
            self.scans.clear()
        self.scans.append(pts)
        if marker is not None and self.target is None:
            c, s = cos(y[8]), sin(y[8])
            self.target = y[:2] + np.array(
                [c * marker[0] - s * marker[1], s * marker[0] + c * marker[1]]
            )
            self.discovery = k

    def next(self, y):
        self.points = np.vstack(self.scans) if self.scans else self.points
        p = y[:2]
        target = self.target
        if target is None:
            # Sweep toward the far side, then search alternate sides of the aisle.
            sweep = np.array(
                [[1.45, 0], [1.25, 0.64], [1.25, -0.64], [0.86, 0.56], [0.86, -0.56]]
            )
            if np.linalg.norm(p - sweep[self.stage]) < 0.15:
                self.stage = (self.stage + 1) % len(sweep)
            target = sweep[self.stage]
        if self.target is not None and np.linalg.norm(p - target) < 0.095:
            return np.array([*target, 1.0, 0.0]), "heading"
        w = waypoint(p, target, self.points)
        return np.array([*w, 1.0, 0.0]), "navigation"

    def allowed(self, p, goals):
        if not len(self.points):
            return np.ones(len(goals), bool)
        # Each method sees the same exclusion rule, even when heading is held.
        delta = goals[:, :2] - p
        rel = self.points - p
        t = np.clip(
            np.einsum("ij,kj->ik", rel, delta)
            / (np.sum(delta * delta, axis=1) + 1e-12),
            0.0,
            1.0,
        )
        sep = rel[:, None] - t[:, :, None] * delta
        return np.min(np.sum(sep * sep, axis=2), axis=0) > 0.145**2
