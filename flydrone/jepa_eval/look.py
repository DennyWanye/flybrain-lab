"""Observation-only active sensing. Navigation sees no geometry outside the scans."""

from collections import deque

import numpy as np

from .local_map import Navigator, waypoint
from .room_sensor import ANGLES
from .world import wrap


def pixel_ids(angles):
    # ANGLES are pinhole samples, not equally spaced in angle.
    return np.clip(
        np.rint((np.tan(angles) / np.tan(ANGLES[-1]) + 1) * 40), 0, 80
    ).astype(int)


class Look(Navigator):
    def __init__(self, target, version):
        super().__init__(target)
        self.version = version
        self.search = target is None
        self.turns = []
        self.end = None
        self.hidden = []
        self.peek = None
        self.side = None
        self.changes = 0
        self.vantages = []
        self.grid = np.zeros((42, 41), np.int16)
        self.dest = None
        self.k = 0
        if version in ("M", "E"):
            self.scans = deque(maxlen=35)

    def before(self, y, k, active):
        self.k = k
        if self.version == "0":
            return
        if len(self.turns) == 2 and not active and self.end is None:
            self.end = k
        if self.end is None and self.turns:
            # Out and return are one manoeuvre, including its cost. Never
            # interrupt the sham or observation arm differently during it.
            self.paused = False

    def observe(self, y, img, k):
        turning = self.turns and self.end is None
        if turning and self.version == "X":
            self.hidden.append(k)
            self.scans.append(np.empty((0, 2)))
            self.track.clear()
            self.paused = False
            return
        d = img[0]
        if self.version in ("M", "E"):
            self.refresh(y, d)
        super().sense(y, img, k)
        if turning:
            self.paused = False
        if not self.turns:
            visible = np.flatnonzero((d < 1.15) & (np.abs(ANGLES) > 0.27))
            if len(visible) > 1:
                self.side = 1 if np.median(ANGLES[visible]) >= 0 else -1

    def force(self, y, k):
        self.peek = None
        if self.version == "0" or self.end is not None or self.paused:
            return None
        if not self.turns:
            if self.search:
                if self.target is not None or (abs(y[1]) < 0.29 and k < 45):
                    return None
                side = -np.sign(y[1]) if abs(y[1]) > 0.08 else (self.side or 1)
            else:
                if y[0] < 0.12 and k < 16:
                    return None
                side = self.side or 1
            self.peek = 8 if side > 0 else 7
        elif len(self.turns) == 1:
            self.peek = 15 - self.turns[0][1]
        if self.peek is not None:
            self.turns.append([k, self.peek])
        return self.peek

    def refresh(self, y, d):
        # A nearer return may hide a wall. Delete only where a *longer*
        # measured ray contradicts an old endpoint. Missing pixels prove nothing.
        if self.scans:
            lengths = [len(f) for f in self.scans]
            pts = np.vstack(self.scans)
            delta = pts - y[:2]
            a = wrap(np.arctan2(delta[:, 1], delta[:, 0]) - y[8])
            free = (np.abs(a) < ANGLES[-1]) & (
                d[pixel_ids(a)] > np.linalg.norm(delta, axis=1) + 0.075
            )
            self.changes += int(free.sum())
            self.scans = deque(self.prune_empty(lengths, pts, free), maxlen=35)
        if self.version == "E":
            ids = np.flatnonzero(np.isfinite(d))
            angles = y[8] + ANGLES[ids]
            radii = np.arange(0.05, 1.56, 0.075)
            loc = (
                y[:2]
                + np.column_stack((np.cos(angles), np.sin(angles)))[:, None, :]
                * radii[None, :, None]
            )
            cells = self.cells(loc[radii[None, :] < d[ids, None]])
            self.grid[cells[:, 0], cells[:, 1]] = 1
            self.grid[tuple(self.cells(y[:2]))] = 1

    @staticmethod
    def prune_empty(lengths, pts, free):
        borders = np.r_[0, np.cumsum(lengths)]
        return [pts[a:b][~free[a:b]] for a, b in zip(borders[:-1], borders[1:])]

    @staticmethod
    def cells(pts):
        return np.clip(np.rint(pts * 10).astype(int) + [10, 20], [0, 0], [41, 40])

    def viewpoint(self, y):
        p = y[:2]
        # Candidate positions are selected from locally observed free space.
        # Rank by expected newly visible cells under the current surface map.
        candidates = p + np.array(
            [
                [0.2, 0],
                [0.4, 0],
                [0.2, 0.2],
                [0.2, -0.2],
                [0.4, 0.2],
                [0.4, -0.2],
                [0, 0.4],
                [0, -0.4],
                [0, 0.2],
                [0, -0.2],
            ]
        )
        cells = self.cells(candidates)
        valid = self.grid[cells[:, 0], cells[:, 1]] > 0
        candidates = candidates[valid]
        if not len(candidates):
            return None
        rays = np.linspace(-0.84, 0.84, 17)
        radii = np.arange(0.1, 1.51, 0.1)
        rays_xy = (
            np.column_stack([np.cos(rays), np.sin(rays)])[:, None, :]
            * radii[None, :, None]
        )
        samples = candidates[:, None, None, :] + rays_xy[None]
        ij = self.cells(samples)
        unknown = self.grid[ij[..., 0], ij[..., 1]] == 0
        occ = np.zeros_like(self.grid, bool)
        if len(self.points):
            hits = self.cells(self.points)
            occ[hits[:, 0], hits[:, 1]] = True
        blocked = np.logical_or.accumulate(occ[ij[..., 0], ij[..., 1]], axis=2)
        gain = np.sum(unknown & ~blocked, axis=(1, 2))
        scores = (
            gain * 0.01
            + 1.3 * (candidates[:, 0] - p[0])
            - 0.4 * np.linalg.norm(candidates - p, axis=1)
        )
        for i in np.argsort(-scores):
            q = candidates[i]
            if gain[i] < 5 or abs(q[1]) > 1.0:
                continue
            if not self.allowed(p, q[None])[0]:
                continue
            if any(np.linalg.norm(q - old[1:3]) < 0.16 for old in self.vantages):
                continue
            self.vantages.append([self.k, *q, int(gain[i])])
            return q
        return None

    def next(self, y):
        if self.peek is not None:
            return np.array(
                [*y[:2], 1.0, wrap(y[8] + (0.524 if self.peek == 8 else -0.524))]
            ), "heading"
        suggested = super().next(y)
        if self.version != "E" or self.target is not None:
            return suggested
        if self.dest is not None and (
            np.linalg.norm(y[:2] - self.dest) < 0.12
            or self.k - self.vantages[-1][0] >= 30
        ):
            self.dest = None
        if self.dest is None and len(self.vantages) < 4:
            self.dest = self.viewpoint(y)
        if self.dest is None:
            return suggested
        w = waypoint(y[:2], self.dest, self.points)
        return np.array([*w, 1.0, 0.0]), "navigation"
