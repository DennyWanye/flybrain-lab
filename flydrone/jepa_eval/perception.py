"""Observation-only alternatives. No access to the room or simulator state."""

from collections import deque

import numpy as np

from .local_map import Navigator
from .room_sensor import ANGLES


class Memory(Navigator):
    def __init__(self, target, variant, eye):
        super().__init__(target)
        self.variant = variant
        self.eye = eye
        self.frames = deque(maxlen=70)
        self.tracklets = deque(maxlen=6)
        self.last_frame = None
        self.unseen_until = -1
        self.cue_until = -1
        self.records = []
        self.counters = [0] * 7
        self.blind_until = -1
        self.gap_side = 0
        self.cleared_until = -1

    def sense(self, y, image, k):
        # Baseline is identical to the previous study. Memory is added only
        # to the route planner, never to estimates of the object's velocity.
        super().sense(y, image, k)
        d = image[0]
        pts = self.scans[-1]
        self.frames.append((k, pts))
        if self.variant == "M":
            return
        vis = np.flatnonzero(np.isfinite(d))
        # Separate connected groups of visible pixels. Restrict motion inference
        # to compact, near objects, not long walls.
        cuts = np.flatnonzero((np.diff(vis) > 4) | (np.abs(np.diff(d[vis])) > 0.16)) + 1
        candidates = []
        for ids in np.split(np.arange(len(vis)), cuts):
            if len(ids) < 3:
                continue
            patch = pts[ids]
            if np.linalg.norm(np.ptp(patch, axis=0)) > 0.31:
                continue
            center = patch.mean(axis=0)
            rel = center - y[:2]
            if not (0.18 < rel[0] < 1.04 and abs(rel[1]) < 1.05):
                continue
            candidates.append((np.linalg.norm(rel), center))
        hint = None
        if candidates:
            center = min(candidates, key=lambda a: a[0])[1]
            dx, dy = center - y[:2]
            previous = [
                (t, c)
                for t, c in self.tracklets
                if 2 <= k - t <= 8
                and abs(c[0] - center[0]) < 0.15
                and abs(c[1] - center[1]) < 0.12 + 0.09 * (k - t)
            ]
            self.tracklets.append((k, center))
            if previous:
                times = np.array([t for t, c in previous] + [k], float) * 0.1
                offsets = np.array([c[1] for t, c in previous] + [center[1]])
                times -= times.mean()
                velocity = times @ offsets / (times @ times)
                approaching = dy * velocity < 0
                # If the object remains on a collision course, retain the
                # reservation while it is out of sight. Re-evaluate on new data.
                if approaching and abs(velocity) > 0.135 and dx < 0.9:
                    eta = abs(dy / velocity)
                    if eta < min(3.5, dx / 0.16 + 1.1):
                        self.unseen_until = max(
                            self.unseen_until,
                            k + min(43, int(np.ceil(10 * (eta + 1.0)))),
                        )
                        self.counters[0] += 1
                # In ambiguous two-scan cases, let directional evidence propose
                # a brief wait. A lone static response cannot command a turn.
                if (
                    self.variant == "V"
                    and self.last_frame is not None
                    and dx < 0.9
                    and abs(dy) > 0.10
                    and abs(velocity) > 0.04
                    and k >= self.unseen_until
                    and k >= self.cue_until
                ):
                    hint = self.eye.direction(self.last_frame, d)
                    self.counters[1] += 1
                    if abs(hint) >= 0.20 and hint * dy < 0:
                        self.cue_until = k + 10
                        self.counters[2] += 1
                    self.records.append([k, float(velocity), float(dy), hint])
                # Outbound motion can reverse just outside the visible sector.
                # Preserve a compact lateral track for a bounded observation stop.
                # A measured crossing to the opposite side releases this latch.
                if (
                    self.gap_side
                    and self.gap_side * dy < -0.21
                    and abs(velocity) > 0.15
                ):
                    self.blind_until = k
                    self.gap_side = 0
                    self.cleared_until = k + 30
                away = dy * velocity > 0 and abs(velocity) > 0.20 and abs(dy) > 0.24
                if (
                    away
                    and 0.30 < dx < 0.95
                    and k > self.cleared_until
                    and not self.gap_side
                ):
                    strong = len(previous) >= 2
                    optical = hint is not None and abs(hint) >= 0.20 and hint * dy > 0
                    if strong or optical:
                        self.blind_until = k + 42
                        self.gap_side = np.sign(dy)
                        self.counters[5 if strong else 6] += 1
        if self.gap_side and k >= self.blind_until:
            self.gap_side = 0
            self.cleared_until = k + 25
        self.last_frame = d.copy()
        if k < self.unseen_until or k < self.cue_until or k < self.blind_until:
            if not self.paused:
                self.counters[3] += 1
            self.paused = True
        if self.paused:
            self.counters[4] += 1

    def next(self, y):
        # Persist only cells supported by several distinct scans. Expire old
        # cells and use old evidence only beyond the current viewing angle.
        if len(self.frames) < 17:
            return super().next(y)
        old = list(self.frames)[:-16]
        keys = []
        for _, p in old:
            if len(p):
                ij = np.rint(p / 0.05).astype(int)
                keys.extend(set((ij[:, 0] * 1000 + ij[:, 1]).tolist()))
        if not keys:
            return super().next(y)
        codes, counts = np.unique(keys, return_counts=True)
        codes = codes[counts >= 4]
        iy = (codes + 500) % 1000 - 500
        stored = np.column_stack([(codes - iy) // 1000, iy]) * 0.05
        if len(stored) == 0:
            return super().next(y)
        rel = stored - y[:2]
        bearing = np.arctan2(rel[:, 1], rel[:, 0]) - y[8]
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        ranges = np.linalg.norm(rel, axis=1)
        # Current surfaces in sight already appear in the recent scan window.
        stored = stored[(abs(bearing) > ANGLES[-1]) & (ranges > 0.15)]
        recent = self.scans
        self.scans = [*recent, stored]
        try:
            return super().next(y)
        finally:
            self.scans = recent
