"""Round 6 strictly disjoint scene generators (dev / smoke / full, zero overlap with Rounds 1-5).

All Round 6 scene keys are strictly > 4,700,000 (Round 1-5 max key is 4,552,599).
Includes:
  1. crossing_std_r6:       standard-phase crossing (identical physics/distribution to R2-R5)
  2. crossing_randphase_r6: uniform random-phase crossing (phi ~ U[0, 2*pi))
  3. crossing_shifted_r6:   generalized crossing with varied obstacle size, amplitude, center x, speed
  4. search_unseen_r6:      unseen hidden-marker rooms (3 static barrier layouts balanced)
  5. search_dynamic_r6:     hybrid unknown room with BOTH static barrier + hidden marker AND a moving obstacle (kind=5)
"""

import numpy as np

from .room_sensor import ANGLES, RANGE, TICKS, Room, depth, generate, walls
from .unseen import unseen

# Offset tables guarantee 100% disjoint keys across split x task and strictly > Round 5 max key (4,552,599).
# All offsets are exact multiples of 3 so unseen(idx) layout (idx % 3) always matches i % 3!
_STAGE_OFF = {"dev": 0, "smoke": 12000, "full": 24000}


class HybridRoom(Room):
    """Room supporting kind=5 (hidden marker + static barriers + dynamic moving obstacle)."""

    def geometry(self, tick):
        if self.kind in (3, 5) and len(self.motion):
            return np.vstack([self.boxes, self.motion[tick]])
        return self.boxes

    def image(self, actual, k):
        boxes = self.geometry(k * 12)
        d = depth(actual[:2], ANGLES + actual[8], boxes)
        pixels = np.where(
            (d > RANGE) | self.drops[k], np.nan, np.clip(d + self.images[k], 0, RANGE)
        )
        marker = None
        if self.kind in (4, 5):
            delta = self.goal[:2] - actual[:2]
            s, c = np.sin(actual[8]), np.cos(actual[8])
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
        pts = path[:, None, :2]

        def squared(b):
            sep = np.maximum(np.maximum(b[..., :2] - pts, pts - b[..., 2:]), 0.0)
            return np.sum(sep * sep, axis=-1).min(1)

        d = squared(self.boxes)
        if self.kind in (3, 5) and len(self.motion):
            d = np.minimum(d, squared(self.motion[k * 12 + 1 : k * 12 + 13, None]))
        return np.sqrt(d) - 0.10


def crossing_std_r6(i, stage="full"):
    """Standard-phase crossing on fresh Round 6 keys."""
    idx = 3000000 + _STAGE_OFF[stage] + 5 * i + 3
    r = generate(idx, False)
    assert r.kind == 3 and r.key > 4700000
    return r


def crossing_randphase_r6(i, stage="full"):
    """Uniform random-phase crossing (phi ~ U[0, 2*pi)) on fresh Round 6 keys."""
    idx = 3050000 + _STAGE_OFF[stage] + 5 * i + 3
    r = generate(idx, False)
    assert r.kind == 3 and r.key > 4700000
    rng = np.random.default_rng(r.key + 910000)
    sign = rng.choice([-1, 1])
    center = rng.uniform(0.57, 0.79)
    omega = rng.uniform(0.46, 0.78)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    ts = np.arange(TICKS * 12 + 1) / 120.0
    y = sign * 1.03 * np.sin(ts * omega + phi)
    r.motion = np.column_stack(
        [
            np.full_like(ts, center - 0.085),
            y - 0.085,
            np.full_like(ts, center + 0.085),
            y + 0.085,
        ]
    )
    return r


def crossing_shifted_r6(i, stage="full"):
    """Generalized out-of-prior crossing stress test:
    Breaks ALL Round 5 WMNav hardcoded priors:
      - varied obstacle half-width h in [0.06, 0.14] (vs hardcoded 0.085)
      - varied oscillation amplitude amp in [0.62, 1.02] & lateral offset y0 in [-0.18, 0.18] (vs hardcoded +-1.03)
      - varied crossing line x_c in [0.44, 1.12] (breaks narrow x-corridor expectation)
      - uniform random phase phi ~ U[0, 2*pi) and speed omega in [0.45, 0.85]
      - goal x in [1.35, 1.70] guaranteed past the crossing line
    """
    idx = 3100000 + _STAGE_OFF[stage] + 5 * i + 3
    r = generate(idx, False)
    assert r.kind == 3 and r.key > 4700000
    rng = np.random.default_rng(r.key + 920000)
    sign = rng.choice([-1, 1])
    half_w = float(rng.uniform(0.06, 0.14))
    center = float(rng.uniform(0.44, 1.08))
    amp = float(rng.uniform(0.62, 1.00 - half_w))
    y0 = float(rng.uniform(-0.15, 0.15))
    # Keep obstacle strictly inside outer walls +-1.25 with margin
    if y0 + amp + half_w > 1.20:
        y0 = 1.20 - amp - half_w
    if y0 - amp - half_w < -1.20:
        y0 = -1.20 + amp + half_w
    omega = float(rng.uniform(0.45, 0.85))
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    ts = np.arange(TICKS * 12 + 1) / 120.0
    y = y0 + sign * amp * np.sin(ts * omega + phi)
    r.motion = np.column_stack(
        [
            np.full_like(ts, center - half_w),
            y - half_w,
            np.full_like(ts, center + half_w),
            y + half_w,
        ]
    )
    # Ensure goal is safely past the crossing obstacle line
    r.goal[0] = float(max(r.goal[0], center + half_w + 0.32))
    r.goal[0] = float(min(r.goal[0], 1.75))
    assert r.clearances(np.tile(r.goal[:3], (12, 1)), 0).min() > 0.04
    return r


def search_unseen_r6(i, stage="full"):
    """Fresh Round 6 unseen hidden-marker rooms (3 static barrier layouts balanced by i % 3)."""
    idx = 3150000 + _STAGE_OFF[stage] + i
    assert idx % 3 == i % 3
    r = unseen(idx, False)
    assert r.kind == 4 and r.key > 4700000
    return r


def search_dynamic_r6(i, stage="full"):
    """Hybrid stress test (kind=5): unseen hidden-marker room with static barrier (3 layouts)
    AND a dynamic obstacle patrolling in the open rear zone between barrier and hidden marker.
    Side furniture blocks that would physically pinch the mover into an impassable wall are omitted
    so every room has a genuine navigable timing window."""
    idx = 3210000 + _STAGE_OFF[stage] + i
    assert idx % 3 == i % 3
    base = unseen(idx, False)
    assert base.kind == 4 and base.key > 4700000
    rng = np.random.default_rng(base.key + 930000)

    # unseen() always appends the 2 rear side furniture blocks last -> base.boxes[:-2] keeps exact outer walls
    # + main barrier (+ L-arm when i % 3 == 2) with zero layout misalignment.
    boxes = base.boxes[:-2].copy()
    assert len(boxes) == (6 if i % 3 == 2 else 5)
    barrier_xmax = float(np.max(boxes[4:, 2]))

    half_w = float(rng.uniform(0.075, 0.095))
    cx = float(np.clip(barrier_xmax + rng.uniform(0.24, 0.34), 0.86, 1.12))
    # Guarantee hidden marker is behind the patrolling obstacle line with clean settling room
    goal = base.goal.copy()
    goal[0] = float(np.clip(max(goal[0], cx + half_w + 0.30), 1.32, 1.70))
    amp = float(rng.uniform(0.65, 0.92))
    omega = float(rng.uniform(0.45, 0.72))
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    sign = float(rng.choice([-1.0, 1.0]))
    ts = np.arange(TICKS * 12 + 1) / 120.0
    y = sign * amp * np.sin(ts * omega + phi)
    motion = np.column_stack(
        [
            np.full_like(ts, cx - half_w),
            y - half_w,
            np.full_like(ts, cx + half_w),
            y + half_w,
        ]
    )
    hr = HybridRoom(
        key=base.key,
        kind=5,
        boxes=boxes,
        goal=goal,
        mass=base.mass,
        motion=motion,
        noise=base.noise,
        images=base.images,
        drops=base.drops,
        beacon_noise=base.beacon_noise,
    )
    assert hr.image(np.zeros(16), 0)[1] is None
    assert hr.clearances(np.tile(hr.goal[:3], (12, 1)), 0).min() > 0.04
    return hr


def verify_disjoint():
    keys = set()
    counts = {"dev": 20, "smoke": 10, "full": 120}
    for stage, n in counts.items():
        for fn in (
            crossing_std_r6,
            crossing_randphase_r6,
            crossing_shifted_r6,
            search_unseen_r6,
            search_dynamic_r6,
        ):
            m = min(n, 60) if (stage == "full" and fn in (crossing_shifted_r6, search_dynamic_r6)) else n
            for i in range(m):
                k = fn(i, stage).key
                assert k > 4700000, f"key {k} overlaps R1-R5"
                assert k not in keys, f"duplicate key {k}"
                keys.add(k)
    return len(keys)
