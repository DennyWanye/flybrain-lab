"""Round 7 strictly disjoint scene generators & multi-FOV bio-inspired compound-eye room wrapper.

Key guarantees:
  1. ALL Round 7 room keys are strictly > 21,800,000 (Round 6 max key is 17,972,299; R1-R5 max is 4,552,599).
  2. dev / smoke / full splits are 100% mutually exclusive across all 4 scene families (enforced by verify_disjoint()).
  3. FovRoom supports 100 deg (+-50 deg pinhole baseline, exact Round 6 ANGLES),
     180 deg (+-90 deg semi-panoramic, 1.25 deg/ray), and 270 deg (+-135 deg Drosophila compound eye, 1.25 deg/ray)
     with IDENTICAL room geometry, obstacle motion, mass, odometry noise, beacon noise, max range (1.55m),
     depth Gaussian noise (sigma=0.018m), and pixel drop rate (8%) on strictly paired rooms.
"""

import numpy as np

from .r6_scenes import HybridRoom
from .room_sensor import ANGLES, RANGE, TICKS, depth, generate
from .unseen import unseen

# Stage offsets are exact multiples of 3 so unseen(idx) layout (idx % 3) always matches i % 3.
_STAGE_OFF = {"dev": 0, "smoke": 12000, "full": 24000}

# Round 6 global max key across all 530 JSON files is 17,972,299.
R6_MAX_KEY = 17972299


def make_angles(fov_deg):
    """Return sensor ray angles (radians) for 100 / 180 / 270 deg horizontal FOV.
    100 deg uses exact Round 6 pinhole ANGLES (81 rays, avg 1.25 deg/ray).
    180 and 270 deg use equirectangular ommatidial spacing at the exact same 1.25 deg/ray density."""
    fov_deg = int(fov_deg)
    if fov_deg == 100:
        return ANGLES.copy()
    if fov_deg == 180:
        return np.linspace(-np.deg2rad(90.0), np.deg2rad(90.0), 145)
    if fov_deg == 270:
        return np.linspace(-np.deg2rad(135.0), np.deg2rad(135.0), 217)
    raise ValueError(f"Unsupported fov_deg={fov_deg}; expected 100, 180, or 270")


class FovRoom(HybridRoom):
    """Room supporting kind=3/4/5 with configurable horizontal FOV (100 / 180 / 270 deg).
    Keeps identical physics, RANGE=1.55m, depth noise sigma=0.018m, and 8% drop rate."""

    def __init__(self, base_room, fov_deg=100):
        fov_deg = int(fov_deg)
        angles = make_angles(fov_deg)
        if fov_deg == 100 and base_room.images.shape[1] == len(angles):
            images = base_room.images
            drops = base_room.drops
        else:
            rng = np.random.default_rng(int(base_room.key) + 700000 + fov_deg * 1000)
            images = rng.normal(0.0, 0.018, (TICKS, len(angles)))
            drops = rng.random((TICKS, len(angles))) < 0.08
        super().__init__(
            key=int(base_room.key),
            kind=int(base_room.kind),
            boxes=base_room.boxes,
            goal=base_room.goal,
            mass=float(base_room.mass),
            motion=base_room.motion,
            noise=base_room.noise,
            images=images,
            drops=drops,
            beacon_noise=base_room.beacon_noise,
        )
        self.fov_deg = fov_deg
        self.angles = angles
        self.fov_half = float(angles[-1])

    def image(self, actual, k):
        boxes = self.geometry(k * 12)
        d = depth(actual[:2], self.angles + actual[8], boxes)
        pixels = np.where(
            (d > RANGE) | self.drops[k], np.nan, np.clip(d + self.images[k], 0.0, RANGE)
        )
        marker = None
        if self.kind in (4, 5):
            delta = self.goal[:2] - actual[:2]
            s, c = np.sin(actual[8]), np.cos(actual[8])
            local = delta @ np.array([[c, -s], [s, c]])
            length = np.linalg.norm(local)
            if (
                length < RANGE
                and abs(np.arctan2(local[1], local[0])) <= self.fov_half
                and depth(
                    actual[:2], np.array([np.arctan2(delta[1], delta[0])]), boxes
                )[0]
                > length
            ):
                marker = local + self.beacon_noise[k]
        return pixels, marker


def crossing_randphase_r7(i, stage="full", fov_deg=100):
    """Uniform random-phase crossing (phi ~ U[0, 2*pi)) on fresh Round 7 keys (>21.8M)."""
    idx = 20000000 + _STAGE_OFF[stage] + 5 * i + 3
    r = generate(idx, False)
    assert r.kind == 3 and r.key > 20000000 and r.key > R6_MAX_KEY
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
    return FovRoom(r, fov_deg=fov_deg)


def crossing_shifted_r7(i, stage="full", fov_deg=100):
    """Generalized out-of-prior crossing on fresh Round 7 keys (>21.9M)."""
    idx = 20100000 + _STAGE_OFF[stage] + 5 * i + 3
    r = generate(idx, False)
    assert r.kind == 3 and r.key > 20000000 and r.key > R6_MAX_KEY
    rng = np.random.default_rng(r.key + 920000)
    sign = rng.choice([-1, 1])
    half_w = float(rng.uniform(0.06, 0.14))
    center = float(rng.uniform(0.44, 1.08))
    amp = float(rng.uniform(0.62, 1.00 - half_w))
    y0 = float(rng.uniform(-0.15, 0.15))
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
    r.goal[0] = float(max(r.goal[0], center + half_w + 0.32))
    r.goal[0] = float(min(r.goal[0], 1.75))
    fr = FovRoom(r, fov_deg=fov_deg)
    assert fr.clearances(np.tile(fr.goal[:3], (12, 1)), 0).min() > 0.04
    return fr


def search_unseen_r7(i, stage="full", fov_deg=100):
    """Fresh Round 7 unseen hidden-marker rooms (3 static barrier layouts balanced by i % 3, keys >22.3M)."""
    idx = 4100001 + _STAGE_OFF[stage] + i
    assert idx % 3 == i % 3
    r = unseen(idx, False)
    assert r.kind == 4 and r.key > 20000000 and r.key > R6_MAX_KEY
    fr = FovRoom(r, fov_deg=fov_deg)
    assert fr.image(np.zeros(16), 0)[1] is None
    return fr


def search_dynamic_r7(i, stage="full", fov_deg=100):
    """Fresh Round 7 hybrid rooms (kind=5): unknown static barrier (3 layouts) + hidden marker + moving obstacle (keys >22.8M)."""
    idx = 4200000 + _STAGE_OFF[stage] + i
    assert idx % 3 == i % 3
    base = unseen(idx, False)
    assert base.kind == 4 and base.key > 20000000 and base.key > R6_MAX_KEY
    rng = np.random.default_rng(base.key + 930000)

    boxes = base.boxes[:-2].copy()
    assert len(boxes) == (6 if i % 3 == 2 else 5)
    barrier_xmax = float(np.max(boxes[4:, 2]))

    half_w = float(rng.uniform(0.075, 0.095))
    cx = float(np.clip(barrier_xmax + rng.uniform(0.24, 0.34), 0.86, 1.12))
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
    fr = FovRoom(hr, fov_deg=fov_deg)
    assert fr.image(np.zeros(16), 0)[1] is None
    assert fr.clearances(np.tile(fr.goal[:3], (12, 1)), 0).min() > 0.04
    return fr


def verify_disjoint():
    """Verify 100% mutual exclusion across dev/smoke/full and strict > Round 6 max key (17,972,299)."""
    keys = set()
    plan = {
        "dev": (30, 30, 30, 30),
        "smoke": (10, 10, 10, 10),
        "full": (90, 60, 120, 90),
    }
    fns = (
        crossing_randphase_r7,
        crossing_shifted_r7,
        search_unseen_r7,
        search_dynamic_r7,
    )
    for stage, counts in plan.items():
        for fn, m in zip(fns, counts):
            for i in range(m):
                r = fn(i, stage, fov_deg=100)
                k = int(r.key)
                assert k > R6_MAX_KEY and k > 20000000, f"key {k} violates R6_MAX_KEY={R6_MAX_KEY}"
                assert k not in keys, f"duplicate key {k}"
                keys.add(k)
    return len(keys)
