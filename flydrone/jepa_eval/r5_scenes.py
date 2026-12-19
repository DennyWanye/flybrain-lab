"""Round 5 strictly disjoint held-out scene generators (zero overlap with Rounds 1-4)."""

import numpy as np

from .room_sensor import ANGLES, TICKS, Room, generate, walls
from .unseen import unseen


def crossing_std(i, trial=False):
    """Standard-phase crossing (exact same distribution as Rounds 2-4, brand-new keys)."""
    idx = (500000 if trial else 510000) + 5 * i + 3
    r = generate(idx, trial)
    assert r.kind == 3
    return r


def crossing_randphase(i, trial=False):
    """Random-phase crossing: identical physics/speed/geometry, uniform phase phi ~ U[0, 2*pi)."""
    idx = (520000 if trial else 530000) + 5 * i + 3
    r = generate(idx, trial)
    assert r.kind == 3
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


def search_unseen(i, trial=False):
    """Fresh unseen hidden-marker layouts (3 barrier types balanced by i % 3)."""
    idx = (540000 if trial else 550000) + i
    r = unseen(idx, trial)
    assert r.kind == 4
    return r


def agile_case(i, trial=False):
    """High-nonlinearity / disturbance open-air stress-test task for E3-b."""
    kind = i % 2  # 0: agile step + initial velocity + moderate mass mismatch, 1: strong crosswind burst
    key = (560000 if trial else 570000) + i
    rng = np.random.default_rng(key)
    dist = rng.uniform(0.55, 0.90)
    ang = rng.uniform(-np.pi, np.pi)
    goal = np.array([dist * np.cos(ang), dist * np.sin(ang), 1.0, 0.0])
    x = np.zeros(16)
    x[2] = 1.0
    x[8] = rng.uniform(-np.pi, np.pi)
    x[3:5] = rng.uniform(-0.50, 0.50, 2) if kind == 0 else rng.uniform(-0.25, 0.25, 2)
    mass = rng.uniform(1.22, 1.38) if kind == 0 else rng.uniform(1.27, 1.33)
    wind = float(rng.choice([-1, 1]) * rng.uniform(0.9, 1.5)) if kind == 1 else 0.0
    noise = rng.normal(size=(180, 6)) * [0.004, 0.004, 0.003, 0.01, 0.01, 0.008]
    return x, goal, kind, mass, wind, noise, key


def verify_disjoint():
    keys = set()
    for trial, n in [(True, 10), (False, 120)]:
        for fn in (crossing_std, crossing_randphase, search_unseen):
            for i in range(n):
                k = fn(i, trial).key
                assert k not in keys, f"duplicate key {k}"
                keys.add(k)
        for i in range(n):
            k = agile_case(i, trial)[-1]
            assert k not in keys
            keys.add(k)
    return len(keys)
