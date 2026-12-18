"""One paired simulation. Methods receive observations and the actuator queue only."""

import time
from math import cos, pi, sin

import numpy as np

from flydrone.tellosim.training.contracts import SensorObservation, action_mask

from .world import anchors, execute, init, rollout, state18, wrap


def scene(i, trial):
    kind = [0, 1, 2, 3, 0, 1, 2, 3, 0, 2][i] if trial else i % 4
    key = (120000 if trial else 420000) + i
    rng = np.random.default_rng(key)
    # Tasks remain inside the reachable command lattice with off-grid jitter.
    dx = int(rng.integers(1, 5))
    dy = int(rng.integers(0, 3)) if dx < 4 else 0
    goal = np.array(
        [
            rng.choice([-1, 1]) * dx * 0.2,
            rng.choice([-1, 1]) * dy * 0.2,
            1 + rng.choice([0, 0.2, -0.2]),
            0.0,
        ]
    )
    goal[:3] += rng.uniform(-0.04, 0.04, 3)
    goal[:3] = [0, 0, 1] + (goal[:3] - [0, 0, 1]) * (
        np.clip(np.linalg.norm(goal[:3] - [0, 0, 1]), 0.2, 0.8)
        / np.linalg.norm(goal[:3] - [0, 0, 1])
    )
    if kind == 1:
        goal[3] = (
            rng.choice([-1, 1])
            * (3 if trial and i == 5 else rng.integers(1, 4))
            * pi
            / 6
        )
    x = np.zeros(16)
    x[2] = 1
    x[3:5] = rng.uniform(-0.13, 0.13, 2)
    mass = rng.uniform(1.285, 1.315)
    wind = (
        rng.choice([-1, 1]) * (0.85 if trial and i == 9 else rng.uniform(0.45, 0.85))
        if kind == 2
        else 0.0
    )
    noise = (
        rng.normal(size=(150, 6)) * [0.006, 0.006, 0.004, 0.015, 0.015, 0.01]
        if kind == 3
        else np.zeros((150, 6))
    )
    return x, goal, kind, mass, wind, noise, key


def inputs(x, goal, phase, k, last, duration, lag):
    obs = SensorObservation(
        k,
        12 * k - 6 * lag,
        12 * k,
        "room_map",
        tuple(x[:3]),
        x[8],
        tuple(x[3:6]),
        x[2],
        0.95,
        lag * 0.05,
        lag * 0.05,
    )
    v = obs.vector(goal[:3], last, duration, (15 - k * 0.1) / 60.0)
    if phase == "navigation":
        mask = action_mask(v, "C1")
    else:
        mask = np.zeros(9, bool)
        mask[0] = True
        if phase == "heading":
            mask[7:] = True
            e = goal[3] - x[8]
            v[6:8] = [sin(e), cos(e)]
        else:
            mask[5:7] = True
    return v, mask


def candidates(mode, mask, ranking, rng):
    if mode == "A":
        return [int(ranking[0])]
    valid = np.flatnonzero(mask)
    if mode == "E":
        return valid.tolist()
    if mode == "F":
        return [0] + rng.choice(
            valid[1:], min(2, len(valid) - 1), replace=False
        ).tolist()
    return [0] + [int(j) for j in ranking if j and mask[j]][:2]


def winner(y, goal, z, phase):
    # Penalise residual velocity near the goal, not progress in a different phase.
    delta = y[:3] + z[:, :3] - goal[:3]
    if phase == "altitude":
        cost = np.abs(delta[:, 2]) * 10 + 0.45 * np.abs(z[:, 5])
    else:
        cost = np.linalg.norm(delta, axis=1) * 10 + 0.45 * np.linalg.norm(
            z[:, 3:6], axis=1
        )
    if phase == "heading":
        cost += 0.25 * abs(wrap(y[8] + z[:, 6] - goal[3])) / (pi / 18)
    assert np.isfinite(cost).all()
    return int(cost.argmin())


def judge(path, goal):
    speed = np.linalg.norm(path[:, 3:6], axis=1)
    dist = np.linalg.norm(path[:, :3] - goal[:3], axis=1)
    out = (
        (np.linalg.norm(path[:, :2], axis=1) > 2)
        | (path[:, 2] < 0.3)
        | (path[:, 2] > 2)
    )
    good = (dist <= 0.1) & (speed <= 0.1) & (abs(wrap(path[:, 8] - goal[3])) <= pi / 18)
    return speed, dist, out, good


def episode(case, mode, seed, fly, predictor):
    start, goal, kind, mass, wind, noise, key = case
    rng = np.random.default_rng(key * 100 + seed)
    x, h, past = init(start.copy())
    goal = goal.copy()
    goal[:3] += x[:3] - start[:3]
    prev = x.copy()
    lag = int(kind == 3)
    if lag:
        # Motor states and attitude at t=-50 ms are steady in the hover warmup.
        prev[:6] = h[-2][:6]
        # The first nine sensor samples also carry position and velocity noise.
        jitter = np.random.default_rng(key + 610000).normal(size=(9, 6)) * [
            0.006,
            0.006,
            0.004,
            0.015,
            0.015,
            0.01,
        ]
        for obs, eps in zip(h, jitter):
            obs[:6] += eps
    queue = past[-1] if lag else None
    if mode in "ABCD":
        fly.reset(seed)
    hold = x[[0, 1, 2, 8]].copy()
    last = None
    duration = 0.0
    active = False
    locked = None
    steady = 0
    reason = "timeout"
    peak = 0.0
    excess = 0.0
    timed_actions = 0
    times = []
    trajectory = []
    choices = []
    tick_runs = []
    axis = goal[:3] - x[:3]
    axis /= np.linalg.norm(axis)
    for k in range(150):
        t0 = time.perf_counter_ns()
        y = (prev if lag else x).copy()
        y[:6] += noise[k]
        if lag:
            h[-2] = state18(y)
            # Align a stale observation to now using only the last command and nominal mass.
            y = execute(y, np.array(past[-1:]))[-1]
        if abs(y[2] - goal[2]) > 0.095:
            phase = "altitude"
        elif np.linalg.norm(y[:2] - goal[:2]) > 0.095:
            phase = "navigation"
        else:
            phase = "heading"
        if active:
            phase = locked
        v, mask = inputs(y, goal, phase, k, last, duration, lag)
        if mode in "ABCD":
            feat = fly.observe(phase, v)
        # History for the simulated observation, before adding the next action.
        h[-1] = state18(y)
        if not active:
            locked = phase
            ranking = None
            if mode in "ABCD":
                ranking, _pr = fly.rank(feat, mask)
            ids = sorted(candidates(mode, mask, ranking, rng))
            assert all(mask[j] for j in ids)
            gs = anchors(y, ids, hold)
            plans = rollout(y, gs, queue)
            pick = (
                0
                if mode == "A"
                else winner(y, goal, predictor.predict(mode, h, past, plans), phase)
            )
            cmd = ids[pick]
            u = plans[pick]
            hold = gs[pick]
            active = True
            age = 0
            times.append((time.perf_counter_ns() - t0) * 1e-6)
            choices.append([k, phase, ids, cmd])
        else:
            u = rollout(y, hold[None], queue)[0]
        if lag:
            assert np.array_equal(queue, u[0])
            queue = u[2].copy()
        effect = wind if 25 <= k < 29 else 0.0
        path = execute(x, u[:2], effect, mass)
        if not np.isfinite(path).all():
            reason = "numeric"
            break
        x = path[-1]
        prev = path[5]
        # Only fill history slots when an observation has arrived.
        h = h[2:] + [None if lag else state18(prev), None]
        past = (past + list(u[:2]))[-10:]
        age += 1
        # The inner virtual flight controller provides an option-complete bit.
        reached = (
            np.linalg.norm(x[:3] - hold[:3]) < 0.021
            and abs(wrap(x[8] - hold[3])) < 0.045
            and np.linalg.norm(x[3:6]) < 0.065
        )
        if age >= 15 and not reached:
            timed_actions += 1
        if age >= 5 if cmd == 0 else reached or age >= 15:
            last = cmd
            duration = age / 10
            active = False
        trajectory.append([k + 1, *x[:6], x[8], cmd])
        speed, _dist, out, good = judge(path, goal)
        peak = max(peak, float(speed.max()))
        excess = max(
            excess, float(np.einsum("ij,j->i", path[:, :3] - goal[:3], axis).max())
        )
        if out.any():
            reason = "bound"
            break
        if speed.max() > 1:
            reason = "speed"
            break
        tick_runs.append(int(np.packbits(good, bitorder="little").view("<u2")[0]))
        if kind == 2 and k < 29:
            continue
        for j, ok in enumerate(good):
            steady = steady + 1 if ok else 0
            if steady >= 240:
                reason = "ok"
                break
        if reason == "ok":
            break
    return {
        "timed_actions": timed_actions,
        "tick_runs": tick_runs,
        "mode": mode,
        "seed": seed,
        "reason": reason,
        "seconds": ((k * 12 + j + 1) / 120 if reason == "ok" else 15.0),
        "speed": peak,
        "overshoot": excess,
        "times": times,
        "choices": choices,
        "trajectory": trajectory,
    }


def race(i, trial, fly, predictor):
    case = scene(i, trial)
    rows = [
        episode(case, g, s, fly, predictor)
        for g in "ABCDEF"
        for s in ((0,) if g == "E" else (11, 22, 33))
    ]
    return {
        "key": case[-1],
        "kind": case[2],
        "goal": (
            case[1] + np.r_[init(case[0].copy())[0][:3] - case[0][:3], 0]
        ).tolist(),
        "rows": rows,
    }
