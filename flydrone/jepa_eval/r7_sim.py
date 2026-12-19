"""Round 7 offline simulator loop.

Identical 120 Hz physics, odometry, action execution, and audit trace schema to r5_sim.py,
plus clean multi-FOV room support and perception-aware active yaw candidate merging:
when nav.enable_active_yaw is True during navigation phase, legal yaw actions (7, 8)
compete head-to-head with Fly/full translational candidates inside nav.score_candidates()."""

import time

import numpy as np

from .race import candidates, inputs, judge, winner
from .room_sensor import TICKS, Odometry
from .world import HOVER, anchors, execute, rollout, state18, wrap


def simulate_r7(r, mode, seed, fly, pred, nav):
    rng = np.random.default_rng(r.key * 100 + seed)
    odom = Odometry()
    x = np.zeros(16)
    x[2] = 1.0
    x[12:] = HOVER
    h = []
    past = []

    def observe(s, m, idx):
        return odom.update(s[3:6], s[2], s[6:9], s[9:12], m, r.noise[idx])

    for i in range(10):
        m = np.full(4, HOVER)
        x = execute(x, m[None], mass=r.mass)[-1]
        y = observe(x, m, i)
        h.append(state18(y))
        past.append(m)

    if mode in "ABCD":
        fly.reset(seed)
    active = False
    age = cmd = 0
    last = None
    duration = 0.0
    hold = np.array([0.0, 0.0, 1.0, 0.0])
    times = []
    trace = []
    choices = []
    bits = []
    reason = "timeout"
    steady = 0
    elapsed = 24.0
    peak = 0.0
    minimum = 10.0
    err = 0.0
    frames = 0
    target = np.array([0.0, 0.0, 1.0, 0.0])
    phase = "navigation"
    inspecting = hasattr(nav, "force")
    has_wm_score = hasattr(nav, "score_candidates")
    active_yaw = bool(getattr(nav, "enable_active_yaw", False))
    yaw_nav_count = 0
    yaw_abs_sum = 0.0

    for k in range(TICKS):
        image = r.image(x, k) if k % 2 == 0 else None
        t0 = time.perf_counter_ns()
        if inspecting:
            nav.before(y, k, active)
        if image is not None:
            if inspecting:
                nav.observe(y, image, k)
            else:
                nav.sense(y, image, k)
        if nav.paused and active and cmd != 0:
            active = False
            last = cmd
            duration = age / 10.0
            hold = y[[0, 1, 2, 8]].copy()
        if not active:
            forced = nav.force(y, k) if inspecting else None
            target, phase = nav.next(y)
        v, mask = inputs(y, target, phase, k, last, duration, 0)
        v[16] = (24 - k * 0.1) / 60.0
        if mode in "ABCD":
            feat = fly.observe(phase, v)
        if not active:
            all_g = anchors(y, list(range(9)), hold)
            if nav.target is not None and np.linalg.norm(y[:2] - nav.target) < 0.32:
                for j in (1, 2, 3, 4):
                    axis = (all_g[j, :2] - y[:2]) / 0.2
                    length = (nav.target - y[:2]) @ axis
                    if 0 < length < 0.2:
                        all_g[j, :2] = y[:2] + axis * max(0.04, length)
            if nav.paused:
                mask[1:] = False
            mask &= nav.allowed(y[:2], all_g)
            mask[0] = True
            ranking = None
            if mode in "ABCD":
                ranking, _ = fly.rank(feat, mask)
            ids = sorted(candidates("E" if mode == "G" else mode, mask, ranking, rng))
            if active_yaw and phase == "navigation" and not nav.paused and forced is None:
                extra_yaw = [j for j in (7, 8) if mask[j]]
                if extra_yaw:
                    ids = sorted(set(ids) | set(extra_yaw))
            if forced is not None:
                assert forced in (0, 7, 8) and not nav.paused
                ids = [forced]
                mask[forced] = True
            assert all(mask[j] for j in ids)
            plans = rollout(y, all_g[ids])
            if mode == "A":
                pick = 0
            else:
                z = pred.predict("E" if mode == "G" else mode, h, past, plans)
                if has_wm_score and forced is None:
                    pick = nav.score_candidates(y, target, z, ids, phase, k)
                else:
                    pick = winner(y, target, z, phase)
            cmd = ids[pick]
            if phase == "navigation" and cmd in (7, 8):
                yaw_nav_count += 1
            hold = all_g[cmd]
            u = plans[pick]
            age = 0
            active = True
            times.append((time.perf_counter_ns() - t0) / 1e6)
            choices.append([k, cmd, ids, float(target[0]), float(target[1])])
        else:
            u = rollout(y, hold[None])[0]

        path = execute(x, u[:2], mass=r.mass)
        assert np.isfinite(path).all()
        x = path[-1]
        age += 1
        mid = observe(path[5], u[0], 10 + 2 * k)
        y = observe(x, u[1], 11 + 2 * k)
        h = h[2:] + [state18(mid), state18(y)]
        past = past[2:] + [u[0], u[1]]
        reached = (
            np.linalg.norm(y[:3] - hold[:3]) < 0.021
            and abs(wrap(y[8] - hold[3])) < 0.045
            and np.linalg.norm(y[3:6]) < 0.065
        )
        if age >= 5 if cmd == 0 else reached or age >= 15:
            active = False
            last = cmd
            duration = age / 10
        speed, _, _, good = judge(path, r.goal)
        clear = r.clearances(path, k)
        if nav.target is None:
            good[:] = False
        trace.append([k, *x[:3], x[8], *y[:2], cmd, float(min(clear))])
        yaw_abs_sum += abs(float(wrap(x[8])))
        err += float(np.linalg.norm(x[:2] - y[:2]))
        bits.append(int(np.packbits(good, bitorder="little").view("<u2")[0]))
        for j, ok in enumerate(good):
            frames += 1
            steady = steady + 1 if ok else 0
            if clear[j] <= 0:
                reason = "collision"
            elif speed[j] > 1 or not 0.3 <= path[j, 2] <= 2:
                reason = "limit"
            elif steady >= 240:
                reason = "ok"
            if reason != "timeout":
                elapsed = frames / 120
                break
        peak = max(peak, float(speed[: j + 1].max()))
        minimum = min(minimum, float(clear[: j + 1].min()))
        if reason != "timeout":
            break

    return {
        "terminal_xyz": path[j, :3].tolist(),
        "mode": mode,
        "seed": seed,
        "fov_deg": int(getattr(r, "fov_deg", 100)),
        "result": reason,
        "seconds": elapsed,
        "frames": frames,
        "peak": peak,
        "clearance": minimum,
        "mean_error": err / len(trace),
        "marker": nav.discovery,
        "marker_fusion": bool(getattr(nav, "use_marker_fusion", False)),
        "yaw_nav_count": int(yaw_nav_count),
        "mean_abs_yaw_deg": float(np.degrees(yaw_abs_sum / len(trace))),
        "trace": trace,
        "decisions": choices,
        "latency": times,
        "stable": bits,
    }
