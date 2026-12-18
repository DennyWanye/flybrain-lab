"""Bounded offline trials. No device interface or network service."""

import json
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .local_map import Navigator
from .predict import Predict
from .race import candidates, inputs, judge, winner
from .reference import LinearOnly
from .room_sensor import TICKS, Odometry, generate
from .world import HOVER, anchors, execute, rollout, state18, wrap


def simulate(r, mode, seed, fly, pred, navigator=Navigator):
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
    # Map is initially blank. For search, no target coordinates are supplied.
    nav = navigator(None if r.kind == 4 else r.goal[:2].copy())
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
    for k in range(TICKS):
        # Only a finite, noisy depth strip and an occasional observed marker.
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
            # Shorten only the final approach. Preserve each action direction.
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
            if forced is not None:
                assert forced in (7, 8) and phase == "heading" and not nav.paused
                ids = [forced]
                mask[forced] = True
            assert all(mask[j] for j in ids)
            plans = rollout(y, all_g[ids])
            pick = (
                0
                if mode == "A"
                else winner(
                    y,
                    target,
                    pred.predict("E" if mode == "G" else mode, h, past, plans),
                    phase,
                )
            )
            cmd = ids[pick]
            hold = all_g[cmd]
            u = plans[pick]
            age = 0
            active = True
            times.append((time.perf_counter_ns() - t0) / 1e6)
            choices.append([k, cmd, ids, *target[:2]])
        else:
            u = rollout(y, hold[None])[0]
        path = execute(x, u[:2], mass=r.mass)
        assert np.isfinite(path).all()
        x = path[-1]
        age += 1
        # Every sample in the history is measured, including the intervening 50 ms slot.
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
        # Only the scoring path below can see the actual goal/room.
        speed, _, _, good = judge(path, r.goal)
        clear = r.clearances(path, k)
        if nav.target is None:
            good[:] = False
        # Keep complete integration blocks for replay. Report terminal quantities
        # only through the exact 120 Hz stop sample.
        trace.append([k, *x[:3], x[8], *y[:2], cmd, float(min(clear))])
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
        "result": reason,
        "seconds": elapsed,
        "frames": frames,
        "peak": peak,
        "clearance": minimum,
        "mean_error": err / len(trace),
        "marker": nav.discovery,
        "trace": trace,
        "decisions": choices,
        "latency": times,
        "stable": bits,
    }


def run(i, trial, fly, model, linear):
    r = generate(i, trial)
    rows = [
        simulate(r, k, j, fly, linear if k == "G" else model)
        for k in "ABCDEFG"
        for j in ((0,) if k in "EG" else (11, 22, 33))
    ]
    assert len(rows) == 17 and all(row["trace"] and row["decisions"] for row in rows)
    return {
        "key": r.key,
        "kind": r.kind,
        "boxes": r.boxes.tolist(),
        "goal": r.goal.tolist(),
        "rows": rows,
    }


if __name__ == "__main__":
    stage, folder, offset, stride = sys.argv[1:]
    assert stage in ["smoke", "full"]
    trial = stage == "smoke"
    out = assets / "rooms" / folder
    out.mkdir(exist_ok=True)
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    start = time.monotonic()
    fly = Fly()
    model = Predict()
    model.beta = dict(np.load(assets / "linear.npz"))
    linear = LinearOnly()
    with t.jit.optimized_execution(False):
        for i in range(int(offset), 10 if trial else 300, int(stride)):
            f = out / f"{i:03d}.json"
            if f.exists():
                continue
            t0 = time.monotonic()
            d = run(i, trial, fly, model, linear)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
            tmp.replace(f)
            print(
                i,
                round(time.monotonic() - t0, 2),
                "".join(row["result"][0] for row in d["rows"]),
                round(time.monotonic() - start, 2),
                flush=True,
            )
