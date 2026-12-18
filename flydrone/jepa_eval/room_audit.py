"""Replay actual chosen virtual actions. No policy inference or future labels."""

import json
import sys
import time

import numpy as np

from .bridge import assets
from .room_sensor import TICKS, Odometry, generate
from .unseen import unseen
from .world import HOVER, anchors, execute, rollout, wrap


def audit(r, row):
    o = Odometry()
    x = np.zeros(16)
    x[2] = 1
    x[12:] = HOVER

    def measured(s, m, idx):
        return o.update(s[3:6], s[2], s[6:9], s[9:12], m, r.noise[idx])

    for j in range(10):
        u = np.full(4, HOVER)
        x = execute(x, u[None], mass=r.mass)[-1]
        y = measured(x, u, j)
    events = {d[0]: d for d in row["decisions"]}
    assert len(events) == len(row["latency"]) > 0
    assert all(cmd in ids for _, cmd, ids, *_ in events.values())
    goal = r.goal[:2] if r.kind != 4 else None
    anchor = np.array([0.0, 0.0, 1.0, 0.0])
    target_frame = None
    blocks = []
    busy = False
    cmd = age = 0
    withheld = set(row.get("hidden", []))
    for k, log in enumerate(row["trace"]):
        if goal is None and k % 2 == 0 and k not in withheld:
            _, m = r.image(x, k)
            if m is not None:
                ca, sa = np.cos(y[8]), np.sin(y[8])
                goal = y[:2] + np.array([ca * m[0] - sa * m[1], sa * m[0] + ca * m[1]])
                target_frame = k
        if k in events:
            if busy:
                assert cmd != 0 and events[k][1] == 0 and events[k][2] == [0]
                anchor = y[[0, 1, 2, 8]].copy()
            cmd = events[k][1]
            age = 0
            anchor = anchors(y, [cmd], anchor)[0]
            if (
                cmd in (1, 2, 3, 4)
                and goal is not None
                and np.linalg.norm(goal - y[:2]) < 0.32
            ):
                unit = (anchor[:2] - y[:2]) / 0.2
                step = (goal - y[:2]) @ unit
                if 0 < step < 0.2:
                    anchor[:2] = y[:2] + max(0.04, step) * unit
        assert cmd == log[7]
        controls = rollout(y, anchor[None])[0, :2]
        path = execute(x, controls, mass=r.mass)
        measured(path[5], controls[0], 10 + 2 * k)
        x = path[-1]
        y = measured(x, controls[1], 11 + 2 * k)
        age += 1
        reached = (
            np.linalg.norm(y[:3] - anchor[:3]) < 0.021
            and abs(wrap(y[8] - anchor[3])) < 0.045
            and np.linalg.norm(y[3:6]) < 0.065
        )
        busy = age < 5 if cmd == 0 else (not reached and age < 15)
        assert abs(wrap(x[8] - log[4])) < 1e-7
        assert np.max(np.abs(x[:3] - log[1:4])) < 1.0e-7, (
            r.key,
            row["mode"],
            row["seed"],
            k,
            log[1:4],
            x[:3],
            events.get(k),
        )
        blocks.append(path)
    assert target_frame == row["marker"]
    state = np.vstack(blocks)
    valid = (
        (np.linalg.norm(state[:, :3] - r.goal[:3], axis=1) <= 0.1)
        & (np.linalg.norm(state[:, 3:6], axis=1) <= 0.1)
        & (abs(wrap(state[:, 8] - r.goal[3])) <= np.pi / 18)
    )
    if r.kind == 4:
        valid[: 12 * target_frame if target_frame is not None else len(state)] = False
    recorded = (
        np.unpackbits(
            np.array(row["stable"], dtype="<u2").view("u1"), bitorder="little"
        )
        .reshape(-1, 16)[:, :12]
        .reshape(-1)
    )
    assert np.array_equal(valid, recorded)
    # Recompute distance directly, with an independently indexed motion timeline.
    a = state[:, :2]
    clearance = np.full(len(state), 1.0e6)

    def reduce(box):
        dx = np.maximum(0.0, np.maximum(box[..., 0] - a[:, 0], a[:, 0] - box[..., 2]))
        dy = np.maximum(0.0, np.maximum(box[..., 1] - a[:, 1], a[:, 1] - box[..., 3]))
        np.minimum(clearance, np.hypot(dx, dy) - 0.1, out=clearance)

    for box in r.boxes:
        reduce(box)
    if r.kind == 3:
        reduce(r.motion[1 : len(state) + 1])
    speed = np.linalg.norm(state[:, 3:6], axis=1)
    danger = (clearance <= 0) | (speed > 1) | (state[:, 2] < 0.3) | (state[:, 2] > 2.0)
    first = int(np.argmax(danger)) if danger.any() else TICKS * 12
    n = valid.tobytes().find(bytes([1]) * 240)
    reached = n + 239 if n >= 0 else TICKS * 12
    last = min(reached, first, TICKS * 12 - 1)
    reason = "timeout"
    if reached <= last:
        reason = "ok"
    if first <= last:
        reason = "collision" if clearance[first] <= 0 else "limit"
    assert (
        row["result"] == reason
        and row["frames"] == last + 1
        and abs(row["seconds"] - (last + 1) / 120) < 1.0e-8
    )
    if "terminal_xyz" in row:
        np.testing.assert_allclose(row["terminal_xyz"], state[last, :3], atol=1e-7)
        assert abs(row["clearance"] - clearance[: last + 1].min()) < 1e-7
        assert abs(row["peak"] - speed[: last + 1].max()) < 1e-7
    return [
        reason,
        last + 1,
        clearance[: last + 1].min(),
        speed[: last + 1].max(),
        *state[last, :3],
    ]


def verify(folder, i):
    trial = folder in ("second", "extra-dev", "stop-check")
    r = unseen(i, trial) if "extra" in folder else generate(i, trial)
    d = json.loads((assets / "rooms" / folder / f"{i:03d}.json").read_text())
    assert (
        d["key"] == r.key
        and np.array_equal(r.goal, d["goal"])
        and d["boxes"] == r.boxes.tolist()
    )
    assert len(d["rows"]) == 17
    result = [audit(r, row) for row in d["rows"]]
    if folder == "paired" and i % 5 == 3:
        other = json.loads((assets / "rooms" / "wide" / f"{r.key}.json").read_text())
        assert r.key == other["key"]
        result.append(audit(r, other["row"]))
    return result


if __name__ == "__main__":
    folder = sys.argv[1]
    total = {
        "stop-check": 10,
        "second": 10,
        "paired": 300,
        "extra": 60,
        "extra-dev": 10,
    }[folder]
    out = assets / "rooms" / ("verified-" + folder)
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    for i in range(total):
        dest = out / f"{i:03}.json"
        if dest.exists():
            continue
        while not (assets / "rooms" / folder / dest.name).exists():
            if time.monotonic() - started > 900:
                raise TimeoutError(folder)
            time.sleep(1)
        dest.write_text(json.dumps(verify(folder, i)))
        if i % 10 == 9:
            print(folder, i + 1, round(time.monotonic() - started, 2), flush=True)
