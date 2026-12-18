"""Post-hoc analysis only. Count returns from the moving surface just before impact."""

import json

import numpy as np

from .bridge import assets
from .room_sensor import ANGLES, RANGE, depth, generate


def scan_visibility(i):
    r = generate(i)
    log = json.loads((assets / "rooms" / "paired" / f"{i:03d}.json").read_text())[
        "rows"
    ][-1]
    assert log["mode"] == "G" and r.kind == 3
    if log["result"] != "collision":
        return None
    # Use the beginning of the sensor interval, not the final pose after the motion.
    records = []
    for k in range(0, len(log["trace"]), 2):
        x, y, yaw = (
            (0.0, 0.0, 0.0) if k == 0 else np.array(log["trace"][k - 1])[[1, 2, 4]]
        )
        xy = np.array([x, y])
        obstacle = depth(xy, ANGLES + yaw, r.motion[12 * k : 12 * k + 1])
        wall = depth(xy, ANGLES + yaw, r.boxes)
        count = int(((obstacle <= RANGE) & (obstacle < wall) & ~r.drops[k]).sum())
        age = log["seconds"] - 0.1 * k
        records.append((age, count))
    return [
        i,
        log["seconds"],
        max(n for age, n in records if age <= 0.5000001),
        max(n for age, n in records),
        min((age for age, n in records if n), default=None),
    ]


if __name__ == "__main__":
    rows = [p for p in (scan_visibility(i) for i in range(3, 300, 5)) if p]
    print(
        "G crossing collisions",
        len(rows),
        "no depth return in last 0.5 s",
        sum(r[2] == 0 for r in rows),
        "no return during entire run",
        sum(r[3] == 0 for r in rows),
        "max 3 returns during last 0.5 s",
        sum(r[2] < 4 for r in rows),
    )
    (assets / "rooms" / "side-depth.json").write_text(json.dumps(rows))
