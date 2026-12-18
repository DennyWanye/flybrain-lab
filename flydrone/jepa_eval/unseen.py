"""Independent, procedurally varied hidden-marker layouts, evaluated separately."""

import json
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .predict import Predict
from .reference import LinearOnly
from .room_sensor import generate, walls
from .rooms import simulate


def unseen(i, trial):
    r = generate((1000 if trial else 2000) + 5 * i + 4, trial)
    rng = np.random.default_rng(r.key + 500000)
    x = rng.uniform(0.46, 0.68)
    thickness = rng.uniform(0.10, 0.21)
    lo, hi = -rng.uniform(0.32, 0.49), rng.uniform(0.32, 0.49)
    side = rng.choice([-1, 1])
    # A central screen, a side wall with a single opening, or an L-shaped screen.
    geo = walls()
    if i % 3 == 1:
        if side == 1:
            lo = -1.25
        else:
            hi = 1.25
    geo.append([x, lo, x + thickness, hi])
    if i % 3 == 2:
        yy = (hi - 0.05) if side == 1 else (lo + 0.05)
        geo.append([x, yy - 0.05, x + thickness + rng.uniform(0.08, 0.16), yy + 0.05])
    for s in [-1, 1]:
        t0 = rng.uniform(0.97, 1.22)
        u0 = rng.uniform(0.83, 0.98)
        geo.append([t0, s * u0 - 0.08, t0 + rng.uniform(0.11, 0.22), s * u0 + 0.08])
    r.boxes = np.array(geo)
    assert r.image(np.zeros(16), 0)[1] is None
    assert r.clearances(np.tile(r.goal[:3], (12, 1)), 0).min() > 0.04
    return r


if __name__ == "__main__":
    trial = sys.argv[1] == "smoke"
    dest = assets / "rooms" / ("extra-dev" if trial else "extra")
    dest.mkdir(exist_ok=True)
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
        for i in range(
            0 if trial or len(sys.argv) < 3 else int(sys.argv[2]), 10 if trial else 60
        ):
            out = dest / f"{i:03d}.json"
            if out.exists():
                continue
            r = unseen(i, trial)
            rows = [
                simulate(r, k, j, fly, linear if k == "G" else model)
                for k in "ABCDEFG"
                for j in ((0,) if k in "EG" else (11, 22, 33))
            ]
            assert len(rows) == 17 and all(a["trace"] and a["decisions"] for a in rows)
            d = {
                "key": r.key,
                "kind": r.kind,
                "layout": i % 3,
                "boxes": r.boxes.tolist(),
                "goal": r.goal.tolist(),
                "rows": rows,
            }
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, allow_nan=False))
            tmp.replace(out)
            print(
                i,
                round(time.monotonic() - start, 2),
                "".join(a["result"][0] for a in rows),
                flush=True,
            )
