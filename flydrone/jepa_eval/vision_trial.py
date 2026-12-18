"""Third round. Matched comparisons on fresh seeds with blinded controllers."""

import json
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .eye import Eye, base
from .perception import Memory
from .predict import Predict
from .reference import LinearOnly
from .room_audit import audit
from .room_sensor import generate
from .rooms import Navigator, simulate
from .unseen import unseen


def scenario(i, trial):
    if trial and i in (0, 1):
        return generate(30000 + i + 1, True)
    if i % 2 == 0:
        return generate((60000 if trial else 70000) + 5 * i + 3, trial)
    return unseen((4000 if trial else 6000) + i // 2, trial)


ARMS = ["G0", "GM", "GP", "GV", "B0", "BV", "D0", "DP", "DV"]


def one_scene(i, trial, fly, model, linear, eye):
    room = scenario(i, trial)
    eye.cache.clear()
    rows = []
    start = len(eye.times)
    for tag in ARMS:
        k, variant = tag
        for seed in (0,) if k == "G" else (11, 22, 33):
            navs = []

            def make(target, variant=variant, navs=navs):
                nav = (
                    Navigator(target)
                    if variant == "0"
                    else Memory(target, variant, eye)
                )
                navs.append(nav)
                return nav

            data = simulate(
                room, k, seed, fly, linear if k == "G" else model, navigator=make
            )
            nav = navs[0]
            assert data["trace"] and data["decisions"]
            data.update(
                tag=tag,
                motion=getattr(nav, "counters", [0] * 7),
                eye=getattr(nav, "records", []),
            )
            assert len(data["eye"]) == data["motion"][1]
            rows.append(data)
    assert len(rows) == 19
    return {
        "key": room.key,
        "kind": room.kind,
        "goal": room.goal.tolist(),
        "boxes": room.boxes.tolist(),
        "rows": rows,
        "uncached_ms": eye.times[start:],
    }


def main():
    stage, folder, first, step = sys.argv[1:]
    trial = stage == "smoke"
    assert stage in ("smoke", "full")
    dest = base / folder
    dest.mkdir(exist_ok=True)
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    start = time.monotonic()
    fly = Fly()
    predictor = Predict()
    predictor.beta = dict(np.load(assets / "linear.npz"))
    linear = LinearOnly()
    eye = Eye()
    with t.jit.optimized_execution(False):
        print("reference", eye.validate(), flush=True)
        for i in range(int(first), 10 if trial else 120, int(step)):
            path = dest / f"{i:03d}.json"
            if path.exists():
                continue
            before = time.monotonic()
            d = one_scene(i, trial, fly, predictor, linear, eye)
            r = scenario(i, trial)
            for row in d["rows"]:
                row["audit"] = audit(r, row)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
            tmp.replace(path)
            print(
                i,
                d["kind"],
                "".join(a["result"][0] for a in d["rows"]),
                np.sum([x["motion"] for x in d["rows"]], axis=0).tolist(),
                len(d["uncached_ms"]),
                round(time.monotonic() - before, 2),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
