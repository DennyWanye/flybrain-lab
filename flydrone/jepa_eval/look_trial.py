"""Fourth round. True yaw manoeuvres, matched observation blackout and view choice."""

import json
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .look import Look
from .predict import Predict
from .reference import LinearOnly
from .room_audit import audit
from .room_sensor import ANGLES, generate
from .rooms import simulate
from .unseen import unseen

dest = assets / "look"
GROUPS = ["G0", "GX", "GT", "GM", "GE", "B0", "BE", "D0", "DE"]


def case(i, trial):
    if trial and i in (0, 1):
        return generate(150000 + i + 1, True)
    if i % 2 == 0:
        return generate((155000 if trial else 170000) + 5 * i + 3, trial)
    return unseen((35001 if trial else 39000) + i // 2, trial)


def sanity():
    nav = Look(None, "M")
    y = np.zeros(16)
    nav.scans.append(np.array([[0.40, 0.0], [0.90, 0.0], [0.0, -0.8]]))
    nav.refresh(y, np.full_like(ANGLES, np.nan))
    assert len(nav.scans[0]) == 3
    nav.refresh(y, np.full_like(ANGLES, 0.7))
    np.testing.assert_allclose(nav.scans[0], [[0.90, 0.0], [0.0, -0.8]])
    assert (
        len(
            {case(i, True).key for i in range(10)}
            | {case(i, False).key for i in range(120)}
        )
        == 130
    )


def paired(x, y):
    # Same triggers and motor execution through the end of the outward and return sweep.
    assert x["turns"] == y["turns"] and x["end"] == y["end"]
    if x["turns"]:
        first = x["turns"][0][0]
        stop = x["end"] if x["end"] is not None else len(x["trace"])
        assert x["trace"][:stop] == y["trace"][:stop]
        assert x["hidden"] == [k for k in range(first + 1, stop) if not k % 2]
        assert not y["hidden"]
        if len(x["turns"]) == 2:
            assert sum(k[1] for k in x["turns"]) == 15


def run(i, trial, fly, model, linear):
    r = case(i, trial)
    rows = []
    for group in GROUPS:
        mode, version = group
        for seed in [0] if mode == "G" else [11, 22, 33]:
            nav = Look(None if r.kind == 4 else r.goal[:2].copy(), version)
            row = simulate(
                r,
                mode,
                seed,
                fly,
                linear if mode == "G" else model,
                navigator=lambda target, n=nav: n,
            )
            row.update(
                group=group,
                turns=nav.turns,
                end=nav.end,
                hidden=nav.hidden,
                changes=nav.changes,
                vantages=nav.vantages,
            )
            assert row["trace"] and row["decisions"] and row["mode"] == mode
            for k, cmd in nav.turns:
                assert [k, cmd] in [d[:2] for d in row["decisions"]]
            row["audit"] = audit(r, row)
            rows.append(row)
    assert len(rows) == 17
    paired(rows[1], rows[2])
    if trial:
        old = simulate(r, "G", 0, None, linear)
        assert old["trace"] == rows[0]["trace"] and old["result"] == rows[0]["result"]
    return {
        "key": r.key,
        "kind": r.kind,
        "rows": rows,
        "goal": r.goal.tolist(),
        "boxes": r.boxes.tolist(),
    }


def main():
    trial_name, folder, offset, step = sys.argv[1:]
    assert trial_name in ("smoke", "full")
    trial = trial_name == "smoke"
    out = dest / folder
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    sanity()
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    fly = Fly()
    model = Predict()
    model.beta = dict(np.load(assets / "linear.npz"))
    linear = LinearOnly()
    print("weights", list(fly.models), list(model.models), list(linear.beta))
    with t.jit.optimized_execution(False):
        for i in range(int(offset), 10 if trial else 120, int(step)):
            path = out / f"{i:03d}.json"
            if path.exists():
                continue
            before = time.monotonic()
            d = run(i, trial, fly, model, linear)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
            tmp.replace(path)
            rr = d["rows"]
            print(
                i,
                d["kind"],
                "".join(a["result"][0] for a in rr),
                sum(bool(a["turns"]) for a in rr),
                sum(len(a["vantages"]) for a in rr),
                round(time.monotonic() - before, 2),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
