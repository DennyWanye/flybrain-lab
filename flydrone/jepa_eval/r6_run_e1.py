"""Round 6 Experiment R6-1: Prior-Free Generic Multi-Step Rollout on Dynamic Crossing.
Tests 3 crossing regimes (std, randphase, shifted out-of-prior) comparing:
  - Single-step baselines: G0, B0
  - Round 5 hardcoded-prior prototype: G_WM5, B_WM5, D_WM5
  - Round 6 zero-prior generic multi-step world model: G_GWM, B_GWM, D_GWM
Every single episode is independently verified at 120 Hz (<1e-7) by r6_audit.audit_r6."""

import json
import os
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .look import Look
from .predict import Predict
from .r5_nav import WMNav
from .r5_sim import simulate_r5
from .r6_audit import audit_r6
from .r6_nav import GWMNav
from .r6_scenes import (
    crossing_randphase_r6,
    crossing_shifted_r6,
    crossing_std_r6,
    verify_disjoint,
)
from .reference import LinearOnly


def run_one(regime, i, stage, fly, model, linear):
    if regime == "std":
        r = crossing_std_r6(i, stage)
    elif regime == "randphase":
        r = crossing_randphase_r6(i, stage)
    elif regime == "shifted":
        r = crossing_shifted_r6(i, stage)
    else:
        raise ValueError(regime)

    specs = [
        ("G0", "G", lambda: Look(r.goal[:2].copy(), "0")),
        ("G_WM5", "G", lambda: WMNav(r.goal[:2].copy(), active_look=None)),
        ("G_GWM", "G", lambda: GWMNav(r.goal[:2].copy())),
        ("B0", "B", lambda: Look(r.goal[:2].copy(), "0")),
        ("B_WM5", "B", lambda: WMNav(r.goal[:2].copy(), active_look=None)),
        ("B_GWM", "B", lambda: GWMNav(r.goal[:2].copy())),
        ("D_WM5", "D", lambda: WMNav(r.goal[:2].copy(), active_look=None)),
        ("D_GWM", "D", lambda: GWMNav(r.goal[:2].copy())),
    ]
    rows = []
    for gname, mode, nav_fn in specs:
        seeds = [0] if mode == "G" else [11, 22, 33]
        for seed in seeds:
            nav = nav_fn()
            row = simulate_r5(
                r, mode, seed, fly, linear if mode == "G" else model, nav
            )
            row.update(
                group=gname,
                hidden=getattr(nav, "hidden", []),
                dyn_confirmations=getattr(nav, "dyn_confirmations", 0),
                unknown_blocks=getattr(nav, "unknown_blocks", 0),
                antifreeze_triggers=getattr(nav, "antifreeze_triggers", 0),
            )
            row["audit"] = audit_r6(r, row)
            rows.append(row)

    return {
        "key": int(r.key),
        "kind": int(r.kind),
        "regime": regime,
        "goal": r.goal.tolist(),
        "boxes": r.boxes.tolist(),
        "rows": rows,
    }


def main():
    stage = sys.argv[1]
    assert stage in ("smoke", "full")
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    verify_disjoint()
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    dest = assets / "round6" / f"e1-{stage}"
    dest.mkdir(parents=True, exist_ok=True)

    fly = Fly()
    model = Predict()
    model.beta = dict(np.load(assets / "linear.npz"))
    linear = LinearOnly()
    t_start = time.monotonic()

    regimes = [
        ("std", 10 if stage == "smoke" else 120),
        ("randphase", 10 if stage == "smoke" else 120),
        ("shifted", 10 if stage == "smoke" else 60),
    ]
    tasks = [(reg, i) for reg, n in regimes for i in range(n)]
    with t.jit.optimized_execution(False):
        for idx in range(offset, len(tasks), stride):
            reg, i = tasks[idx]
            f = dest / f"{reg}-{i:03d}.json"
            if f.exists():
                continue
            t0 = time.monotonic()
            d = run_one(reg, i, stage, fly, model, linear)
            tmp = f.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
            tmp.replace(f)
            if i % 15 == 0 or stage == "smoke":
                g_res = "".join(r["result"][0] for r in d["rows"][:3])
                print(
                    f"R6-E1 {reg:9s} {i:03d} G={g_res} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
