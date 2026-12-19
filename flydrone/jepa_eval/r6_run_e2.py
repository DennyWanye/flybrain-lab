"""Round 6 Experiment R6-2: Generic Multi-Step Rollout + Unknown Room Search (M1+M2+M3) Fusion & Ablation.
Tests 120 brand-new unseen hidden-marker rooms (3 static barrier layouts balanced) comparing:
  - Round 5 strongest baseline: G_M123, B_M123, D_M123
  - Geodesic multi-step rollout only (no unknown-guard, no new frontier): G_GeoOnly, B_GeoOnly, D_GeoOnly
  - Geodesic + unknown-space blind-move guard: G_GeoGuard
  - Full Round 6 prior-free generic world model (GWMNav): G_GWM, B_GWM, D_GWM
Every single episode is independently verified at 120 Hz (<1e-7) by r6_audit.audit_r6."""

import json
import os
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .predict import Predict
from .r5_nav import SearchNav5
from .r5_sim import simulate_r5
from .r6_audit import audit_r6
from .r6_nav import GWMNav
from .r6_scenes import search_unseen_r6, verify_disjoint
from .reference import LinearOnly


def make_nav(tag):
    if tag == "M123":
        return SearchNav5(None, m1_fusion=True, m2_antifreeze=True, m3_persist=True, frontier=False)
    if tag == "GeoOnly":
        return GWMNav(
            None,
            use_dynamic_wm=True,
            use_geodesic_wm=True,
            use_unknown_guard=False,
            use_frontier_explore=False,
        )
    if tag == "GeoGuard":
        return GWMNav(
            None,
            use_dynamic_wm=True,
            use_geodesic_wm=True,
            use_unknown_guard=True,
            use_frontier_explore=False,
        )
    if tag == "GWM":
        return GWMNav(
            None,
            use_dynamic_wm=True,
            use_geodesic_wm=True,
            use_unknown_guard=True,
            use_frontier_explore=True,
        )
    raise ValueError(tag)


GROUPS = [
    ("G_M123", "G", "M123"),
    ("G_GeoOnly", "G", "GeoOnly"),
    ("G_GeoGuard", "G", "GeoGuard"),
    ("G_GWM", "G", "GWM"),
    ("B_M123", "B", "M123"),
    ("B_GeoOnly", "B", "GeoOnly"),
    ("B_GWM", "B", "GWM"),
    ("D_M123", "D", "M123"),
    ("D_GeoOnly", "D", "GeoOnly"),
    ("D_GWM", "D", "GWM"),
]


def run_one(i, stage, fly, model, linear):
    r = search_unseen_r6(i, stage)
    rows = []
    for gname, mode, tag in GROUPS:
        seeds = [0] if mode == "G" else [11, 22, 33]
        for seed in seeds:
            nav = make_nav(tag)
            row = simulate_r5(
                r, mode, seed, fly, linear if mode == "G" else model, nav
            )
            row.update(
                group=gname,
                hidden=getattr(nav, "hidden", []),
                marker_updates=getattr(nav, "marker_updates", 0),
                dyn_confirmations=getattr(nav, "dyn_confirmations", 0),
                unknown_blocks=getattr(nav, "unknown_blocks", 0),
                antifreeze_triggers=getattr(nav, "antifreeze_triggers", 0),
            )
            row["audit"] = audit_r6(r, row)
            rows.append(row)
    return {
        "key": int(r.key),
        "kind": int(r.kind),
        "layout": int(i % 3),
        "goal": r.goal.tolist(),
        "boxes": r.boxes.tolist(),
        "rows": rows,
    }


def main():
    stage = sys.argv[1]
    assert stage in ("smoke", "full")
    n_cases = 10 if stage == "smoke" else 120
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    verify_disjoint()
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    dest = assets / "round6" / f"e2-{stage}"
    dest.mkdir(parents=True, exist_ok=True)

    fly = Fly()
    model = Predict()
    model.beta = dict(np.load(assets / "linear.npz"))
    linear = LinearOnly()
    t_start = time.monotonic()

    with t.jit.optimized_execution(False):
        for i in range(offset, n_cases, stride):
            f = dest / f"{i:03d}.json"
            if f.exists():
                continue
            t0 = time.monotonic()
            d = run_one(i, stage, fly, model, linear)
            tmp = f.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
            tmp.replace(f)
            if i % 10 == 0 or stage == "smoke":
                g_res = "".join(r["result"][0] for r in d["rows"][:4])
                print(
                    f"R6-E2 {i:03d} (lay={i%3}) G={g_res} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
