"""Experiment E2: Post-Discovery Search Navigation Mechanism Ablation & Fix Validation
on 120 brand-new unseen hidden-marker rooms (3 barrier layouts balanced).
Tests linear ablation (G0, GE, G_M1, G_M12, G_M123, G_Nav5) + Fly Brain (B0, BE, B_Nav5, D0, DE, D_Nav5)."""

import json
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .look import Look
from .predict import Predict
from .r5_audit import audit_r5
from .r5_nav import SearchNav5
from .r5_scenes import search_unseen, verify_disjoint
from .r5_sim import simulate_r5
from .reference import LinearOnly


def make_nav(tag):
    if tag == "0":
        return Look(None, "0")
    if tag == "E":
        return Look(None, "E")
    if tag == "M1":
        return SearchNav5(None, m1_fusion=True, m2_antifreeze=False, m3_persist=False, frontier=False)
    if tag == "M12":
        return SearchNav5(None, m1_fusion=True, m2_antifreeze=True, m3_persist=False, frontier=False)
    if tag == "M123":
        return SearchNav5(None, m1_fusion=True, m2_antifreeze=True, m3_persist=True, frontier=False)
    if tag == "Nav5":
        return SearchNav5(None, m1_fusion=True, m2_antifreeze=True, m3_persist=True, frontier=True)
    raise ValueError(tag)


GROUPS = [
    ("G0", "G", "0"),
    ("GE", "G", "E"),
    ("G_M1", "G", "M1"),
    ("G_M12", "G", "M12"),
    ("G_M123", "G", "M123"),
    ("G_Nav5", "G", "Nav5"),
    ("B0", "B", "0"),
    ("BE", "B", "E"),
    ("B_M123", "B", "M123"),
    ("B_Nav5", "B", "Nav5"),
    ("D0", "D", "0"),
    ("DE", "D", "E"),
    ("D_M123", "D", "M123"),
    ("D_Nav5", "D", "Nav5"),
]


def run_one(i, trial, fly, model, linear):
    r = search_unseen(i, trial)
    rows = []
    for gname, mode, nav_tag in GROUPS:
        seeds = [0] if mode == "G" else [11, 22, 33]
        for seed in seeds:
            nav = make_nav(nav_tag)
            row = simulate_r5(
                r, mode, seed, fly, linear if mode == "G" else model, nav
            )
            row.update(
                group=gname,
                turns=getattr(nav, "turns", []),
                end=getattr(nav, "end", None),
                hidden=getattr(nav, "hidden", []),
                vantages=getattr(nav, "vantages", []),
                marker_updates=getattr(nav, "marker_updates", 0),
                false_pause_suppressed=getattr(nav, "false_pause_suppressed", 0),
                antifreeze_triggers=getattr(nav, "antifreeze_triggers", 0),
            )
            row["audit"] = audit_r5(r, row)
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
    trial = stage == "smoke"
    n_cases = 10 if trial else 120
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    verify_disjoint()
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    dest = assets / "round5" / ("e2-smoke" if trial else "e2-full")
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
            d = run_one(i, trial, fly, model, linear)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
            tmp.replace(f)
            res_str = "".join(r["result"][0] for r in d["rows"][:6])
            print(
                f"E2 {i:03d} (lay={i%3}) G={res_str} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
