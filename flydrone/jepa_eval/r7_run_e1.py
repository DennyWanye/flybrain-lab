"""Round 7 Experiment R7-1: Bio-Inspired Wide-Angle Compound Eye on Dynamic Crossing.
Tests 2 crossing regimes (randphase: 90 rooms, shifted out-of-prior: 60 rooms = 150 brand-new rooms)
comparing strictly paired:
  - Exact Round 6 100 deg baseline: G_R6_100, B_R6_100
  - Unified zero-prior GWMNavR7 across 100 deg (+-50) vs 180 deg (+-90) vs 270 deg (+-135):
    G_100, G_180, G_270 (full-candidate MPC),
    B_100, B_180, B_270 (Fly + Linear),
    D_100, D_180, D_270 (Fly + JEPA).
Every single episode is independently verified at 120 Hz (<1e-7) by r7_audit.audit_r7."""

import json
import os
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .predict import Predict
from .r6_nav import GWMNav
from .r7_audit import audit_r7, classify_collision_r7
from .r7_nav import GWMNavR7
from .r7_scenes import crossing_randphase_r7, crossing_shifted_r7, verify_disjoint
from .r7_sim import simulate_r7
from .reference import LinearOnly

GROUPS = [
    ("G_R6_100", "G", 100, "r6"),
    ("G_100", "G", 100, "r7"),
    ("G_180", "G", 180, "r7"),
    ("G_270", "G", 270, "r7"),
    ("B_R6_100", "B", 100, "r6"),
    ("B_100", "B", 100, "r7"),
    ("B_180", "B", 180, "r7"),
    ("B_270", "B", 270, "r7"),
    ("D_100", "D", 100, "r7"),
    ("D_180", "D", 180, "r7"),
    ("D_270", "D", 270, "r7"),
]


def run_one(regime, i, stage, fly, model, linear):
    fn = crossing_randphase_r7 if regime == "randphase" else crossing_shifted_r7
    rooms_by_fov = {fov: fn(i, stage, fov_deg=fov) for fov in (100, 180, 270)}
    r100 = rooms_by_fov[100]
    assert rooms_by_fov[180].key == r100.key and rooms_by_fov[270].key == r100.key

    rows = []
    for gname, mode, fov, kind_nav in GROUPS:
        r = rooms_by_fov[fov]
        seeds = [0] if mode == "G" else [11, 22, 33]
        for seed in seeds:
            if kind_nav == "r6":
                nav = GWMNav(r.goal[:2].copy())
            else:
                nav = GWMNavR7(r.goal[:2].copy(), fov_deg=fov, active_yaw=False, occlusion_risk=False)
            row = simulate_r7(
                r, mode, seed, fly, linear if mode == "G" else model, nav
            )
            row.update(
                group=gname,
                hidden=getattr(nav, "hidden", []),
                dyn_confirmations=getattr(nav, "dyn_confirmations", 0),
                unknown_blocks=getattr(nav, "unknown_blocks", 0),
                antifreeze_triggers=getattr(nav, "antifreeze_triggers", 0),
                collision_diag=classify_collision_r7(r, row),
            )
            row["audit"] = audit_r7(r, row)
            rows.append(row)

    return {
        "key": int(r100.key),
        "kind": int(r100.kind),
        "regime": regime,
        "goal": r100.goal.tolist(),
        "boxes": r100.boxes.tolist(),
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
    dest = assets / "round7" / f"e1-{stage}"
    dest.mkdir(parents=True, exist_ok=True)

    fly = Fly()
    model = Predict()
    model.beta = dict(np.load(assets / "linear.npz"))
    linear = LinearOnly()
    t_start = time.monotonic()

    regimes = [
        ("randphase", 10 if stage == "smoke" else 90),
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
            if i % 10 == 0 or stage == "smoke":
                g_res = "".join(r["result"][0] for r in d["rows"][:4])
                print(
                    f"R7-E1 {reg:9s} {i:03d} G={g_res} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
