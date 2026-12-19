"""Round 6 Experiment R6-3: Hybrid Stress Test — Unknown Static Barrier Room + Hidden Marker + Moving Obstacle.
Tests 60 brand-new hybrid rooms (kind=5, 3 barrier layouts balanced) comparing:
  - G_M123, B_M123 (Round 5 search navigator without dynamic multi-step rollout)
  - G_WM5, B_WM5 (Round 5 hardcoded-prior WMNav + M1 marker wrap -> demonstrates brittle domain-prior failure!)
  - G_GWM, B_GWM, D_GWM (Round 6 unified zero-prior generic multi-step world model)
Every single episode is independently verified at 120 Hz (<1e-7) by r6_audit.audit_r6."""

import json
import os
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .predict import Predict
from .r5_audit import fuse_marker_obs
from .r5_nav import SearchNav5, WMNav
from .r5_sim import simulate_r5
from .r6_audit import audit_r6
from .r6_nav import GWMNav
from .r6_scenes import search_dynamic_r6, verify_disjoint
from .reference import LinearOnly


class WM5WithMarker(WMNav):
    """Adds causal M1 marker localization to Round 5 WMNav so it can be fairly evaluated on kind=5."""

    def __init__(self):
        super().__init__(None, active_look=None)
        self.use_marker_fusion = True

    def sense(self, y, image, k):
        super().sense(y, image, k)
        marker = image[1]
        if marker is not None:
            if self.target is None:
                self.target = fuse_marker_obs(None, y, marker)
                self.discovery = k
            else:
                self.target = fuse_marker_obs(self.target, y, marker)


GROUPS = [
    ("G_M123", "G", lambda: SearchNav5(None, m1_fusion=True, m2_antifreeze=True, m3_persist=True)),
    ("G_WM5", "G", lambda: WM5WithMarker()),
    ("G_GWM", "G", lambda: GWMNav(None)),
    ("B_M123", "B", lambda: SearchNav5(None, m1_fusion=True, m2_antifreeze=True, m3_persist=True)),
    ("B_WM5", "B", lambda: WM5WithMarker()),
    ("B_GWM", "B", lambda: GWMNav(None)),
    ("D_GWM", "D", lambda: GWMNav(None)),
]


def run_one(i, stage, fly, model, linear):
    r = search_dynamic_r6(i, stage)
    rows = []
    for gname, mode, nav_fn in GROUPS:
        seeds = [0] if mode == "G" else [11, 22, 33]
        for seed in seeds:
            nav = nav_fn()
            row = simulate_r5(
                r, mode, seed, fly, linear if mode == "G" else model, nav
            )
            row.update(
                group=gname,
                hidden=getattr(nav, "hidden", []),
                marker_updates=getattr(nav, "marker_updates", 0),
                dyn_confirmations=getattr(nav, "dyn_confirmations", 0),
                unknown_blocks=getattr(nav, "unknown_blocks", 0),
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
    n_cases = 10 if stage == "smoke" else 60
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    verify_disjoint()
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    dest = assets / "round6" / f"e3-{stage}"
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
                g_res = "".join(r["result"][0] for r in d["rows"][:3])
                print(
                    f"R6-E3 {i:03d} (lay={i%3}) G={g_res} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
