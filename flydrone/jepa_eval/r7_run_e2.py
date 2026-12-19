"""Round 7 Experiment R7-2: Unknown Static Occluded Room Search (Direction A Wide-FOV + Direction B Monocular Active Perception).
Tests 120 brand-new unseen hidden-marker rooms (40 each L0/L1/L2) strictly paired across 14 groups:
  - Exact Round 6 baseline (100 deg locked): G_R6_100, B_R6_100
  - Direction A (Wide FOV, identical zero-prior GWMNavR7):
    G_100, G_180, G_270, B_100, B_180, B_270, D_270
  - Direction B (Monocular +-50 deg Look-Where-You-Go + Occlusion-Aware Risk Field):
    G_LWYG_NoRisk, G_LWYG_Risk, B_LWYG_NoRisk, B_LWYG_Risk, D_LWYG_Risk.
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
from .r7_scenes import search_unseen_r7, verify_disjoint
from .r7_sim import simulate_r7
from .reference import LinearOnly

GROUPS = [
    ("G_R6_100", "G", 100, "r6"),
    ("G_100", "G", 100, dict(active_yaw=False, occlusion_risk=False)),
    ("G_180", "G", 180, dict(active_yaw=False, occlusion_risk=False)),
    ("G_270", "G", 270, dict(active_yaw=False, occlusion_risk=False)),
    ("G_LWYG_NoRisk", "G", 100, dict(active_yaw=True, occlusion_risk=False)),
    ("G_LWYG_Risk", "G", 100, dict(active_yaw=True, occlusion_risk=True)),
    ("B_R6_100", "B", 100, "r6"),
    ("B_100", "B", 100, dict(active_yaw=False, occlusion_risk=False)),
    ("B_180", "B", 180, dict(active_yaw=False, occlusion_risk=False)),
    ("B_270", "B", 270, dict(active_yaw=False, occlusion_risk=False)),
    ("D_270", "D", 270, dict(active_yaw=False, occlusion_risk=False)),
    ("B_LWYG_NoRisk", "B", 100, dict(active_yaw=True, occlusion_risk=False)),
    ("B_LWYG_Risk", "B", 100, dict(active_yaw=True, occlusion_risk=True)),
    ("D_LWYG_Risk", "D", 100, dict(active_yaw=True, occlusion_risk=True)),
]


def run_one(i, stage, fly, model, linear):
    rooms_by_fov = {fov: search_unseen_r7(i, stage, fov_deg=fov) for fov in (100, 180, 270)}
    r100 = rooms_by_fov[100]
    assert rooms_by_fov[180].key == r100.key and rooms_by_fov[270].key == r100.key

    rows = []
    for gname, mode, fov, kw in GROUPS:
        r = rooms_by_fov[fov]
        seeds = [0] if mode == "G" else [11, 22, 33]
        for seed in seeds:
            nav = GWMNav(None) if kw == "r6" else GWMNavR7(None, fov_deg=fov, **kw)
            row = simulate_r7(
                r, mode, seed, fly, linear if mode == "G" else model, nav
            )
            row.update(
                group=gname,
                hidden=getattr(nav, "hidden", []),
                marker_updates=getattr(nav, "marker_updates", 0),
                dyn_confirmations=getattr(nav, "dyn_confirmations", 0),
                unknown_blocks=getattr(nav, "unknown_blocks", 0),
                antifreeze_triggers=getattr(nav, "antifreeze_triggers", 0),
                stale_risk_triggers=getattr(nav, "stale_risk_triggers", 0),
                collision_diag=classify_collision_r7(r, row),
            )
            row["audit"] = audit_r7(r, row)
            rows.append(row)

    return {
        "key": int(r100.key),
        "kind": int(r100.kind),
        "layout": int(i % 3),
        "goal": r100.goal.tolist(),
        "boxes": r100.boxes.tolist(),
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
    dest = assets / "round7" / f"e2-{stage}"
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
                g_res = "".join(r["result"][0] for r in d["rows"][:6])
                print(
                    f"R7-E2 {i:03d} (lay={i%3}) G={g_res} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
