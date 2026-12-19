"""Experiment E3: Direct Empirical Resolution of JEPA's True Architectural Role
  - E3-a: Ego-Dynamics Information Ceiling on Indoor Rooms (B_lin vs D_jepa vs D_lat vs O_ego)
  - E3-b: High-Nonlinearity / Agile Disturbance Open-Air Stress Test (B_lin vs D_jepa vs D_lat vs O_ego)
  - E3-c: Scene-Aware Multi-Step Predictive World Model (WMNav) vs Single-Step Ego-Only (G0, B0, D0)
          on BOTH Standard-Phase and Random-Phase Crossings (+ on-demand side look ablation)."""

import json
import sys
import time

import numpy as np

from .bridge import Fly, assets, sha, t
from .look import Look
from .predict import Predict
from .r5_audit import audit_r5
from .r5_jepa import LatentJEPA, OracleEgo, simulate_agile_episode
from .r5_nav import SearchNav5, WMNav
from .r5_scenes import (
    agile_case,
    crossing_randphase,
    crossing_std,
    search_unseen,
    verify_disjoint,
)
from .r5_sim import simulate_r5
from .reference import LinearOnly


def ensure_latent_beta(model):
    p = assets / "round5" / "linear_lat.npz"
    lat = LatentJEPA(model)
    if p.exists():
        lat.beta_lat = np.load(p)["L"]
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        lat.calibrate(p)
    return lat


def run_e3a_one(kind_name, i, trial, fly, model, lat_jepa, oracle):
    r = crossing_std(i, trial) if kind_name == "cross" else search_unseen(i, trial)
    rows = []
    # Run under Fly Brain (3 seeds) with the exact same navigator so ONLY the 1-step dynamics predictor varies!
    predictors = [
        ("B_lin", "B", model),
        ("D_jepa", "D", model),
        ("D_lat", "D", lat_jepa),
        ("O_ego", "D", oracle),
    ]
    for gname, mode, pred in predictors:
        for seed in (11, 22, 33):
            if kind_name == "cross":
                nav = Look(r.goal[:2].copy(), "0")
            else:
                nav = SearchNav5(None, m1_fusion=True, m2_antifreeze=True, m3_persist=True, frontier=False)
            row = simulate_r5(r, mode, seed, fly, pred, nav)
            row.update(group=gname, turns=[], end=None, hidden=[])
            row["audit"] = audit_r5(r, row)
            rows.append(row)
    return {"key": int(r.key), "kind": int(r.kind), "task": kind_name, "rows": rows}


def run_e3b_one(i, trial, fly, model, lat_jepa, oracle):
    c = agile_case(i, trial)
    rows = []
    for pname, pred in [
        ("B_lin", model),
        ("D_jepa", model),
        ("D_lat", lat_jepa),
        ("O_ego", oracle),
    ]:
        # Full-candidate (no fly filter) + Fly Brain (3 seeds)
        r_full = simulate_agile_episode(c, pname, pred, fly=None, seed=0)
        r_full["policy"] = "full"
        rows.append(r_full)
        for seed in (11, 22, 33):
            r_fly = simulate_agile_episode(c, pname, pred, fly=fly, seed=seed)
            r_fly["policy"] = "fly"
            rows.append(r_fly)
    return {"key": int(c[-1]), "kind": int(c[2]), "rows": rows}


def run_e3c_one(phase_mode, i, trial, fly, model, linear):
    r = crossing_std(i, trial) if phase_mode == "std" else crossing_randphase(i, trial)
    rows = []
    specs = [
        ("G0", "G", lambda: Look(r.goal[:2].copy(), "0")),
        ("G_WM", "G", lambda: WMNav(r.goal[:2].copy(), active_look=None)),
        ("G_WM_lfwd", "G", lambda: WMNav(r.goal[:2].copy(), active_look="look_fwd")),
        ("G_WM_look", "G", lambda: WMNav(r.goal[:2].copy(), active_look="look")),
        ("B0", "B", lambda: Look(r.goal[:2].copy(), "0")),
        ("D0", "D", lambda: Look(r.goal[:2].copy(), "0")),
        ("B_WM", "B", lambda: WMNav(r.goal[:2].copy(), active_look=None)),
        ("D_WM", "D", lambda: WMNav(r.goal[:2].copy(), active_look=None)),
    ]
    by_g = {}
    for gname, mode, nav_fn in specs:
        seeds = [0] if mode == "G" else [11, 22, 33]
        for seed in seeds:
            nav = nav_fn()
            row = simulate_r5(
                r, mode, seed, fly, linear if mode == "G" else model, nav
            )
            row.update(
                group=gname,
                turns=getattr(nav, "turns", []),
                end=getattr(nav, "end", None),
                hidden=getattr(nav, "hidden", []),
            )
            row["audit"] = audit_r5(r, row)
            rows.append(row)
            if mode == "G":
                by_g[gname] = row
    # Verify exact pre-divergence pairing between G_WM_lfwd and G_WM_look
    lf, lk = by_g["G_WM_lfwd"], by_g["G_WM_look"]
    assert lf["turns"] == lk["turns"] and lf["end"] == lk["end"]
    if lf["turns"]:
        stop = lf["end"] if lf["end"] is not None else len(lf["trace"])
        assert lf["trace"][:stop] == lk["trace"][:stop]
    return {
        "key": int(r.key),
        "kind": int(r.kind),
        "phase_mode": phase_mode,
        "goal": r.goal.tolist(),
        "boxes": r.boxes.tolist(),
        "rows": rows,
    }


def main():
    sub = sys.argv[1]  # e3a, e3b, e3c
    stage = sys.argv[2]  # smoke or full
    assert sub in ("e3a", "e3b", "e3c") and stage in ("smoke", "full")
    trial = stage == "smoke"
    offset = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    stride = int(sys.argv[4]) if len(sys.argv) > 4 else 1

    verify_disjoint()
    assert (
        sha(assets / "linear.npz")
        == "1dc8c2b4ed2e886a5781bd052ad5f27c3cdbf9914a4d05eb5bbaceedfcfd8ad6"
    )
    dest = assets / "round5" / f"{sub}-{'smoke' if trial else 'full'}"
    dest.mkdir(parents=True, exist_ok=True)

    fly = Fly()
    model = Predict()
    model.beta = dict(np.load(assets / "linear.npz"))
    linear = LinearOnly()
    t_start = time.monotonic()

    with t.jit.optimized_execution(False):
        if sub in ("e3a", "e3b"):
            lat_jepa = ensure_latent_beta(model)
            oracle = OracleEgo()
        if sub == "e3a":
            n_each = 10 if trial else 60
            for task in ("cross", "search"):
                for i in range(offset, n_each, stride):
                    f = dest / f"{task}-{i:03d}.json"
                    if f.exists():
                        continue
                    t0 = time.monotonic()
                    d = run_e3a_one(task, i, trial, fly, model, lat_jepa, oracle)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
                    tmp.replace(f)
                    if i % 10 == 0 or trial:
                        print(
                            f"E3a {task} {i:03d} {''.join(r['result'][0] for r in d['rows'])} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                            flush=True,
                        )
        elif sub == "e3b":
            n_cases = 10 if trial else 120
            for i in range(offset, n_cases, stride):
                f = dest / f"{i:03d}.json"
                if f.exists():
                    continue
                t0 = time.monotonic()
                d = run_e3b_one(i, trial, fly, model, lat_jepa, oracle)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
                tmp.replace(f)
                if i % 20 == 0 or trial:
                    print(
                        f"E3b {i:03d} {''.join(r['result'][0] for r in d['rows'][:4])} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                        flush=True,
                    )
        elif sub == "e3c":
            n_each = 10 if trial else 120
            for phase_mode in ("std", "randphase"):
                for i in range(offset, n_each, stride):
                    f = dest / f"{phase_mode}-{i:03d}.json"
                    if f.exists():
                        continue
                    t0 = time.monotonic()
                    d = run_e3c_one(phase_mode, i, trial, fly, model, linear)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
                    tmp.replace(f)
                    if i % 15 == 0 or trial:
                        g_res = "".join(r["result"][0] for r in d["rows"][:4])
                        print(
                            f"E3c {phase_mode} {i:03d} G={g_res} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
