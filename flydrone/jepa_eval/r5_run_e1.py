"""Experiment E1: Orthogonal 4-factor decomposition of crossing yaw-sweep gains
(Pure Phase Shift vs Forward Vision During Wait vs Physical Yaw Turn vs New Lateral Pixels)
on BOTH standard-phase (120 rooms) and uniform random-phase (120 rooms) held-out scenes."""

import json
import sys
import time
from pathlib import Path

from .bridge import assets
from .r5_audit import audit_r5
from .r5_nav import CrossDecompNav
from .r5_scenes import crossing_randphase, crossing_std, verify_disjoint
from .r5_sim import simulate_r5
from .reference import LinearOnly

ARMS = ["G0", "H_blind", "H_see", "GX", "G_fwd", "GT", "RX", "R_fwd", "RT"]


def check_paired_invariants(by_arm):
    """Verify exact causal pairing before divergence across all 9 arms."""
    # 1. All maneuver arms trigger at exact same first tick and share identical pre-trigger trace!
    first_ticks = {
        arm: (by_arm[arm]["turns"][0][0] if by_arm[arm]["turns"] else None)
        for arm in ARMS[1:]
    }
    assert len(set(first_ticks.values())) == 1, f"mismatched triggers: {first_ticks}"
    ft = next(iter(first_ticks.values()))
    if ft is not None:
        base_pre = by_arm["G0"]["trace"][:ft]
        for arm in ARMS[1:]:
            assert by_arm[arm]["trace"][:ft] == base_pre, f"pre-trigger mismatch {arm}"

    # 2. Within each maneuver group, physical trajectory through maneuver end is 100% identical!
    for grp in [("H_blind", "H_see"), ("GX", "G_fwd", "GT"), ("RX", "R_fwd", "RT")]:
        ref = by_arm[grp[0]]
        stop = ref["end"] if ref["end"] is not None else len(ref["trace"])
        for arm in grp[1:]:
            cur = by_arm[arm]
            assert cur["turns"] == ref["turns"] and cur["end"] == ref["end"], (
                grp,
                arm,
                cur["turns"],
                ref["turns"],
            )
            assert cur["trace"][:stop] == ref["trace"][:stop], (grp, arm, stop)

    # 3. Same-side vs reverse-side first yaw command must be exact opposites (7 <-> 8, sum == 15)
    if by_arm["GT"]["turns"] and by_arm["RT"]["turns"]:
        assert by_arm["GT"]["turns"][0][1] + by_arm["RT"]["turns"][0][1] == 15


def run_one(kind_name, i, trial, linear):
    r = crossing_std(i, trial) if kind_name == "std" else crossing_randphase(i, trial)
    rows = []
    by_arm = {}
    for arm in ARMS:
        nav = CrossDecompNav(r.goal[:2].copy(), arm)
        row = simulate_r5(r, "G", 0, None, linear, nav)
        row.update(
            group=arm,
            turns=nav.turns,
            end=nav.end,
            hidden=nav.hidden,
            lateral_masked_rays=nav.lateral_masked_rays,
        )
        row["audit"] = audit_r5(r, row)
        rows.append(row)
        by_arm[arm] = row
    check_paired_invariants(by_arm)
    return {
        "key": int(r.key),
        "kind": int(r.kind),
        "phase_mode": kind_name,
        "goal": r.goal.tolist(),
        "boxes": r.boxes.tolist(),
        "rows": rows,
    }


def main():
    stage = sys.argv[1]  # smoke or full
    assert stage in ("smoke", "full")
    trial = stage == "smoke"
    n_cases = 10 if trial else 120
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    verify_disjoint()
    dest = assets / "round5" / ("e1-smoke" if trial else "e1-full")
    dest.mkdir(parents=True, exist_ok=True)
    linear = LinearOnly()
    t_start = time.monotonic()

    for phase_mode in ("std", "randphase"):
        for i in range(offset, n_cases, stride):
            f = dest / f"{phase_mode}-{i:03d}.json"
            if f.exists():
                continue
            t0 = time.monotonic()
            d = run_one(phase_mode, i, trial, linear)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
            tmp.replace(f)
            if i % 10 == 0 or trial:
                res_str = "".join(r["result"][0] for r in d["rows"])
                print(
                    f"E1 {phase_mode} {i:03d} {res_str} {time.monotonic()-t0:.2f}s tot={time.monotonic()-t_start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
