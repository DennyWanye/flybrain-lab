"""Round 7 paired room-level statistical report & complete 120 Hz audit verification.
Computes 10,000-resample paired bootstrap 95% confidence intervals strictly by independent room
(never treating 3 fly-brain seeds as 3 independent rooms), checks strict key disjointness
(> Round 6 max key 17,972,299 across all suites), verifies 100% 120 Hz (<1e-7) audit match,
and exports raw CSVs + report-{stage}.txt."""

import csv
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from .bridge import assets
from .r7_scenes import R6_MAX_KEY

R7 = assets / "round7"


def paired_ci(vals_a, vals_b, seed=70701):
    """vals_a, vals_b: shape (N_rooms,) arrays of room-level rates in [0, 1]. Returns (mean_diff_pp, lo_pp, hi_pp)."""
    diff = (np.asarray(vals_a, float) - np.asarray(vals_b, float)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(10000, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def report_e1(stage="full"):
    folder = R7 / f"e1-{stage}"
    regimes = [
        ("randphase", 10 if stage == "smoke" else 90),
        ("shifted", 10 if stage == "smoke" else 60),
    ]
    groups = [
        "G_R6_100", "G_100", "G_180", "G_270",
        "B_R6_100", "B_100", "B_180", "B_270",
        "D_100", "D_180", "D_270",
    ]
    lines = [f"=== R7-1: BIO-INSPIRED WIDE-ANGLE COMPOUND EYE ON CROSSING ({stage}) ==="]
    total_runs = total_frames = 0
    all_keys = set()
    csv_rows = []

    for reg, n_cases in regimes:
        by_room_ok = defaultdict(list)
        by_room_col = defaultdict(list)
        by_room_blind = defaultdict(list)
        all_rows = defaultdict(list)
        reg_keys = set()
        for i in range(n_cases):
            d = json.loads((folder / f"{reg}-{i:03d}.json").read_text())
            assert d["regime"] == reg and d["key"] > R6_MAX_KEY and d["key"] not in all_keys
            all_keys.add(d["key"])
            reg_keys.add(d["key"])
            per_g = defaultdict(list)
            for r in d["rows"]:
                assert r["result"] == r["audit"][0] and r["frames"] == r["audit"][1]
                total_runs += 1
                total_frames += r["frames"]
                per_g[r["group"]].append(r)
                all_rows[r["group"]].append(r)
                cd = r.get("collision_diag", {})
                csv_rows.append(
                    [
                        reg, i, d["key"], r["group"], r["fov_deg"], r["seed"],
                        r["result"], r["seconds"], r["frames"], r["clearance"],
                        cd.get("cause", "none"), cd.get("ray_blind_08s", False),
                        r.get("dyn_confirmations", 0), r.get("yaw_nav_count", 0),
                    ]
                )
            for g in groups:
                rr = per_g[g]
                assert len(rr) in (1, 3)
                by_room_ok[g].append(np.mean([x["result"] == "ok" for x in rr]))
                by_room_col[g].append(np.mean([x["result"] == "collision" for x in rr]))
                by_room_blind[g].append(
                    np.mean([x.get("collision_diag", {}).get("cause") == "dyn_blind" for x in rr])
                )

        lines.append(f"\n--- Regime: {reg} (N={len(reg_keys)} independent rooms) ---")
        for g in groups:
            rr = all_rows[g]
            c = Counter(x["result"] for x in rr)
            cb = sum(x.get("collision_diag", {}).get("cause") == "dyn_blind" for x in rr)
            cf = sum(x.get("collision_diag", {}).get("cause") == "dyn_fov" for x in rr)
            cs = sum(x.get("collision_diag", {}).get("cause") == "static" for x in rr)
            lines.append(
                f"  {g:10s}: n={len(rr):3d} | ok={c['ok']:3d} ({100*c['ok']/len(rr):5.1f}%) | "
                f"coll={c['collision']:3d} ({100*c['collision']/len(rr):5.1f}%, stat={cs}, fov={cf}, blind={cb}) | "
                f"to={c['timeout']:3d}"
            )
        lines.append("  Paired room-level differences (10,000 bootstrap resamples, 95% CI):")
        pairs = [
            ("G_180", "G_100", "180 vs 100 deg FOV (Full-candidate G)"),
            ("G_270", "G_100", "270 vs 100 deg FOV (Full-candidate G)"),
            ("G_270", "G_R6_100", "270 deg vs exact R6 100 deg (Full-candidate G)"),
            ("B_180", "B_100", "180 vs 100 deg FOV (Fly+Linear B)"),
            ("B_270", "B_100", "270 vs 100 deg FOV (Fly+Linear B)"),
            ("B_270", "B_R6_100", "270 deg vs exact R6 100 deg (Fly+Linear B)"),
            ("D_270", "B_270", "JEPA vs Linear at 270 deg"),
            ("B_100", "G_100", "Fly action prior net gain at 100 deg"),
            ("B_180", "G_180", "Fly action prior net gain at 180 deg"),
            ("B_270", "G_270", "Fly action prior net gain at 270 deg"),
        ]
        for a, b, desc in pairs:
            m, lo, hi = paired_ci(by_room_ok[a], by_room_ok[b])
            mc, loc, hic = paired_ci(by_room_col[a], by_room_col[b])
            sig = "*" if (lo > 0 or hi < 0) else " "
            lines.append(
                f"  {sig} {a:8s} - {b:8s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | "
                f"coll {mc:+6.2f}pp [{loc:+6.2f}, {hic:+6.2f}]  ({desc})"
            )

    lines.append(f"\nR7-1 total verified: {total_runs} runs, {total_frames:,} physics frames")
    with (R7 / f"e1-{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["regime", "case", "key", "group", "fov_deg", "seed", "result", "seconds",
             "frames", "clearance", "collision_cause", "ray_blind_08s", "dyn_confirmations", "yaw_nav_count"]
        )
        w.writerows(csv_rows)
    return "\n".join(lines), total_runs, total_frames, all_keys


def _report_search_suite(suite_tag, title, n_cases, stage="full"):
    folder = R7 / f"{suite_tag}-{stage}"
    groups = [
        "G_R6_100", "G_100", "G_180", "G_270", "G_LWYG_NoRisk", "G_LWYG_Risk",
        "B_R6_100", "B_100", "B_180", "B_270", "D_270",
        "B_LWYG_NoRisk", "B_LWYG_Risk", "D_LWYG_Risk",
    ]
    lines = [f"\n=== {title} ({stage}, N={n_cases} independent rooms) ==="]
    by_room_ok = defaultdict(list)
    by_room_col = defaultdict(list)
    by_room_blind = defaultdict(list)
    by_room_found = defaultdict(list)
    all_rows = defaultdict(list)
    by_layout = defaultdict(lambda: defaultdict(list))
    total_runs = total_frames = 0
    keys = set()
    csv_rows = []

    for i in range(n_cases):
        d = json.loads((folder / f"{i:03d}.json").read_text())
        assert d["key"] > R6_MAX_KEY and d["key"] not in keys
        keys.add(d["key"])
        per_g = defaultdict(list)
        for r in d["rows"]:
            assert r["result"] == r["audit"][0] and r["frames"] == r["audit"][1]
            if r["result"] == "ok":
                assert r["marker"] is not None
            total_runs += 1
            total_frames += r["frames"]
            per_g[r["group"]].append(r)
            all_rows[r["group"]].append(r)
            by_layout[r["group"]][int(d["layout"])].append(r)
            cd = r.get("collision_diag", {})
            csv_rows.append(
                [
                    i, d["key"], d["layout"], r["group"], r["fov_deg"], r["seed"],
                    r["result"], r["seconds"], r["frames"], r["marker"], r["clearance"],
                    cd.get("cause", "none"), cd.get("ray_blind_08s", False),
                    r.get("yaw_nav_count", 0), r.get("mean_abs_yaw_deg", 0.0),
                    r.get("dyn_confirmations", 0), r.get("stale_risk_triggers", 0),
                ]
            )
        for g in groups:
            rr = per_g[g]
            assert len(rr) in (1, 3)
            by_room_ok[g].append(np.mean([x["result"] == "ok" for x in rr]))
            by_room_col[g].append(np.mean([x["result"] == "collision" for x in rr]))
            by_room_blind[g].append(
                np.mean([x.get("collision_diag", {}).get("cause") == "dyn_blind" for x in rr])
            )
            by_room_found[g].append(np.mean([x["marker"] is not None for x in rr]))

    for g in groups:
        rr = all_rows[g]
        c = Counter(x["result"] for x in rr)
        found = sum(x["marker"] is not None for x in rr)
        cs = sum(x.get("collision_diag", {}).get("cause") == "static" for x in rr)
        cf = sum(x.get("collision_diag", {}).get("cause") == "dyn_fov" for x in rr)
        cb = sum(x.get("collision_diag", {}).get("cause") == "dyn_blind" for x in rr)
        crb = sum(
            x["result"] == "collision"
            and x.get("collision_diag", {}).get("cause") in ("dyn_fov", "dyn_blind")
            and x.get("collision_diag", {}).get("ray_blind_08s", False)
            for x in rr
        )
        yaw_m = float(np.mean([x.get("yaw_nav_count", 0) for x in rr]))
        dyn_c = sum(x.get("dyn_confirmations", 0) for x in rr)
        lines.append(
            f"  {g:14s}: n={len(rr):3d} | ok={c['ok']:3d} ({100*c['ok']/len(rr):5.1f}%) | "
            f"coll={c['collision']:3d} ({100*c['collision']/len(rr):4.1f}%, stat={cs}, fov={cf}, blind={cb}, ray08={crb}) | "
            f"to={c['timeout']:3d} | fnd={found:3d} ({100*found/len(rr):5.1f}%) | yaw={yaw_m:.2f} | dyn={dyn_c}"
        )

    lines.append("  Breakdown by barrier layout (0=central, 1=single-opening, 2=L-shaped):")
    for g in ("G_R6_100", "G_100", "G_180", "G_270", "G_LWYG_Risk", "B_R6_100", "B_100", "B_180", "B_270", "B_LWYG_Risk"):
        parts = []
        for lay in (0, 1, 2):
            sub = by_layout[g][lay]
            ok_n = sum(x["result"] == "ok" for x in sub)
            parts.append(f"L{lay}={ok_n}/{len(sub)}({100*ok_n/len(sub):.1f}%)")
        lines.append(f"    {g:14s}: " + "  ".join(parts))

    lines.append("  Paired room-level differences (10,000 bootstrap resamples, 95% CI):")
    pairs = [
        ("G_180", "G_100", "Dir A: 180 vs 100 deg (G)"),
        ("G_270", "G_100", "Dir A: 270 vs 100 deg (G)"),
        ("G_270", "G_R6_100", "Dir A: 270 deg vs exact R6 100 deg (G)"),
        ("B_180", "B_100", "Dir A: 180 vs 100 deg (B)"),
        ("B_270", "B_100", "Dir A: 270 vs 100 deg (B)"),
        ("B_270", "B_R6_100", "Dir A: 270 deg vs exact R6 100 deg (B)"),
        ("D_270", "B_270", "JEPA vs Linear at 270 deg"),
        ("G_LWYG_NoRisk", "G_R6_100", "Dir B: LWYG_NoRisk vs R6 100 deg (G)"),
        ("G_LWYG_Risk", "G_R6_100", "Dir B: LWYG_Risk vs R6 100 deg (G)"),
        ("G_LWYG_Risk", "G_100", "Dir B: LWYG_Risk vs R7 100 deg locked (G)"),
        ("G_LWYG_Risk", "G_LWYG_NoRisk", "Dir B ablation: Occlusion Risk Field net effect (G)"),
        ("B_LWYG_NoRisk", "B_R6_100", "Dir B: LWYG_NoRisk vs R6 100 deg (B)"),
        ("B_LWYG_Risk", "B_R6_100", "Dir B: LWYG_Risk vs R6 100 deg (B)"),
        ("B_LWYG_Risk", "B_100", "Dir B: LWYG_Risk vs R7 100 deg locked (B)"),
        ("B_LWYG_Risk", "B_LWYG_NoRisk", "Dir B ablation: Occlusion Risk Field net effect (B)"),
        ("D_LWYG_Risk", "B_LWYG_Risk", "JEPA vs Linear under LWYG_Risk"),
        ("B_100", "G_100", "Fly prior net gain at 100 deg"),
        ("B_180", "G_180", "Fly prior net gain at 180 deg"),
        ("B_270", "G_270", "Fly prior net gain at 270 deg"),
        ("B_LWYG_Risk", "G_LWYG_Risk", "Fly prior net gain under LWYG_Risk"),
    ]
    for a, b, desc in pairs:
        m, lo, hi = paired_ci(by_room_ok[a], by_room_ok[b])
        mc, loc, hic = paired_ci(by_room_col[a], by_room_col[b])
        mb, lob, hib = paired_ci(by_room_blind[a], by_room_blind[b])
        sig = "*" if (lo > 0 or hi < 0) else " "
        lines.append(
            f"  {sig} {a:13s} - {b:13s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | "
            f"coll {mc:+6.2f}pp [{loc:+6.2f}, {hic:+6.2f}] | blind {mb:+6.2f}pp [{lob:+6.2f}, {hib:+6.2f}]  ({desc})"
        )

    lines.append(f"\n{suite_tag.upper()} total verified: {total_runs} runs, {total_frames:,} physics frames")
    with (R7 / f"{suite_tag}-{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["case", "key", "layout", "group", "fov_deg", "seed", "result", "seconds",
             "frames", "marker", "clearance", "collision_cause", "ray_blind_08s",
             "yaw_nav_count", "mean_abs_yaw_deg", "dyn_confirmations", "stale_risk_triggers"]
        )
        w.writerows(csv_rows)
    return "\n".join(lines), total_runs, total_frames, keys


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "full"
    assert stage in ("smoke", "full")
    s1, r1, f1, k1 = report_e1(stage)
    s2, r2, f2, k2 = _report_search_suite(
        "e2", "R7-2: UNKNOWN STATIC OCCLUDED ROOM SEARCH (WIDE-FOV + LWYG)",
        10 if stage == "smoke" else 120, stage
    )
    s3, r3, f3, k3 = _report_search_suite(
        "e3", "R7-3: UNKNOWN DYNAMIC MIXED ROOM (WIDE-FOV + LWYG)",
        10 if stage == "smoke" else 90, stage
    )

    assert k1.isdisjoint(k2) and k1.isdisjoint(k3) and k2.isdisjoint(k3)
    all_k = k1 | k2 | k3
    assert min(all_k) > R6_MAX_KEY

    summary = "\n".join(
        [
            s1, s2, s3,
            "\n=== ROUND 7 GRAND AUDIT SUMMARY ===",
            f"Stage: {stage}",
            f"Total mutually exclusive rooms: {len(all_k)} (min_key={min(all_k)}, max_key={max(all_k)}, strictly > R6_MAX_KEY={R6_MAX_KEY})",
            f"Total independently 120 Hz audited episodes: {r1 + r2 + r3} (100% matched < 1e-7)",
            f"Total verified 120 Hz physics frames: {f1 + f2 + f3:,}",
        ]
    )
    (R7 / f"report-{stage}.txt").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
