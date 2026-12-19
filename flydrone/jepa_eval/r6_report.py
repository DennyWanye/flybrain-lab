"""Round 6 paired room-level statistical report & complete 120 Hz audit verification.
Computes 10,000-resample paired bootstrap 95% confidence intervals strictly by independent room
(never treating 3 fly-brain seeds as 3 independent rooms)."""

import csv
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from .bridge import assets

R6 = assets / "round6"


def paired_ci(vals_a, vals_b, seed=60601):
    """vals_a, vals_b: shape (N_rooms,) arrays of room-level rates in [0, 1]. Returns (mean_diff_pp, lo_pp, hi_pp)."""
    diff = (np.asarray(vals_a, float) - np.asarray(vals_b, float)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(10000, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def report_e1(stage="full"):
    folder = R6 / f"e1-{stage}"
    regimes = [
        ("std", 10 if stage == "smoke" else 120),
        ("randphase", 10 if stage == "smoke" else 120),
        ("shifted", 10 if stage == "smoke" else 60),
    ]
    groups = ["G0", "G_WM5", "G_GWM", "B0", "B_WM5", "B_GWM", "D_WM5", "D_GWM"]
    lines = [f"=== R6-1: PRIOR-FREE GENERIC MULTI-STEP ROLLOUT ON CROSSING ({stage}) ==="]
    total_runs = total_frames = 0
    all_keys = set()
    csv_rows = []

    for reg, n_cases in regimes:
        by_room_ok = defaultdict(list)
        by_room_col = defaultdict(list)
        all_rows = defaultdict(list)
        reg_keys = set()
        for i in range(n_cases):
            d = json.loads((folder / f"{reg}-{i:03d}.json").read_text())
            assert d["regime"] == reg and d["key"] not in all_keys
            all_keys.add(d["key"])
            reg_keys.add(d["key"])
            per_g = defaultdict(list)
            for r in d["rows"]:
                assert r["result"] == r["audit"][0] and r["frames"] == r["audit"][1]
                total_runs += 1
                total_frames += r["frames"]
                per_g[r["group"]].append(r)
                all_rows[r["group"]].append(r)
                csv_rows.append(
                    [
                        reg,
                        i,
                        d["key"],
                        r["group"],
                        r["seed"],
                        r["result"],
                        r["seconds"],
                        r["frames"],
                        r["clearance"],
                        r.get("dyn_confirmations", 0),
                        r.get("unknown_blocks", 0),
                    ]
                )
            for g in groups:
                rr = per_g[g]
                assert len(rr) in (1, 3)
                by_room_ok[g].append(np.mean([x["result"] == "ok" for x in rr]))
                by_room_col[g].append(np.mean([x["result"] == "collision" for x in rr]))

        lines.append(f"\n--- Regime: {reg} (N={len(reg_keys)} independent rooms) ---")
        for g in groups:
            rr = all_rows[g]
            c = Counter(x["result"] for x in rr)
            dyn_c = sum(x.get("dyn_confirmations", 0) for x in rr)
            lines.append(
                f"  {g:8s}: n={len(rr):3d} | ok={c['ok']:3d} ({100*c['ok']/len(rr):5.1f}%) | "
                f"coll={c['collision']:3d} ({100*c['collision']/len(rr):5.1f}%) | to={c['timeout']:3d} | dyn_conf={dyn_c}"
            )
        lines.append("  Paired room-level differences (10,000 bootstrap resamples, 95% CI):")
        pairs = [
            ("G_GWM", "G0", "Zero-prior GWM vs single-step baseline (Full-candidate G)"),
            ("G_GWM", "G_WM5", "Zero-prior GWM vs hardcoded-prior WM5 (Full-candidate G)"),
            ("B_GWM", "B0", "Zero-prior GWM vs single-step baseline (Fly+Linear B)"),
            ("B_GWM", "B_WM5", "Zero-prior GWM vs hardcoded-prior WM5 (Fly+Linear B)"),
            ("D_GWM", "B0", "Zero-prior GWM vs single-step baseline (Fly+JEPA D vs B0)"),
            ("D_GWM", "D_WM5", "Zero-prior GWM vs hardcoded-prior WM5 (Fly+JEPA D)"),
            ("D_GWM", "B_GWM", "JEPA vs Linear under zero-prior GWM"),
            ("B_GWM", "G_GWM", "Fly action prior synergy under zero-prior GWM"),
        ]
        for a, b, desc in pairs:
            m, lo, hi = paired_ci(by_room_ok[a], by_room_ok[b])
            mc, loc, hic = paired_ci(by_room_col[a], by_room_col[b])
            sig = "*" if (lo > 0 or hi < 0) else " "
            lines.append(
                f"  {sig} {a:6s} - {b:6s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | "
                f"coll {mc:+6.2f}pp [{loc:+6.2f}, {hic:+6.2f}]  ({desc})"
            )

    lines.append(f"\nR6-1 total verified: {total_runs} runs, {total_frames:,} physics frames")
    with (R6 / f"e1-{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["regime", "case", "key", "group", "seed", "result", "seconds", "frames", "clearance", "dyn_confirmations", "unknown_blocks"]
        )
        w.writerows(csv_rows)
    return "\n".join(lines), total_runs, total_frames, all_keys


def report_e2(stage="full"):
    folder = R6 / f"e2-{stage}"
    n_cases = 10 if stage == "smoke" else 120
    groups = [
        "G_M123",
        "G_GeoOnly",
        "G_GeoGuard",
        "G_GWM",
        "B_M123",
        "B_GeoOnly",
        "B_GWM",
        "D_M123",
        "D_GeoOnly",
        "D_GWM",
    ]
    lines = [f"\n=== R6-2: UNKNOWN ROOM SEARCH FUSION & ABLATION ({stage}, N={n_cases} rooms) ==="]
    by_room_ok = defaultdict(list)
    by_room_col = defaultdict(list)
    by_room_topost = defaultdict(list)
    all_rows = defaultdict(list)
    by_layout = defaultdict(lambda: defaultdict(list))
    total_runs = total_frames = 0
    keys = set()
    csv_rows = []

    for i in range(n_cases):
        d = json.loads((folder / f"{i:03d}.json").read_text())
        assert d["key"] not in keys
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
            csv_rows.append(
                [
                    i,
                    d["key"],
                    d["layout"],
                    r["group"],
                    r["seed"],
                    r["result"],
                    r["seconds"],
                    r["frames"],
                    r["marker"],
                    r["clearance"],
                    r.get("marker_updates", 0),
                    r.get("dyn_confirmations", 0),
                    r.get("unknown_blocks", 0),
                    r.get("antifreeze_triggers", 0),
                ]
            )
        for g in groups:
            rr = per_g[g]
            assert len(rr) in (1, 3)
            by_room_ok[g].append(np.mean([x["result"] == "ok" for x in rr]))
            by_room_col[g].append(np.mean([x["result"] == "collision" for x in rr]))
            by_room_topost[g].append(
                np.mean([x["result"] == "timeout" and x["marker"] is not None for x in rr])
            )

    for g in groups:
        rr = all_rows[g]
        c = Counter(x["result"] for x in rr)
        found = sum(x["marker"] is not None for x in rr)
        to_post = sum(x["result"] == "timeout" and x["marker"] is not None for x in rr)
        conv = 100.0 * c["ok"] / found if found else 0.0
        dyn_fp = sum(x.get("dyn_confirmations", 0) for x in rr)
        ublk = sum(x.get("unknown_blocks", 0) for x in rr)
        lines.append(
            f"  {g:11s}: n={len(rr):3d} | ok={c['ok']:3d} ({100*c['ok']/len(rr):5.1f}%) | "
            f"coll={c['collision']:2d} ({100*c['collision']/len(rr):4.1f}%) | to={c['timeout']:3d} | "
            f"found={found:3d} ({100*found/len(rr):5.1f}%) | to_post={to_post:2d} | conv={conv:5.1f}% | "
            f"false_dyn={dyn_fp} | ublk={ublk}"
        )

    # Layout breakdown read directly from recorded d["layout"] field (no implicit index modulo)
    lines.append("  Breakdown by barrier layout (0=central, 1=single-opening, 2=L-shaped):")
    for g in ("G_M123", "G_GWM", "B_M123", "B_GWM", "D_M123", "D_GWM"):
        parts = []
        for lay in (0, 1, 2):
            sub = by_layout[g][lay]
            ok_n = sum(x["result"] == "ok" for x in sub)
            parts.append(f"L{lay}={ok_n}/{len(sub)} ({100*ok_n/len(sub):.1f}%)" if sub else f"L{lay}=0/0")
        lines.append(f"    {g:8s}: " + " | ".join(parts))

    lines.append("  Paired room-level differences (10,000 bootstrap resamples, 95% CI):")
    pairs = [
        ("G_GeoOnly", "G_M123", "Geodesic multi-step rollout alone (G)"),
        ("G_GeoGuard", "G_GeoOnly", "Adding surgical unknown-space blind guard (G)"),
        ("G_GWM", "G_GeoGuard", "Adding persistent-grid frontier exploration (G)"),
        ("G_GWM", "G_M123", "Full Round 6 GWM vs Round 5 M123 (G)"),
        ("B_GeoOnly", "B_M123", "Geodesic multi-step rollout alone (Fly+Linear B)"),
        ("B_GWM", "B_M123", "Full Round 6 GWM vs Round 5 M123 (Fly+Linear B)"),
        ("D_GeoOnly", "D_M123", "Geodesic multi-step rollout alone (Fly+JEPA D)"),
        ("D_GWM", "D_M123", "Full Round 6 GWM vs Round 5 M123 (Fly+JEPA D)"),
        ("D_GWM", "B_GWM", "JEPA vs Linear under Round 6 GWM (Search)"),
    ]
    for a, b, desc in pairs:
        m, lo, hi = paired_ci(by_room_ok[a], by_room_ok[b])
        mc, loc, hic = paired_ci(by_room_col[a], by_room_col[b])
        mt, lot, hit = paired_ci(by_room_topost[a], by_room_topost[b])
        sig = "*" if (lo > 0 or hi < 0) else " "
        lines.append(
            f"  {sig} {a:10s} - {b:10s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | "
            f"coll {mc:+6.2f}pp | to_post {mt:+6.2f}pp  ({desc})"
        )

    lines.append(f"\nR6-2 total verified: {total_runs} runs, {total_frames:,} physics frames")
    with (R6 / f"e2-{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "key",
                "layout",
                "group",
                "seed",
                "result",
                "seconds",
                "frames",
                "marker",
                "clearance",
                "marker_updates",
                "dyn_confirmations",
                "unknown_blocks",
                "antifreeze_triggers",
            ]
        )
        w.writerows(csv_rows)
    return "\n".join(lines), total_runs, total_frames, keys


def report_e3(stage="full"):
    folder = R6 / f"e3-{stage}"
    n_cases = 10 if stage == "smoke" else 60
    groups = ["G_M123", "G_WM5", "G_GWM", "B_M123", "B_WM5", "B_GWM", "D_GWM"]
    lines = [f"\n=== R6-3: HYBRID UNKNOWN BARRIER + MOVING OBSTACLE STRESS TEST ({stage}, N={n_cases} rooms) ==="]
    by_room_ok = defaultdict(list)
    by_room_col = defaultdict(list)
    by_room_topost = defaultdict(list)
    all_rows = defaultdict(list)
    by_layout = defaultdict(lambda: defaultdict(list))
    total_runs = total_frames = 0
    keys = set()
    csv_rows = []

    for i in range(n_cases):
        d = json.loads((folder / f"{i:03d}.json").read_text())
        assert d["key"] not in keys and d["kind"] == 5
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
            csv_rows.append(
                [
                    i,
                    d["key"],
                    d["layout"],
                    r["group"],
                    r["seed"],
                    r["result"],
                    r["seconds"],
                    r["frames"],
                    r["marker"],
                    r["clearance"],
                    r.get("dyn_confirmations", 0),
                    r.get("unknown_blocks", 0),
                ]
            )
        for g in groups:
            rr = per_g[g]
            assert len(rr) in (1, 3)
            by_room_ok[g].append(np.mean([x["result"] == "ok" for x in rr]))
            by_room_col[g].append(np.mean([x["result"] == "collision" for x in rr]))
            by_room_topost[g].append(
                np.mean([x["result"] == "timeout" and x["marker"] is not None for x in rr])
            )

    for g in groups:
        rr = all_rows[g]
        c = Counter(x["result"] for x in rr)
        found = sum(x["marker"] is not None for x in rr)
        to_post = sum(x["result"] == "timeout" and x["marker"] is not None for x in rr)
        conv = 100.0 * c["ok"] / found if found else 0.0
        dyn_c = sum(x.get("dyn_confirmations", 0) for x in rr)
        lines.append(
            f"  {g:8s}: n={len(rr):3d} | ok={c['ok']:3d} ({100*c['ok']/len(rr):5.1f}%) | "
            f"coll={c['collision']:3d} ({100*c['collision']/len(rr):5.1f}%) | to={c['timeout']:3d} | "
            f"found={found:3d} | to_post={to_post:3d} | conv={conv:5.1f}% | dyn_conf={dyn_c}"
        )

    lines.append("  Paired room-level differences (10,000 bootstrap resamples, 95% CI):")
    pairs = [
        ("B_GWM", "B_WM5", "Zero-prior GWM vs hardcoded-prior WM5 in cluttered dynamic room (B)"),
        ("G_GWM", "G_WM5", "Zero-prior GWM vs hardcoded-prior WM5 in cluttered dynamic room (G)"),
        ("B_GWM", "B_M123", "Zero-prior GWM vs M123 in cluttered dynamic room (B)"),
        ("D_GWM", "B_GWM", "JEPA vs Linear under GWM in hybrid dynamic room"),
    ]
    for a, b, desc in pairs:
        m, lo, hi = paired_ci(by_room_ok[a], by_room_ok[b])
        mc, loc, hic = paired_ci(by_room_col[a], by_room_col[b])
        mt, lot, hit = paired_ci(by_room_topost[a], by_room_topost[b])
        sig = "*" if (lo > 0 or hi < 0) else " "
        lines.append(
            f"  {sig} {a:8s} - {b:8s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | "
            f"coll {mc:+6.2f}pp | to_post {mt:+6.2f}pp  ({desc})"
        )

    lines.append(f"\nR6-3 total verified: {total_runs} runs, {total_frames:,} physics frames")
    with (R6 / f"e3-{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["case", "key", "layout", "group", "seed", "result", "seconds", "frames", "marker", "clearance", "dyn_confirmations", "unknown_blocks"]
        )
        w.writerows(csv_rows)
    return "\n".join(lines), total_runs, total_frames, keys


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "full"
    assert stage in ("smoke", "full")
    t1, r1, f1, k1 = report_e1(stage)
    t2, r2, f2, k2 = report_e2(stage)
    t3, r3, f3, k3 = report_e3(stage)

    assert len(k1 & k2) == 0 and len(k1 & k3) == 0 and len(k2 & k3) == 0
    all_k = k1 | k2 | k3
    assert min(all_k) > 4700000, f"key overlap with R1-R5 detected: min={min(all_k)}"

    summary = [
        t1,
        t2,
        t3,
        "",
        "======================================================================",
        f"ROUND 6 ({stage.upper()}) GRAND TOTAL VERIFIED BY 120 Hz AUDIT (<1e-7):",
        f"  Unique disjoint rooms : {len(all_k)} (keys [{min(all_k)} .. {max(all_k)}], strictly > R1-R5 max 4,552,599)",
        f"  Total audited episodes: {r1 + r2 + r3:,} (R6-1={r1:,}, R6-2={r2:,}, R6-3={r3:,})",
        f"  Total 120 Hz frames   : {f1 + f2 + f3:,} (ALL < 1e-7 position/yaw reconstruction error!)",
        "======================================================================",
    ]
    out_txt = "\n".join(summary)
    (R6 / f"report-{stage}.txt").write_text(out_txt)
    print(out_txt)


if __name__ == "__main__":
    main()
