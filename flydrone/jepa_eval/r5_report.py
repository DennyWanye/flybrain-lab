"""Round 5 paired room-level statistical report & complete audit verification.
Computes 10,000-resample paired bootstrap 95% confidence intervals strictly by independent room
(never treating 3 fly-brain seeds as 3 independent rooms)."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .bridge import assets

R5 = assets / "round5"


def paired_ci(vals_a, vals_b, seed=50501):
    """vals_a, vals_b: shape (N_rooms,) arrays of room-level rates in [0, 1]. Returns (mean_diff_pp, lo_pp, hi_pp)."""
    diff = (np.asarray(vals_a, float) - np.asarray(vals_b, float)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(10000, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def report_e1(stage="full"):
    folder = R5 / f"e1-{stage}"
    n_each = 10 if stage == "smoke" else 120
    arms = ["G0", "H_blind", "H_see", "GX", "G_fwd", "GT", "RX", "R_fwd", "RT"]
    lines = [f"=== E1: CROSSING 4-FACTOR DECOMPOSITION ({stage}, {n_each} std + {n_each} randphase) ==="]
    total_frames = 0
    total_runs = 0
    csv_rows = []
    for phase_mode in ("std", "randphase"):
        by = defaultdict(list)
        keys = set()
        for i in range(n_each):
            d = json.loads((folder / f"{phase_mode}-{i:03d}.json").read_text())
            assert d["key"] not in keys and d["phase_mode"] == phase_mode
            keys.add(d["key"])
            for r in d["rows"]:
                assert r["result"] == r["audit"][0] and r["frames"] == r["audit"][1]
                total_frames += r["frames"]
                total_runs += 1
                by[r["group"]].append(r)
                csv_rows.append(
                    [phase_mode, i, d["key"], r["group"], r["result"], r["seconds"], r["frames"], r["clearance"], len(r["turns"]), len(r["hidden"]), r.get("lateral_masked_rays", 0)]
                )
        lines.append(f"\n--- Phase mode: {phase_mode} (N={len(keys)} rooms) ---")
        rates = {}
        colls = {}
        for a in arms:
            rr = by[a]
            c = Counter(r["result"] for r in rr)
            ok = np.array([r["result"] == "ok" for r in rr], float)
            co = np.array([r["result"] == "collision" for r in rr], float)
            rates[a] = ok
            colls[a] = co
            lines.append(
                f"  {a:8s}: ok={int(ok.sum()):3d}/{len(rr)} ({ok.mean()*100:5.1f}%) | coll={c['collision']:3d} | to={c['timeout']:3d} | masked_lat_rays={sum(r.get('lateral_masked_rays',0) for r in rr)}"
            )
        lines.append("  Paired room-level differences (percentage points, 95% bootstrap CI):")
        pairs = [
            ("H_blind", "G0", "Pure phase shift (1.5s hover blind vs G0)"),
            ("H_see", "H_blind", "Forward vision during 1.5s wait"),
            ("GX", "H_blind", "Same-side physical yaw-turn side effect"),
            ("G_fwd", "GX", "Forward vision kept during same-side yaw turn"),
            ("GT", "G_fwd", "PURE new lateral pixels (same-side turn)"),
            ("GT", "GX", "Round-4 style full-blackout contrast (same-side)"),
            ("RX", "H_blind", "Reverse-side physical yaw-turn side effect"),
            ("R_fwd", "RX", "Forward vision kept during reverse-side yaw turn"),
            ("RT", "R_fwd", "PURE new lateral pixels (reverse-side turn)"),
            ("RT", "RX", "Round-4 style full-blackout contrast (reverse-side)"),
            ("RT", "GT", "Reverse vs Same-side (both seeing)"),
            ("RX", "GX", "Reverse vs Same-side (both blind)"),
        ]
        for a, b, desc in pairs:
            m, lo, hi = paired_ci(rates[a], rates[b])
            mc, loc, hic = paired_ci(colls[a], colls[b])
            sig = "*" if (lo > 0 or hi < 0) else " "
            lines.append(
                f"  {sig} {a:7s} - {b:7s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | coll {mc:+6.2f}pp [{loc:+6.2f}, {hic:+6.2f}]  ({desc})"
            )
    lines.append(f"\nE1 total verified: {total_runs} runs, {total_frames:,} physics frames")
    with (R5 / f"e1-{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase_mode", "case", "key", "group", "result", "seconds", "frames", "clearance", "turns", "hidden", "lateral_masked_rays"])
        w.writerows(csv_rows)
    return "\n".join(lines), total_runs, total_frames


def report_e2(stage="full"):
    folder = R5 / f"e2-{stage}"
    n_cases = 10 if stage == "smoke" else 120
    groups = ["G0", "GE", "G_M1", "G_M12", "G_M123", "G_Nav5", "B0", "BE", "B_M123", "B_Nav5", "D0", "DE", "D_M123", "D_Nav5"]
    lines = [f"\n=== E2: SEARCH POST-DISCOVERY NAVIGATION ABLATION ({stage}, {n_cases} unseen rooms) ==="]
    by_room = defaultdict(list)
    all_rows = defaultdict(list)
    total_runs = total_frames = 0
    csv_rows = []
    keys = set()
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
            csv_rows.append(
                [i, d["key"], d["layout"], r["group"], r["seed"], r["result"], r["seconds"], r["frames"], r["marker"], r["clearance"], r.get("marker_updates", 0), r.get("false_pause_suppressed", 0), r.get("antifreeze_triggers", 0)]
            )
        for g in groups:
            by_room[g].append(per_g[g])

    room_ok = {}
    room_found = {}
    room_post_to = {}
    for g in groups:
        rr = all_rows[g]
        ok = sum(r["result"] == "ok" for r in rr)
        col = sum(r["result"] == "collision" for r in rr)
        to = sum(r["result"] == "timeout" for r in rr)
        found = sum(r["marker"] is not None for r in rr)
        post_to = sum(r["marker"] is not None and r["result"] == "timeout" for r in rr)
        post_ok = sum(r["marker"] is not None and r["result"] == "ok" for r in rr)
        post_col = sum(r["marker"] is not None and r["result"] == "collision" for r in rr)
        conv = (post_ok / found * 100.0) if found else 0.0
        room_ok[g] = np.array([np.mean([r["result"] == "ok" for r in q]) for q in by_room[g]])
        room_found[g] = np.array([np.mean([r["marker"] is not None for r in q]) for q in by_room[g]])
        room_post_to[g] = np.array([np.mean([r["marker"] is not None and r["result"] == "timeout" for r in q]) for q in by_room[g]])
        lines.append(
            f"  {g:7s} (n={len(rr):3d}): ok={ok:3d} ({ok/len(rr)*100:5.1f}%) | coll={col:2d} | to={to:3d} | found={found:3d} | post_found_to={post_to:3d} | found->ok={conv:5.1f}%"
        )

    lines.append("  Paired room-level differences (percentage points, 95% bootstrap CI):")
    for a, b, desc in [
        ("G_M1", "G0", "M1 marker fusion alone vs G0"),
        ("G_M12", "G_M1", "+M2 anti-freeze & static guard"),
        ("G_M123", "G_M12", "+M3 persistent log-odds occupancy map"),
        ("G_Nav5", "G_M123", "+frontier exploration on top of M123"),
        ("G_M123", "G0", "Total M1+M2+M3 vs G0 (linear)"),
        ("G_M123", "GE", "Total M1+M2+M3 vs Round-4 GE (linear)"),
        ("G_Nav5", "G0", "Nav5 vs G0 (linear)"),
        ("G_Nav5", "GE", "Nav5 vs Round-4 GE (linear)"),
        ("B_M123", "B0", "Fly+Lin M123 vs B0"),
        ("B_Nav5", "BE", "Fly+Lin Nav5 vs Round-4 BE"),
        ("D_M123", "D0", "Fly+JEPA M123 vs D0"),
        ("D_M123", "DE", "Fly+JEPA M123 vs Round-4 DE"),
        ("D_Nav5", "D0", "Fly+JEPA Nav5 vs D0"),
        ("D_Nav5", "DE", "Fly+JEPA Nav5 vs Round-4 DE"),
        ("D_M123", "B_M123", "JEPA vs Linear on M123"),
        ("D_Nav5", "B_Nav5", "JEPA vs Linear on Nav5"),
    ]:
        m, lo, hi = paired_ci(room_ok[a], room_ok[b])
        mf, lof, hif = paired_ci(room_found[a], room_found[b])
        mp, lop, hip = paired_ci(room_post_to[a], room_post_to[b])
        sig = "*" if (lo > 0 or hi < 0) else " "
        lines.append(
            f"  {sig} {a:7s} - {b:7s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | post_to {mp:+6.2f}pp [{lop:+6.2f}, {hip:+6.2f}] | found {mf:+6.2f}pp [{lof:+6.2f}, {hif:+6.2f}]  ({desc})"
        )
    lines.append(f"\nE2 total verified: {total_runs} runs, {total_frames:,} physics frames")
    with (R5 / f"e2-{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "key", "layout", "group", "seed", "result", "seconds", "frames", "found_tick", "clearance", "marker_updates", "false_pause_suppressed", "antifreeze_triggers"])
        w.writerows(csv_rows)
    return "\n".join(lines), total_runs, total_frames


def report_e3(stage="full"):
    lines = [f"\n=== E3: JEPA TRUE POSITIONING & ARCHITECTURAL LEVEL ({stage}) ==="]
    total_runs = total_frames = 0

    # E3-a
    f_a = R5 / f"e3a-{stage}"
    if f_a.exists():
        n_each = 10 if stage == "smoke" else 60
        preds = ["B_lin", "D_jepa", "D_lat", "O_ego"]
        lines.append(f"\n--- E3-a: Ego-Dynamics Information Ceiling ({n_each} cross + {n_each} search, 3 fly seeds) ---")
        for task in ("cross", "search"):
            by_r = defaultdict(list)
            all_r = defaultdict(list)
            for i in range(n_each):
                d = json.loads((f_a / f"{task}-{i:03d}.json").read_text())
                per = defaultdict(list)
                for r in d["rows"]:
                    assert r["result"] == r["audit"][0] and r["frames"] == r["audit"][1]
                    total_runs += 1
                    total_frames += r["frames"]
                    per[r["group"]].append(r)
                    all_r[r["group"]].append(r)
                for p in preds:
                    by_r[p].append(per[p])
            lines.append(f"  Task={task}:")
            rm = {}
            for p in preds:
                rr = all_r[p]
                ok = sum(r["result"] == "ok" for r in rr)
                col = sum(r["result"] == "collision" for r in rr)
                to = sum(r["result"] == "timeout" for r in rr)
                rm[p] = np.array([np.mean([r["result"] == "ok" for r in q]) for q in by_r[p]])
                lines.append(f"    {p:7s}: ok={ok:3d}/{len(rr)} ({ok/len(rr)*100:5.1f}%) | coll={col:3d} | to={to:3d}")
            for a, b in [("D_jepa", "B_lin"), ("D_lat", "B_lin"), ("O_ego", "B_lin"), ("O_ego", "D_jepa")]:
                m, lo, hi = paired_ci(rm[a], rm[b])
                diff_traces = sum(x["trace"] != y["trace"] for x, y in zip(all_r[a], all_r[b]))
                sig = "*" if (lo > 0 or hi < 0) else " "
                lines.append(f"    {sig} {a:7s} - {b:7s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | changed_traces={diff_traces}/{len(all_r[a])}")

    # E3-b
    f_b = R5 / f"e3b-{stage}"
    if f_b.exists():
        n_b = 10 if stage == "smoke" else 120
        preds = ["B_lin", "D_jepa", "D_lat", "O_ego"]
        lines.append(f"\n--- E3-b: High-Nonlinearity / Agile Disturbance Stress Test ({n_b} open-air rooms) ---")
        for pol in ("full", "fly"):
            by_r = defaultdict(list)
            maes = defaultdict(list)
            for i in range(n_b):
                d = json.loads((f_b / f"{i:03d}.json").read_text())
                per = defaultdict(list)
                for r in d["rows"]:
                    if r["policy"] != pol:
                        continue
                    total_runs += 1
                    per[r["pred"]].append(r)
                    maes[r["pred"]].append(r["pos_mae_mm"])
                for p in preds:
                    by_r[p].append(per[p])
            lines.append(f"  Policy={pol}:")
            rm = {}
            for p in preds:
                ok_arr = np.array([np.mean([r["result"] == "ok" for r in q]) for q in by_r[p]])
                rm[p] = ok_arr
                tot_n = sum(len(q) for q in by_r[p])
                tot_ok = sum(r["result"] == "ok" for q in by_r[p] for r in q)
                lines.append(f"    {p:7s}: ok={tot_ok:3d}/{tot_n} ({tot_ok/tot_n*100:5.1f}%) | 0.5s_pos_MAE={np.mean(maes[p]):6.2f}mm (median={np.median(maes[p]):6.2f}mm)")
            for a, b in [("D_jepa", "B_lin"), ("D_lat", "B_lin"), ("O_ego", "B_lin"), ("O_ego", "D_jepa")]:
                m, lo, hi = paired_ci(rm[a], rm[b])
                sig = "*" if (lo > 0 or hi < 0) else " "
                lines.append(f"    {sig} {a:7s} - {b:7s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}]")

    # E3-c
    f_c = R5 / f"e3c-{stage}"
    if f_c.exists():
        n_each = 10 if stage == "smoke" else 120
        groups = ["G0", "G_WM", "G_WM_lfwd", "G_WM_look", "B0", "D0", "B_WM", "D_WM"]
        lines.append(f"\n--- E3-c: Scene-Aware Multi-Step World Model (WMNav) vs Single-Step Ego-Only ({n_each} std + {n_each} randphase) ---")
        csv_c = []
        for phase_mode in ("std", "randphase"):
            by_r = defaultdict(list)
            all_r = defaultdict(list)
            for i in range(n_each):
                d = json.loads((f_c / f"{phase_mode}-{i:03d}.json").read_text())
                per = defaultdict(list)
                for r in d["rows"]:
                    assert r["result"] == r["audit"][0] and r["frames"] == r["audit"][1]
                    total_runs += 1
                    total_frames += r["frames"]
                    per[r["group"]].append(r)
                    all_r[r["group"]].append(r)
                    csv_c.append([phase_mode, i, d["key"], r["group"], r["seed"], r["result"], r["seconds"], r["frames"], r["clearance"], len(r["turns"])])
                for g in groups:
                    by_r[g].append(per[g])
            lines.append(f"  Phase={phase_mode} (N={n_each} rooms):")
            rm = {}
            cm = {}
            for g in groups:
                rr = all_r[g]
                ok = sum(r["result"] == "ok" for r in rr)
                col = sum(r["result"] == "collision" for r in rr)
                to = sum(r["result"] == "timeout" for r in rr)
                rm[g] = np.array([np.mean([r["result"] == "ok" for r in q]) for q in by_r[g]])
                cm[g] = np.array([np.mean([r["result"] == "collision" for r in q]) for q in by_r[g]])
                lines.append(f"    {g:10s} (n={len(rr):3d}): ok={ok:3d} ({ok/len(rr)*100:5.1f}%) | coll={col:3d} | to={to:3d} | turns={sum(bool(r['turns']) for r in rr)}")
            for a, b, desc in [
                ("G_WM", "G0", "Scene-Aware Multi-Step WM vs Ego-Only Linear"),
                ("G_WM_look", "G_WM_lfwd", "TRUE side-pixel gain inside WM (look vs look_fwd)"),
                ("G_WM_look", "G_WM", "On-demand side look + WM vs WM alone"),
                ("B_WM", "B0", "Fly+Lin Scene-Aware WM vs B0"),
                ("D_WM", "D0", "Fly+JEPA Scene-Aware WM vs D0"),
                ("D_WM", "B_WM", "JEPA vs Linear inside Scene-Aware WM"),
            ]:
                m, lo, hi = paired_ci(rm[a], rm[b])
                mc, loc, hic = paired_ci(cm[a], cm[b])
                sig = "*" if (lo > 0 or hi < 0) else " "
                lines.append(f"    {sig} {a:10s} - {b:10s}: ok {m:+6.2f}pp [{lo:+6.2f}, {hi:+6.2f}] | coll {mc:+6.2f}pp [{loc:+6.2f}, {hic:+6.2f}]  ({desc})")
        with (R5 / f"e3c-{stage}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["phase_mode", "case", "key", "group", "seed", "result", "seconds", "frames", "clearance", "turns"])
            w.writerows(csv_c)
    lines.append(f"\nE3 total verified: {total_runs} runs, {total_frames:,} physics frames")
    return "\n".join(lines), total_runs, total_frames


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "full"
    parts = []
    tot_r = tot_f = 0
    if (R5 / f"e1-{stage}").exists():
        txt, r, f = report_e1(stage)
        parts.append(txt); tot_r += r; tot_f += f
    if (R5 / f"e2-{stage}").exists():
        txt, r, f = report_e2(stage)
        parts.append(txt); tot_r += r; tot_f += f
    if any((R5 / f"{s}-{stage}").exists() for s in ("e3a", "e3b", "e3c")):
        txt, r, f = report_e3(stage)
        parts.append(txt); tot_r += r; tot_f += f
    parts.append(f"\n=== GRAND TOTAL ({stage}): {tot_r} runs, {tot_f:,} replayed 120 Hz frames ===")
    out = "\n".join(parts)
    print(out)
    (R5 / f"report-{stage}.txt").write_text(out)


if __name__ == "__main__":
    main()
