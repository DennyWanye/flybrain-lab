"""Paired inference by scene; all runs and failures contribute to the denominator."""

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

base = Path(os.environ["R"]) / "vision"


def read(folder, i):
    return json.loads((base / folder / f"{i:03}.json").read_text())


def report(n):
    seen = set()
    groups = defaultdict(list)
    pairs = [
        ("GM", "G0"),
        ("GP", "GM"),
        ("GV", "GP"),
        ("DV", "DP"),
        ("DP", "D0"),
        ("DV", "D0"),
        ("DV", "BV"),
        ("GX", "GV"),
        ("BV", "B0"),
    ]
    stats = defaultdict(Counter)
    export = []
    measured = []
    results = ["ok", "collision", "timeout", "limit"]
    tags = ("G0", "GM", "GP", "GV", "GX", "B0", "BV", "D0", "DP", "DV")
    for i in range(n):
        d = read("main", i)
        ref = read("reference", i)
        expected = 1870003 + 5 * i if i % 2 == 0 else 1832004 + 5 * (i // 2)
        assert d["key"] == ref["key"] == expected and expected not in seen, (
            d["key"],
            expected,
        )
        seen.add(expected)
        assert d["kind"] == 3 + i % 2
        rows = d["rows"] + ref["rows"]
        assert len(rows) == 20
        measured.extend(d["uncached_ms"])
        by = {k: [r for r in rows if r["tag"] == k] for k in tags}
        for k, b in by.items():
            assert [r["seed"] for r in b] == (
                [0] if k.startswith("G") else [11, 22, 33]
            )
            for r in b:
                assert (r["result"], r["frames"]) == tuple(r["audit"][:2])
                assert r["result"] in results and len(r["eye"]) == r["motion"][1]
                assert k[-1] in "VX" or len(r["eye"]) == 0
                assert r["result"] != "ok" or d["kind"] == 3 or r["marker"] is not None
                export.append(
                    [
                        expected,
                        d["kind"],
                        k,
                        r["seed"],
                        r["result"],
                        r["seconds"],
                        r["marker"],
                        r["audit"][2],
                        len(r["eye"]),
                        r["motion"][2] + r["motion"][6],
                    ]
                )
            groups[k].append(b)
        for a, b in pairs:
            for x, y in zip(by[a], by[b]):
                s = stats[a + "-" + b, d["kind"]]
                s[x["result"], y["result"]] += 1
                s["different"] += x["trace"] != y["trace"]
                if (a, b) in [("DV", "DP"), ("GV", "GP")] and x["trace"] != y["trace"]:
                    assert x["motion"][2] + x["motion"][6] > 0
    print(
        "scenes",
        len(seen),
        "runs",
        len(export),
        "calls without cache (including mirror)",
        len(measured),
    )
    with (base / f"scores-{n}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "key",
                "kind",
                "tag",
                "seed",
                "result",
                "seconds",
                "found_tick",
                "min_clearance_m",
                "optical_calls",
                "cue_triggers",
            ]
        )
        w.writerows(export)
    for kind in [3, 4]:
        print("SCENARIO", kind)
        matrix = {}
        for k in tags:
            selected = groups[k][kind - 3 :: 2]
            matrix[k] = np.array(
                [
                    [
                        np.mean([row["result"] == outcome for row in scene])
                        for outcome in results
                    ]
                    for scene in selected
                ]
            )
            rr = [row for scene in selected for row in scene]
            print(
                k,
                len(rr),
                *[sum(r["result"] == o for r in rr) for o in results],
                "found",
                sum(r["marker"] is not None for r in rr),
                "motion",
                np.sum([r["motion"] for r in rr], axis=0).tolist(),
                "median successful seconds",
                round(
                    float(np.median([r["seconds"] for r in rr if r["result"] == "ok"])),
                    2,
                )
                if any(r["result"] == "ok" for r in rr)
                else "-",
            )
        rng = np.random.default_rng(274546)
        count = len(matrix["G0"])
        ix = rng.integers(count, size=(10000, count))
        for a, b in pairs:
            delta = (matrix[a] - matrix[b]) * 100
            ci = np.percentile(delta[ix].mean(1), [2.5, 97.5], axis=0)
            print(
                a + "-" + b,
                "ok",
                np.round([delta[:, 0].mean(), *ci[:, 0]], 2),
                "coll",
                np.round([delta[:, 1].mean(), *ci[:, 1]], 2),
                "trajectories changed",
                stats[a + "-" + b, kind]["different"],
            )
            if a in ("DV", "GV") and b in ("DP", "GP"):
                print(dict(stats[a + "-" + b, kind]))


if __name__ == "__main__":
    report(int(sys.argv[1]))
