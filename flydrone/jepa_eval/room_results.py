"""Aggregate by independent layout seed. Keep conditional search outcomes separate."""

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(os.environ["R"]) / "rooms"
groups = "ABCDEFG"


def summarize(folder, total):
    rows = {k: [] for k in groups}
    side = []
    different = Counter()
    case_scores = []
    case_kinds = []
    write = []
    seen = set()
    for i in range(total):
        name = f"{i:03d}.json"
        case = json.loads((root / folder / name).read_text())
        checks = json.loads((root / ("verified-" + folder) / name).read_text())
        assert case["key"] not in seen
        seen.add(case["key"])
        items = case["rows"]
        assert len(items) == 17
        if folder == "paired":
            assert case["key"] == 1800000 + i and case["kind"] == i % 5
        else:
            assert case["key"] == 1802004 + 5 * i and case["kind"] == 4
        category = case.get("layout", case["kind"])
        case_kinds.append(category)
        if len(checks) == 18:
            assert case["kind"] == 3
            wide = json.loads((root / "wide" / f"{case['key']}.json").read_text())[
                "row"
            ]
            items.append(wide)
            side.append((items[16]["result"], wide["result"]))
        assert len(checks) == len(items)
        for ix, (r, c) in enumerate(zip(items, checks)):
            mode = r["mode"] if ix != 17 else "W"
            assert c[0] == r["result"] and c[1] == r["frames"]
            write.append(
                [
                    case["key"],
                    category,
                    mode,
                    r["seed"],
                    c[0],
                    c[1],
                    *c[2:],
                    r["marker"],
                    r["seconds"],
                ]
            )
            if ix < 17:
                rows[mode].append(r)
        line = []
        for mode in groups:
            these = [r for r in items[:17] if r["mode"] == mode]
            assert [r["seed"] for r in these] == ([0] if mode in "EG" else [11, 22, 33])
            line.append(np.mean([r["result"] == "ok" for r in these]))
        case_scores.append(line)
        for x, y in [("D", "B"), ("D", "C"), ("E", "G")]:
            n = 1 if x == "E" else 3
            for a, b in zip(rows[x][-n:], rows[y][-n:]):
                different[x + y + "-trajectory"] += a["trace"] != b["trace"]
                different[x + y + "-outcome"] += a["result"] != b["result"]
                different[x + y + "-ok"] += (a["result"] == "ok") != (
                    b["result"] == "ok"
                )
    with (root / (folder + "-scored.csv")).open("w") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "key",
                "type",
                "method",
                "seed",
                "result",
                "frames",
                "clearance_m",
                "peak_mps",
                "x",
                "y",
                "z",
                "marker_at_10hz",
                "end_seconds",
            ]
        )
        w.writerows(write)
    print("paired independent layouts", total, "differences", different)
    by = np.array(case_kinds)
    ss = np.array(case_scores)
    print("kinds", Counter(case_kinds))
    for j, k in enumerate(groups):
        seq = rows[k]
        mult = len(seq) // total
        finds = [
            r for i, r in enumerate(seq) if folder == "extra" or by[i // mult] == 4
        ]
        discovered = sum(r["marker"] is not None for r in finds)
        lat = [v for r in seq for v in r["latency"]]
        print(
            k,
            len(seq),
            dict(Counter(r["result"] for r in seq)),
            round(100 * ss[:, j].mean(), 2),
            "rates",
            np.round([100 * ss[by == v, j].mean() for v in sorted(set(by))], 2),
            "collisions",
            [
                sum(
                    r["result"] == "collision"
                    for i, r in enumerate(seq)
                    if by[i // mult] == v
                )
                for v in sorted(set(by))
            ],
            "found",
            discovered,
            len(finds),
            "time_P50_P95_ms",
            np.round(np.percentile(lat, [50, 95]), 3),
            "err_cm",
            round(100 * np.mean([r["mean_error"] for r in seq]), 2),
        )
    rng = np.random.default_rng(274445)
    ix = rng.integers(total, size=(10000, total))
    for x, y in [("D", "C"), ("D", "B"), ("D", "F"), ("D", "E"), ("E", "G")]:
        delta = 100 * (ss[:, groups.index(x)] - ss[:, groups.index(y)])
        print(
            "delta",
            x,
            y,
            round(delta.mean(), 3),
            np.round(np.percentile(delta[ix].mean(1), [2.5, 97.5]), 3),
        )
    if side:
        print("side", len(side), Counter(side))
        for result in ["ok", "collision"]:
            change = 100 * np.array(
                [int(b == result) - int(a == result) for a, b in side]
            )
            diff = change[rng.integers(len(side), size=(10000, len(side)))].mean(1)
            print(
                result,
                sum(a == result for a, b in side),
                sum(b == result for a, b in side),
                round(change.mean(), 2),
                np.round(np.percentile(diff, [2.5, 97.5]), 2),
            )


if __name__ == "__main__":
    name = sys.argv[1]
    summarize(
        name,
        int(sys.argv[2]) if len(sys.argv) > 2 else {"paired": 300, "extra": 60}[name],
    )
