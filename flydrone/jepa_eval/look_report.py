"""Count matches by independently generated room, never by neural weight."""

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

dest = Path(os.environ["R"]) / "look"
groups = ["G0", "GX", "GT", "GM", "GE", "GN", "GP", "GR", "B0", "BE", "D0", "DE"]


def yaw_change(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi) * 180 / np.pi


def report(n):
    data = defaultdict(list)
    frames = 0
    out = []
    keys = set()
    for i in range(n):
        name = f"{i:03d}.json"
        d, e = (json.loads((dest / f / name).read_text()) for f in ("main", "extra"))
        assert d["key"] == e["key"] and d["key"] not in keys and d["kind"] == 3 + i % 2
        keys.add(d["key"])
        assert len(d["rows"]) == 17 and len(e["rows"]) == 3
        rows = d["rows"] + e["rows"]
        by = {g: [x for x in rows if x["group"] == g] for g in groups}
        for g, rr in by.items():
            assert [x["seed"] for x in rr] == ([0] if g[0] == "G" else [11, 22, 33])
            for r in rr:
                assert r["result"] == r["audit"][0] and r["frames"] == r["audit"][1]
                assert (r["audit"][2] <= 0) == (r["result"] == "collision")
                assert r["result"] in ("ok", "collision", "timeout", "limit")
                assert g == "GX" or not r["hidden"]
                if d["kind"] == 4 and r["result"] == "ok":
                    assert r["marker"] is not None
                frames += r["frames"]
                out.append(
                    [
                        i,
                        d["key"],
                        d["kind"],
                        g,
                        r["seed"],
                        r["result"],
                        r["seconds"],
                        r["marker"],
                        r["audit"][2],
                        len(r["turns"]),
                        len(r["hidden"]),
                        r["changes"],
                        len(r["vantages"]),
                    ]
                )
            data[g].append(rr)
        x, y, z = by["GX"][0], by["GT"][0], by["GR"][0]
        assert x["turns"] == y["turns"] and x["end"] == y["end"]
        if x["turns"]:
            a = x["turns"][0][0]
            b = x["end"] or len(x["trace"])
            assert x["trace"][:b] == y["trace"][:b]
            assert set(x["hidden"]) == set(range(a + 1, b)).intersection(range(0, b, 2))
            assert z["turns"][0] == [a, 15 - x["turns"][0][1]]
        else:
            assert not z["turns"]
    print("rooms, runs, frames", len(keys), len(out), frames)
    with (dest / f"scores-{n}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "key",
                "kind",
                "group",
                "seed",
                "result",
                "elapsed_s",
                "found_tick",
                "clearance_m",
                "turns",
                "hidden",
                "cleared",
                "vantages",
            ]
        )
        w.writerows(out)
    for side in [0, 1]:
        print("CROSSING" if not side else "SEARCH")
        metrics = {}
        trajectory = {}
        for g in groups:
            selected = data[g][side::2]
            rows = [r for q in selected for r in q]
            metrics[g] = np.array(
                [
                    [
                        np.mean([r["result"] == o for r in q])
                        for o in ["ok", "collision", "timeout"]
                    ]
                    + [np.mean([r["marker"] is not None for r in q])]
                    for q in selected
                ]
            )
            trajectory[g] = rows
            moved = [r for r in rows if r["turns"]]
            seconds = []
            angle = []
            back = []
            for r in moved:
                a = r["turns"][0][0]
                b = r["end"] or len(r["trace"])
                ref = r["trace"][a - 1][4]
                angle.append(max(yaw_change(ref, z[4]) for z in r["trace"][a:b]))
                if r["end"] is not None:
                    back.append(yaw_change(ref, r["trace"][b - 1][4]))
                    seconds.append((b - a) * 0.1)
            print(
                g,
                len(rows),
                dict(Counter(r["result"] for r in rows)),
                "found",
                sum(r["marker"] is not None for r in rows),
                "sweeps",
                len(moved),
                "complete",
                len(seconds),
                "masked",
                sum(len(r["hidden"]) for r in rows),
                "changed-map",
                sum(r["changes"] > 0 for r in rows),
                "viewpoint",
                sum(len(r["vantages"]) > 0 for r in rows),
                "angle,return,sec median",
                np.round([np.median(z) for z in [angle, back, seconds]], 2)
                if seconds
                else "-",
            )
        rng = np.random.default_rng(274607)
        sample = rng.integers(len(selected), size=(10000, len(selected)))
        for g, h in [
            ("GT", "GX"),
            ("GT", "G0"),
            ("GM", "GT"),
            ("GE", "GM"),
            ("GN", "G0"),
            ("GP", "GN"),
            ("GE", "GP"),
            ("GT", "GR"),
            ("BE", "B0"),
            ("DE", "D0"),
            ("DE", "BE"),
        ]:
            delta = (metrics[g] - metrics[h]) * 100
            ci = np.percentile(delta[sample].mean(1), [2.5, 97.5], axis=0)
            dist = Counter(
                (a["result"], b["result"]) for a, b in zip(trajectory[g], trajectory[h])
            )
            print(
                g + "-" + h,
                "success",
                np.round([delta[:, 0].mean(), *ci[:, 0]], 2),
                "collision",
                np.round([delta[:, 1].mean(), *ci[:, 1]], 2),
                "found",
                np.round([delta[:, 3].mean(), *ci[:, 3]], 2),
                "changed",
                sum(
                    a["trace"] != b["trace"]
                    for a, b in zip(trajectory[g], trajectory[h])
                ),
            )
            if (g, h) in [("GT", "GX"), ("DE", "D0"), ("GE", "GM")]:
                print(dict(dist))


if __name__ == "__main__":
    report(int(sys.argv[1]))
