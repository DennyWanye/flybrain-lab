"""Summarize prespecified paired action controls and independent trigger diagnostics."""

import csv
import json
from collections import Counter

from .look_report import dest, np


def summarize():
    main = set()
    events = set()
    rows = []
    for i in range(120):
        name = f"{i:03d}.json"
        main.add(json.loads((dest / "main" / name).read_text())["key"])
        d = json.loads((dest / "events" / name).read_text())
        events.add(d["key"])
        r = d["rows"]
        assert len(r) == 4 and d["kind"] == 3 + i % 2
        for a in r:
            assert a["audit"][:2] == [a["result"], a["frames"]]
        assert r[2]["turns"] == r[3]["turns"]
        rows.append(r)
    assert len(main) == len(events) == 120 and main.isdisjoint(events)
    print("events frames", sum(a["frames"] for rr in rows for a in rr))
    with (dest / "events.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(["index", "group", "trigger", "result", "seconds", "marker_frame"])
        for i, rr in enumerate(rows):
            for a in rr:
                w.writerow(
                    [
                        i,
                        a["group"],
                        a["trigger"],
                        a["result"],
                        a["seconds"],
                        a["marker"],
                    ]
                )
    for s in (0, 1):
        arr = rows[s::2]
        rng = np.random.default_rng(274607)
        ix = rng.integers(60, size=(10000, 60))
        for j in range(4):
            a = [x[j] for x in arr]
            print(
                s,
                a[0]["group"],
                Counter(r["result"] for r in a),
                "trigger",
                sum(bool(r["turns"]) for r in a),
                "seen",
                sum(r["marker"] is not None for r in a),
            )
        for j in (0, 1, 2):
            delta = (
                np.array(
                    [
                        int(r[3]["result"] == "ok") - int(r[j]["result"] == "ok")
                        for r in arr
                    ]
                )
                * 100
            )
            print(
                "Event vs",
                j,
                np.round(
                    [delta.mean(), *np.percentile(delta[ix].mean(1), [2.5, 97.5])], 2
                ),
                Counter((r[j]["result"], r[3]["result"]) for r in arr),
            )


if __name__ == "__main__":
    summarize()
