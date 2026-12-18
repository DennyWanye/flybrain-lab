"""Recount task-level outcomes independently of the online counters."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def check(d, r):
    assert len(r["choices"]) == len(r["times"]) > 0
    assert all(cmd in ids for _, _, ids, cmd in r["choices"])
    assert len(r["trajectory"]) <= 150
    skips = 29 if d["kind"] == 2 else 0
    # Little-endian, one bit per 120 Hz tick.
    bits = "".join(format(n, "012b")[::-1] for n in r["tick_runs"][skips:])
    ix = bits.find("1" * 240)
    assert (ix >= 0) == (r["reason"] == "ok")
    if ix >= 0:
        assert abs(r["seconds"] * 120 - (skips * 12 + ix + 240)) < 1e-6
    if r["reason"] == "timeout":
        assert len(r["trajectory"]) == 150
    q = np.asarray(r["trajectory"])[:, 1:8]
    g = np.array(d["goal"])
    valid = (
        (np.linalg.norm(q[:, :3] - g[:3], axis=1) <= 0.1)
        & (np.linalg.norm(q[:, 3:6], axis=1) <= 0.1)
        & (abs((q[:, 6] - g[3] + np.pi) % (2 * np.pi) - np.pi) <= np.pi / 18)
    )
    assert np.array_equal(
        valid[: len(r["tick_runs"])], np.asarray(r["tick_runs"]) >= 2048
    )


def report(folder, reference, n, trial):
    runs = {k: [] for k in "ABCDEFG"}
    scores = []
    differences = Counter()
    witness = {}
    types = []
    for i in range(n):
        name = f"{i:03d}.json"
        d = json.loads((folder / name).read_text())
        ref = json.loads((reference / name).read_text())
        assert d["key"] == ref["key"] == i + (120000 if trial else 420000)
        rows = d["rows"] + [ref["row"]]
        assert len(rows) == 17
        if not trial:
            assert i % 4 == d["kind"]
        types.append(d["kind"])
        scenario = []
        for k, collected in runs.items():
            rr = [r for r in rows if r["mode"] == k]
            assert [r["seed"] for r in rr] == ([0] if k in "EG" else [11, 22, 33])
            for r in rr:
                check(d, r)
            scenario.append(np.mean([r["reason"] == "ok" for r in rr]))
            collected.extend(rr)
        scores.append(scenario)
        for k in "ABCEF":
            for j in range(3):
                a, b = runs["D"][-3 + j], runs[k][-1 if k == "E" else -3 + j]
                if a["trajectory"] != b["trajectory"]:
                    differences[k] += 1
                if (a["reason"] == "ok") != (b["reason"] == "ok"):
                    witness.setdefault(k, [i, j, a["reason"], b["reason"]])
    scores = np.array(scores)
    np.savetxt(
        folder.parent / (folder.name + "-paired.csv"),
        scores,
        delimiter=",",
        header="A,B,C,D,E,F,G",
        comments="",
    )
    print(
        "scenarios",
        n,
        Counter(types),
        "distinct trajectories vs D",
        differences,
        "examples",
        witness,
    )
    for j, k in enumerate(runs):
        rows = runs[k]
        lat = np.array([x for r in rows for x in r["times"]])
        good = [r["seconds"] for r in rows if r["reason"] == "ok"]
        per = len(rows) // n
        recovery = [
            r["seconds"] - 2.9
            for i, r in enumerate(rows)
            if types[i // per] == 2 and r["reason"] == "ok"
        ]
        print(
            k,
            len(rows),
            dict(Counter(r["reason"] for r in rows)),
            round(100 * scores[:, j].mean(), 2),
            "by type",
            np.round(
                [100 * scores[np.array(types) == g, j].mean() for g in range(4)], 2
            ),
            "median_s",
            round(float(np.median(good)), 3),
            "capped_mean_s",
            round(float(np.mean([r["seconds"] for r in rows])), 3),
            "latency",
            np.round(np.percentile(lat, [50, 95, 100]), 3),
            "late",
            sum(lat >= 100),
            "of",
            len(lat),
            "peak_mps",
            round(max(r["speed"] for r in rows), 3),
            "median_excess_cm",
            round(float(np.median([r["overshoot"] for r in rows])) * 100, 2),
            "recovery_s",
            round(float(np.median(recovery)), 3),
        )
    rng = np.random.default_rng(274361)
    ix = rng.integers(n, size=(10000, n))
    for j, k in enumerate("ABCEFG"):
        delta = (scores[:, 3] - scores[:, "ABCDEFG".index(k)]) * 100
        alpha = 1.25 if k in "EF" else 2.5
        print(
            "D minus",
            k,
            round(float(delta.mean()), 3),
            np.round(np.percentile(delta[ix].mean(1), [alpha, 100 - alpha]), 3),
        )


if __name__ == "__main__":
    r = Path(os.environ["R"])
    trial = sys.argv[1] == "smoke"
    report(
        r / ("pilot4" if trial else "final"),
        r / ("reference-smoke" if trial else "reference"),
        10 if trial else 300,
        trial,
    )
