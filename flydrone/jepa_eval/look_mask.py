"""Matched no-image check for the scheduled sweeps on the second set."""

import json
import sys
from collections import Counter

from .look_trial import (
    LinearOnly,
    Look,
    audit,
    dest,
    generate,
    paired,
    simulate,
    unseen,
)


def main(trial):
    counts = Counter()
    p = LinearOnly()
    folder = dest / ("mask-dev" if trial else "mask")
    folder.mkdir(exist_ok=True)
    for i in range(10 if trial else 120):
        r = (
            generate(210000 + i * 5 + 3, trial)
            if i % 2 == 0
            else unseen(52002 + i // 2, trial)
        )
        before = json.loads(
            (dest / ("events-dev" if trial else "events") / f"{i:03}.json").read_text()
        )
        assert r.key == before["key"]
        old = before["rows"][1]
        nav = Look(None if r.kind == 4 else r.goal[:2].copy(), "X")
        row = simulate(r, "G", 0, None, p, navigator=lambda target, n=nav: n)
        row.update(turns=nav.turns, hidden=nav.hidden, end=nav.end)
        row["audit"] = audit(r, row)
        paired(row, old)
        counts[i % 2, row["result"], old["result"]] += 1
        (folder / f"{i:03}.json").write_text(
            json.dumps({"key": r.key, "row": row}, allow_nan=False)
        )
    print(counts)


if __name__ == "__main__":
    main(sys.argv[1] == "smoke")
