"""Is any benefit of looking the other way attributable to the image?"""

import json
import sys

from .look_reference import OtherSide
from .look_trial import (
    LinearOnly,
    audit,
    case,
    dest,
    generate,
    paired,
    simulate,
    unseen,
)


def main(trial):
    p = LinearOnly()
    folder = dest / ("reverse-dev" if trial else "reverse")
    folder.mkdir(exist_ok=True)
    for i in range(10 if trial else 120):
        for j in range(2):
            if j == 0:
                r = case(i, trial)
                prev = "dev-extra" if trial else "extra"
                other = json.loads((dest / prev / f"{i:03}.json").read_text())
                assert r.key == other["key"]
                observed = other["rows"][2]
            else:
                r = (
                    generate(210000 + 5 * i + 3, trial)
                    if i % 2 == 0
                    else unseen(52002 + i // 2, trial)
                )
                prev = "events-dev" if trial else "events"
                old = json.loads((dest / prev / f"{i:03}.json").read_text())
                assert r.key == old["key"]
            rr = []
            for mode in ["X"] if j == 0 else ["X", "T"]:
                nav = OtherSide(None if r.kind == 4 else r.goal[:2].copy(), mode)
                row = simulate(r, "G", 0, None, p, navigator=lambda target, n=nav: n)
                row.update(turns=nav.turns, end=nav.end, hidden=nav.hidden)
                row["audit"] = audit(r, row)
                rr.append(row)
            if j == 0:
                rr.append(observed)
            else:
                fixed = old["rows"][1]
                if fixed["turns"]:
                    a, b = fixed["turns"][0]
                    assert rr[1]["turns"][0] == [a, 15 - b]
                    assert rr[1]["trace"][:a] == fixed["trace"][:a]
                else:
                    assert not rr[1]["turns"]
            paired(*rr)
            (folder / f"{j}-{i:03}.json").write_text(
                json.dumps({"key": r.key, "rows": rr}, allow_nan=False)
            )
        if i % 10 == 9:
            print(i + 1, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] == "smoke")
