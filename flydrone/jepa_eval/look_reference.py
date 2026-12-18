"""Additional linear-policy controls, scored separately."""

import json
import sys

from .look_trial import LinearOnly, Look, audit, case, dest, simulate


class NoTurn(Look):
    def force(self, y, k):
        return None


class OtherSide(Look):
    def force(self, y, k):
        cmd = super().force(y, k)
        if cmd is not None and len(self.turns) == 1:
            self.peek = 15 - cmd
            self.turns[0][1] = self.peek
        return self.peek


if __name__ == "__main__":
    trial = sys.argv[1] == "smoke"
    out = dest / ("dev-extra" if trial else "extra")
    out.mkdir(exist_ok=True)
    p = LinearOnly()
    for i in range(10 if trial else 120):
        r = case(i, trial)
        rows = []
        for tag, cls, version in [
            ("GN", NoTurn, "M"),
            ("GP", NoTurn, "E"),
            ("GR", OtherSide, "T"),
        ]:
            nav = cls(None if r.kind == 4 else r.goal[:2].copy(), version)
            row = simulate(r, "G", 0, None, p, navigator=lambda target, n=nav: n)
            row.update(
                group=tag,
                turns=nav.turns,
                end=nav.end,
                hidden=nav.hidden,
                changes=nav.changes,
                vantages=nav.vantages,
            )
            row["audit"] = audit(r, row)
            assert tag == "GR" or not nav.turns
            rows.append(row)
        (out / f"{i:03}.json").write_text(
            json.dumps({"key": r.key, "rows": rows}, allow_nan=False)
        )
        if i % 10 == 9:
            print(i + 1, flush=True)
