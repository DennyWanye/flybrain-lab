"""Exploratory signal-triggered sweeps on separate random seeds."""

import json
import sys
from collections import deque

import numpy as np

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
from .room_sensor import ANGLES


class Trigger(Look):
    def __init__(self, target, version):
        super().__init__(target, version)
        self.hist = deque(maxlen=12)
        self.active_edge = 0
        self.lost = -100
        self.recheck = 0
        self.trigger = None

    def observe(self, y, img, k):
        super().observe(y, img, k)
        if self.turns:
            return
        self.hist.append(y[:2].copy())
        d = img[0]
        i = np.flatnonzero((d < 1.1) & (abs(ANGLES) > 0.5))
        edge = np.sign(np.median(ANGLES[i])) if len(i) >= 3 else 0
        if self.active_edge and not edge:
            self.lost = k
            self.recheck = self.active_edge
        self.active_edge = edge

    def force(self, y, k):
        if self.turns:
            return super().force(y, k)
        if self.paused:
            return None
        if self.search:
            if (
                self.target is not None
                or len(self.hist) < 12
                or np.linalg.norm(y[:2] - self.hist[0]) > 0.085
            ):
                return None
            side = -np.sign(y[1]) if abs(y[1]) > 0.08 else (self.side or 1)
            self.trigger = "stall"
        else:
            if not self.recheck or k - self.lost > 12:
                return None
            side = self.recheck
            self.trigger = "edge"
        self.peek = 8 if side > 0 else 7
        self.turns.append([k, self.peek])
        return self.peek


def main(trial):
    p = LinearOnly()
    folder = dest / ("events-dev" if trial else "events")
    folder.mkdir(exist_ok=True)
    for i in range(10 if trial else 120):
        r = (
            generate(210000 + i * 5 + 3, trial)
            if i % 2 == 0
            else unseen(52002 + i // 2, trial)
        )
        rows = []
        for tag in ["base", "scheduled", "blind", "event"]:
            cls = Trigger if tag in ("blind", "event") else Look
            variant = {"base": "0", "scheduled": "T", "event": "T", "blind": "X"}[tag]
            nav = cls(None if r.kind == 4 else r.goal[:2].copy(), variant)
            row = simulate(r, "G", 0, None, p, navigator=lambda target, n=nav: n)
            row.update(
                group=tag,
                turns=nav.turns,
                hidden=nav.hidden,
                end=nav.end,
                trigger=getattr(nav, "trigger", None),
            )
            row["audit"] = audit(r, row)
            rows.append(row)
        paired(rows[2], rows[3])
        if not rows[3]["turns"]:
            assert rows[0]["trace"] == rows[3]["trace"]
        (folder / f"{i:03}.json").write_text(
            json.dumps({"key": r.key, "kind": r.kind, "rows": rows}, allow_nan=False)
        )
        if i % 10 == 9:
            print(i + 1, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] == "smoke")
