"""Independent crossing ablation. Only the pause release rule varies."""

import json
import sys
from collections import Counter

import numpy as np

from .bridge import t
from .vision_trial import (
    Eye,
    LinearOnly,
    Memory,
    Navigator,
    audit,
    base,
    generate,
    simulate,
)


class Release(Memory):
    def __init__(self, target, variant, eye, style):
        super().__init__(target, variant, eye)
        self.crossed = -1
        self.side = 0
        self.style = style
        self.releases = 0

    def sense(self, y, image, k):
        super().sense(y, image, k)
        if self.style == "original":
            return
        if self.style == "no_blind":
            # Retain the approach predictor but not the extra outbound timer.
            self.paused = k < max(self.wait_until, self.unseen_until, self.cue_until)
            return
        if self.tracklets and self.tracklets[-1][0] == k:
            center = self.tracklets[-1][1]
            off = center[1] - y[1]
            prev = [
                (j, p)
                for j, p in self.tracklets
                if 0 < k - j <= 8 and abs(p[0] - center[0]) < 0.15
            ]
            if prev:
                j, p = prev[0]
                vel = (center[1] - p[1]) / ((k - j) * 0.1)
                if abs(off) < 0.22 and abs(vel) > 0.2:
                    self.crossed = k
                    self.side = np.sign(vel)
                if (
                    k - self.crossed <= 10
                    and self.side * off > 0.22
                    and self.side * vel > 0.14
                ):
                    self.cleared_until = k + 25
                    self.gap_side = 0
                    self.blind_until = self.cue_until = self.unseen_until = k
                    self.paused = k < self.wait_until
                    self.releases += 1


if __name__ == "__main__":
    smoke = sys.argv[1] == "smoke"
    out = base / ("release-test" if smoke else "release")
    out.mkdir(exist_ok=True)
    eye = Eye()
    pred = LinearOnly()
    counts = {}
    with t.jit.optimized_execution(False):
        for i in range(10 if smoke else 60):
            r = generate((90000 if smoke else 100000) + 5 * i + 3, smoke)
            eye.cache.clear()
            result = {}
            for variant, style in [
                ("0", "baseline"),
                ("P", "original"),
                ("V", "original"),
                ("P", "no_blind"),
                ("P", "observed"),
                ("V", "observed"),
            ]:
                nav = (
                    Navigator(r.goal[:2].copy())
                    if variant == "0"
                    else Release(r.goal[:2].copy(), variant, eye, style)
                )
                row = simulate(r, "G", 0, None, pred, lambda target, n=nav: n)
                key = variant + "_" + style
                row.update(audit=audit(r, row), releases=getattr(nav, "releases", 0))
                result[key] = row
                counts.setdefault(key, Counter())[row["result"]] += 1
            fn = out / f"{i:03}.json"
            fn.write_text(json.dumps({"key": r.key, "runs": result}, allow_nan=False))
            if i % 10 == 9:
                print(i + 1, counts, flush=True)
