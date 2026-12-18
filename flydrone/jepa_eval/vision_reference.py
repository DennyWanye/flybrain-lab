"""Supplemental two-frame mathematical cue, with no trained vision weights."""

import json
import sys
import time

import numpy as np

from .eye import base, fixtures
from .perception import Memory
from .reference import LinearOnly
from .room_audit import audit
from .room_sensor import ANGLES, RANGE
from .rooms import simulate
from .vision_trial import scenario


class Contrast:
    def __init__(self):
        self.times = []

    def direction(self, a, b):
        # Same depth samples, signed change of the horizontal centre of contrast.
        # Threshold corresponds to 0.04 radians in a 0.2 s sensor interval.
        start = time.perf_counter()

        def centroid(d):
            w = np.maximum(0.0, RANGE - np.nan_to_num(d, nan=RANGE) - 0.04)
            return w @ ANGLES / (w.sum() + 1e-9)

        value = (centroid(b) - centroid(a)) / 0.2
        self.times.append((time.perf_counter() - start) * 1000)
        return float(value)


if __name__ == "__main__":
    trial = sys.argv[1] == "smoke"
    out = base / ("reference-dev" if trial else "reference")
    out.mkdir(exist_ok=True)
    eye = Contrast()
    a = fixtures(eye, 10 if trial else 300, 3712 if trial else 271828)
    pred = np.where(abs(a[:, 1]) >= 0.2, np.sign(a[:, 1]), 0)
    print(
        "bar confusion",
        [
            [int((pred[a[:, 0] == j] == k).sum()) for k in (-1, 0, 1)]
            for j in (-1, 0, 1)
        ],
    )
    print("median ms", np.median(eye.times))
    model = LinearOnly()
    for i in range(10 if trial else 120):
        r = scenario(i, trial)
        nav = Memory(None if r.kind == 4 else r.goal[:2].copy(), "V", eye)
        row = simulate(r, "G", 0, None, model, navigator=lambda target, n=nav: n)
        row.update(tag="GX", motion=nav.counters, eye=nav.records, audit=audit(r, row))
        (out / f"{i:03d}.json").write_text(
            json.dumps({"key": r.key, "rows": [row]}, allow_nan=False)
        )
    print("audited", i + 1)
