"""One frozen TuragaLab FlyVis model. Only depth-derived synthetic brightness is used."""

import time

import numpy as np
from scipy.sparse import csr_matrix

from .bridge import assets, sha, t
from .room_sensor import ANGLES, RANGE

base = assets / "vision"


class Eye:
    def __init__(self):
        assert (
            sha(base / "graph.npz")
            == "b219e614bbb7eadf868320444d5cb52daecb06ae16a28f95ebd48b27449ea50b"
        )
        assert (
            sha(base / "decode.pt")
            == "b49120b94c14832be2f7830a2132c0f9b43b3c93466cd46c372c14e92bf852c4"
        )
        d = dict(np.load(base / "graph.npz"))
        self.b = d["b"]
        self.idx = d["index"]
        self.tau = np.maximum(d["tau"], 0.02)
        n = len(self.b)
        self.w = csr_matrix((d["w"], (d["dst"], d["src"])), shape=(n, n))
        self.v = d["v"].astype(float) / 15
        self.angle = self.v * ANGLES[-1]
        self.decode = t.jit.load(str(base / "decode.pt"), map_location="cpu").eval()
        self.cache = {}
        self.times = []
        self.rest = self.b.copy()
        for _ in range(25):
            self.rest = self.step(self.rest, 0.87)

    def step(self, s, f):
        cur = self.w @ np.maximum(s, 0.0)
        cur[self.idx] += f
        return s + 1 / self.tau * (-s + self.b + cur) * 0.02

    def flow(self, s):
        return self.decode(t.from_numpy(s[None, None])).numpy()[0, 0]

    def validate(self):
        ref = np.load(base / "ref.npz")
        s = self.b.copy()
        err = [0.0, 0.0]
        for i, f in enumerate(ref["movie"]):
            s = self.step(s, f)
            err[0] = float(max(err[0], abs(s - ref["s"][i]).max()))
            err[1] = float(max(err[1], abs(self.flow(s) - ref["flow"][i]).max()))
        assert max(err) < 0.0001, err
        return err

    def pixels(self, d):
        depth = np.where(np.isfinite(d), d, RANGE)
        # Light background and a continuous, darker response to closer surfaces.
        light = np.clip(0.07 + 0.80 * depth / RANGE, 0.07, 0.87)
        return np.interp(
            self.angle,
            ANGLES,
            np.convolve(
                np.pad(light, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid"
            ),
        ).astype("f")

    def direction(self, a, b):
        return (self.raw(a, b) - self.raw(a[::-1], b[::-1])) * 0.5

    def raw(self, a, b):
        # Independent two-scan response. Use a cache only for byte-identical inputs.
        key = (a.tobytes(), b.tobytes())
        if key in self.cache:
            return self.cache[key]
        t0 = time.perf_counter()
        x = self.pixels(a)
        y = self.pixels(b)
        s = self.rest.copy()
        for _ in range(10):
            s = self.step(s, x)
        baseline = self.flow(s)[0]
        for i in range(1, 11):
            s = self.step(s, x + (i * 0.1) * (y - x))
        signal = self.flow(s)[0] - baseline
        weight = np.abs(x - y)
        score = float(signal @ weight / (weight.sum() + 1e-6))
        self.times.append(1000 * (time.perf_counter() - t0))
        self.cache[key] = score
        return score


def fixtures(e, n, seed):
    r = np.random.default_rng(seed)
    scores = []
    for i in range(n):
        c = r.uniform(-0.5, 0.5)
        width = r.uniform(0.1, 0.24)
        sign = [-1, 1, 0][i % 3]
        offset = r.uniform(0.09, 0.29)

        def image(x, width=width):
            d = np.where(abs(ANGLES - x) < width, 0.72, RANGE) + r.normal(
                0, 0.018, len(ANGLES)
            )
            d[r.random(len(d)) < 0.08] = np.nan
            return d

        score = e.direction(image(c), image(c + sign * offset))
        scores.append((sign, score))
    return np.asarray(scores)


if __name__ == "__main__":
    e = Eye()
    print("reference max absolute error", e.validate())
    print("pilot", fixtures(e, 10, 3712))
    print("ms", np.percentile(e.times, [50, 95, 100]))
