"""Frozen action prediction. Calibrate linear coefficients solely on development flights."""

import numpy as np
import torch as t

from .bridge import assets, sha
from .world import anchors, execute, init, rollout, state18, wrap


def rotate(values, angle, starts=(0, 3)):
    result = values.copy()
    c, s = np.cos(angle), np.sin(angle)
    for j in starts:
        result[:, j] = values[:, j] * c - values[:, j + 1] * s
        result[:, j + 1] = values[:, j] * s + values[:, j + 1] * c
    return result


class Predict:
    def __init__(self):
        assert (
            sha(assets / "stack.zip")
            == "5552d0da4216f10d5edf2267643ca898524dbe6dd6b8616dc9db6c44df038943"
        )
        assert (
            sha(assets / "jepa.zip")
            == "d3ca62d012b2cf20d6d95940399f9dbee4e8510431fef9cf3eaa31a8d957b561"
        )
        self.norm = t.load(assets / "jepa.zip", weights_only=True, map_location="cpu")[
            "normalizer"
        ]
        self.models = {}
        for k in "CD":
            m = t.jit.load(str(assets / "stack.zip"), map_location="cpu").eval()
            if k == "C":
                for v in m.prober.parameters():
                    v.zero_()
            self.models[k] = m
        self.beta = {}

    def features(self, k, s, a):
        x = s[:, -1]
        # A common heading-aligned basis for all regressions. The frozen export
        # still receives its original world-coordinate tensors.
        angle = -np.arctan2(x[:, 7], x[:, 6])
        xx = rotate(x, angle, (3, 6, 9, 12))
        base = np.column_stack(
            [
                np.ones(len(s)),
                xx[:, 3:],
                rotate(x[:, 3:6] - s[:, -2, 3:6], angle, (0,)),
                a[:, 9:20].reshape(len(s), -1),
            ]
        )
        if k == "B":
            return base
        st = t.as_tensor(s, dtype=t.float32)
        act = t.as_tensor(a, dtype=t.float32)

        def norm(v, key):
            return (v - self.norm[key + "_mean"]) / self.norm[key + "_std"]

        z = self.models[k](
            norm(st, "state"), norm(act, "action"), st[:, -1], act[:, 10:]
        )[:, 9].numpy()
        yh = wrap(np.arctan2(z[:, 7], z[:, 6]) - np.arctan2(x[:, 7], x[:, 6]))
        return np.column_stack(
            [base, rotate(np.column_stack([z[:, :3] - x[:, :3], z[:, 3:6], yh]), angle)]
        )

    def predict(self, k, history, past, u):
        k = "D" if k in "EF" else k
        s = np.repeat(np.array(history)[None], len(u), axis=0)
        a = np.concatenate([np.broadcast_to(past, (len(u), 10, 4)), u], 1)
        return rotate(
            np.einsum("ij,jk->ik", self.features(k, s, a), self.beta[k]),
            np.arctan2(s[:, -1, 7], s[:, -1, 6]),
        )

    def calibrate(self):
        states = []
        actions = []
        targets = []
        for seed in range(200):
            rng = np.random.default_rng(890000 + seed)
            x = np.zeros(16)
            x[2] = rng.uniform(0.8, 1.2)
            x[8] = rng.uniform(-np.pi, np.pi)
            x, h, past = init(x)
            mass = rng.uniform(1.285, 1.315)
            for step in range(12):
                g = anchors(x, [rng.integers(9)], x[[0, 1, 2, 8]])
                u = rollout(x, g, past[-1] if seed % 4 == 3 else None)[0]
                path = execute(x, u[:10], mass=mass)
                y = path[-1]
                states.append(h)
                actions.append(np.vstack([past, u]))
                targets.append([*(y[:3] - x[:3]), *y[3:6], wrap(y[8] - x[8])])
                advance = int(rng.choice([2, 4, 8, 10]))
                h = (h + [state18(r) for r in path[5 : 6 * advance : 6]])[-10:]
                past = (past + list(u[:advance]))[-10:]
                x = path[advance * 6 - 1]
        s, a, y = map(np.array, (states, actions, targets))
        y = rotate(y, -np.arctan2(s[:, -1, 7], s[:, -1, 6]))
        print("calibration", s.shape, a.shape, a.min(), a.max(), flush=True)
        for k in "BCD":
            X = np.vstack(
                [
                    self.features(k, s[i : i + 200], a[i : i + 200])
                    for i in range(0, len(s), 200)
                ]
            )
            penalty = 1e-4 * np.eye(X.shape[1])
            penalty[0, 0] = 0
            self.beta[k] = np.linalg.solve(
                np.einsum("ki,kj->ij", X, X) + penalty, np.einsum("ki,kj->ij", X, y)
            )
            assert np.isfinite(self.beta[k]).all()
        np.savez(assets / "linear.npz", **self.beta)


if __name__ == "__main__":
    with t.jit.optimized_execution(False):
        p = Predict()
        p.calibrate()
