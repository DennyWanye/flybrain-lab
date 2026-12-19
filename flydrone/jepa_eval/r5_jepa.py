"""Round 5 JEPA diagnostic predictors & high-nonlinearity stress test (E3-a & E3-b).
Zero neural network training; frozen skyjepa-20k weights only."""

import numpy as np
import torch as t

from .bridge import assets, sha
from .predict import Predict, rotate
from .race import candidates, inputs, judge, winner
from .world import anchors, execute, init, rollout, state18, wrap


class LatentJEPA:
    """Bypass skyjepa-20k's OOD residual prober and read out its raw 16D GRU latent directly
    via closed-form ridge regression calibrated ONLY on the independent development flights."""

    def __init__(self, pred: Predict, beta_lat=None):
        self.pred = pred
        self.model = pred.models["D"]
        self.norm = pred.norm
        self.beta_lat = beta_lat

    def _latent_features(self, s, a):
        base = self.pred.features("B", s, a)
        st = t.as_tensor(s, dtype=t.float32)
        act = t.as_tensor(a, dtype=t.float32)

        def nrm(v, key):
            return (v - self.norm[key + "_mean"]) / self.norm[key + "_std"]

        jepa = self.model.jepa
        s0 = jepa.state_enc(nrm(st, "state"))[:, -1]
        z_seq = jepa.action_enc(nrm(act, "action"))[:, -15:]
        hx = t.zeros((len(s), 24), dtype=t.float32)
        cur = s0
        for step in range(10):
            hx = jepa.predictor.cell(t.cat([cur, z_seq[:, step]], dim=-1), hx)
            cur = jepa.predictor.readout(hx)
        lat = cur.numpy()
        return np.column_stack([base, lat])

    def calibrate(self, save_path):
        states, actions, targets = [], [], []
        for seed in range(200):
            rng = np.random.default_rng(890000 + seed)
            x = np.zeros(16)
            x[2] = rng.uniform(0.8, 1.2)
            x[8] = rng.uniform(-np.pi, np.pi)
            x, h, past = init(x)
            mass = rng.uniform(1.285, 1.315)
            for _ in range(12):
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
        X = np.vstack(
            [self._latent_features(s[i : i + 200], a[i : i + 200]) for i in range(0, len(s), 200)]
        )
        penalty = 1e-3 * np.eye(X.shape[1])
        penalty[0, 0] = 0.0
        self.beta_lat = np.linalg.solve(
            np.einsum("ki,kj->ij", X, X) + penalty, np.einsum("ki,kj->ij", X, y)
        )
        assert np.isfinite(self.beta_lat).all()
        np.savez(save_path, L=self.beta_lat)
        return self.beta_lat

    def predict(self, mode, history, past, u):
        s = np.repeat(np.array(history)[None], len(u), axis=0)
        a = np.concatenate([np.broadcast_to(past, (len(u), 10, 4)), u], 1)
        return rotate(
            np.einsum("ij,jk->ik", self._latent_features(s, a), self.beta_lat),
            np.arctan2(s[:, -1, 7], s[:, -1, 6]),
        )


class OracleEgo:
    """0.000mm nominal rigid-body ego-dynamics oracle (knows nominal mass=1.3kg physics,
    ZERO knowledge of true mass perturbation, wind, walls, or obstacles).
    Measures the strict upper bound achievable by ANY ego-only dynamics model."""

    def predict(self, mode, history, past, u):
        s_last = history[-1]
        # Reconstruct 16D state from measured 18D state + last motor forces
        x = np.zeros(16)
        x[:6] = s_last[:6]
        # Extract roll, pitch, yaw from rotation matrix columns in state18
        R00, R10, R20 = s_last[6], s_last[7], s_last[8]
        R21, R22 = s_last[11], s_last[14]
        x[6] = np.arctan2(R21, R22)
        x[7] = np.arcsin(np.clip(-R20, -1.0, 1.0))
        x[8] = np.arctan2(R10, R00)
        x[9:12] = s_last[15:18]
        x[12:16] = past[-1]
        out = np.empty((len(u), 7), dtype=np.float64)
        for j in range(len(u)):
            p = execute(x, u[j, :10], wind=0.0, mass=1.3)[-1]
            out[j, :3] = p[:3] - x[:3]
            out[j, 3:6] = p[3:6]
            out[j, 6] = wrap(p[8] - x[8])
        return out


def simulate_agile_episode(case, pred_name, predictor, fly=None, seed=11):
    """E3-b high-nonlinearity / disturbance stress test (open-air agile steps, mass mismatch, strong wind)."""
    start, goal, kind, mass, wind, noise, key = case
    rng = np.random.default_rng(key * 100 + seed)
    x, h, past = init(start.copy())
    goal = goal.copy()
    goal[:3] += x[:3] - start[:3]
    if fly is not None:
        fly.reset(seed)
    hold = x[[0, 1, 2, 8]].copy()
    last = None
    duration = 0.0
    active = False
    locked = None
    steady = 0
    reason = "timeout"
    pred_errors = []

    for k in range(180):
        y = x.copy()
        y[:6] += noise[k]
        if abs(y[2] - goal[2]) > 0.095:
            phase = "altitude"
        elif np.linalg.norm(y[:2] - goal[:2]) > 0.095:
            phase = "navigation"
        else:
            phase = "heading"
        if active:
            phase = locked
        v, mask = inputs(y, goal, phase, k, last, duration, 0)
        if fly is not None:
            feat = fly.observe(phase, v)
        h[-1] = state18(y)
        if not active:
            locked = phase
            ranking = None
            if fly is not None:
                ranking, _ = fly.rank(feat, mask)
                ids = sorted(candidates("D", mask, ranking, rng))
            else:
                ids = sorted(candidates("E", mask, None, rng))
            # Larger agile step (0.35m instead of 0.20m) when far from goal to test nonlinear regime!
            gs = anchors(y, ids, hold)
            if phase == "navigation" and np.linalg.norm(y[:2] - goal[:2]) > 0.40:
                for idx_r, j_id in enumerate(ids):
                    if j_id in (1, 2, 3, 4):
                        gs[idx_r, :2] = y[:2] + (gs[idx_r, :2] - y[:2]) * 1.75
            plans = rollout(y, gs)
            p_mode = "B" if pred_name == "B_lin" else "D"
            z = predictor.predict(p_mode, h, past, plans)
            pick = winner(y, goal, z, phase)
            # Measure true 0.5s open-loop prediction error on chosen plan (for diagnostics only)
            eff = wind if (kind == 1 and 15 <= k < 35) else 0.0
            true_10 = execute(x, plans[pick, :10], eff, mass)[-1]
            pred_errors.append(
                float(np.linalg.norm((y[:3] + z[pick, :3]) - true_10[:3]))
            )
            cmd = ids[pick]
            u = plans[pick]
            hold = gs[pick]
            active = True
            age = 0
        else:
            u = rollout(y, hold[None])[0]

        eff = wind if (kind == 1 and 15 <= k < 35) else 0.0
        path = execute(x, u[:2], eff, mass)
        if not np.isfinite(path).all():
            reason = "numeric"
            break
        x = path[-1]
        prev = path[5]
        h = h[2:] + [state18(prev), None]
        past = (past + list(u[:2]))[-10:]
        age += 1
        reached = (
            np.linalg.norm(x[:3] - hold[:3]) < 0.025
            and abs(wrap(x[8] - hold[3])) < 0.05
            and np.linalg.norm(x[3:6]) < 0.075
        )
        if age >= 5 if cmd == 0 else reached or age >= 15:
            last = cmd
            duration = age / 10
            active = False
        speed, _, out, good = judge(path, goal)
        if out.any():
            reason = "bound"
            break
        if speed.max() > 1.8:
            reason = "speed"
            break
        for j, ok in enumerate(good):
            steady = steady + 1 if ok else 0
            if steady >= 240:
                reason = "ok"
                break
        if reason == "ok":
            break

    return {
        "key": int(key),
        "kind": int(kind),
        "pred": pred_name,
        "seed": int(seed),
        "result": reason,
        "seconds": float((k * 12 + j + 1) / 120 if reason == "ok" else 18.0),
        "pos_mae_mm": float(np.mean(pred_errors) * 1000.0) if pred_errors else 0.0,
    }
