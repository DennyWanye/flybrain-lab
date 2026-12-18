"""Local offline assertions. The experiment requires the frozen release and kernel."""

import numpy as np

from .bridge import assets, t
from .predict import Predict, rotate
from .race import candidates, judge, scene, winner
from .world import anchors, check, execute, init, rollout


def main():
    check()
    # Error at any of the 240 samples invalidates a two-second hold.
    y = np.zeros((240, 16))
    y[:, 2] = 1
    y[:, 8] = -np.pi
    goal = np.array([0, 0, 1, np.pi])
    assert judge(y, goal)[-1].all()
    y[130, 4] = 0.11
    assert judge(y, goal)[-1].sum() == 239
    y[130, 4] = 0
    y[130, 2] = 0.29
    assert judge(y, goal)[2].sum() == 1
    rng = np.random.default_rng(82)
    r = rng.normal(size=(6, 7))
    theta = np.linspace(-3, 3, 6)
    np.testing.assert_allclose(rotate(rotate(r, theta), -theta), r)
    mask = np.array([1, 1, 1, 1, 1, 0, 0, 1, 1], bool)
    for m in "BCDF":
        ids = candidates(m, mask, list(range(9)), rng)
        assert len(set(ids)) == 3 and 0 in ids and mask[ids].all()
    with t.jit.optimized_execution(False):
        pred = Predict()
        pred.beta = dict(np.load(assets / "linear.npz"))
        assert (
            sum(v.abs().sum().item() for v in pred.models["C"].prober.parameters()) == 0
        )
        assert (
            sum(v.abs().sum().item() for v in pred.models["D"].prober.parameters()) > 0
        )
        # Independent fixture with a reachable target. Even perfect predictions
        # must prefer moving up to waiting, under the same phase cost.
        x = np.zeros(16)
        x[2] = 1
        x, h, a = init(x)
        goals = anchors(x, [0, 5, 6], x[[0, 1, 2, 8]])
        u = rollout(x, goals)
        true = np.array([execute(x, v[:10])[-1] for v in u])
        z = np.column_stack((true[:, :3] - x[:3], true[:, 3:6], true[:, 8]))
        assert winner(x, goals[1], z, "altitude") == 1
        for k in "BCD":
            z = pred.predict(k, h, a, u)
            assert np.isfinite(z).all() and winner(x, goals[1], z, "altitude") == 1
            other = u.copy()
            other[:, 10:] = rng.random((3, 5, 4)) * 6
            np.testing.assert_allclose(pred.predict(k, h, a, other), z)
    keys = [
        scene(i, trial)[-1] for trial, n in [(True, 10), (False, 300)] for i in range(n)
    ]
    assert len(set(keys)) == 310
    print(
        "Timing, eligibility, model intervention, target alignment, disjoint cases OK"
    )


if __name__ == "__main__":
    main()
