"""Virtual motor model, no transport. Internal state uses metres and radians."""

from math import cos, pi, sin

import numpy as np

from .bridge import lib

HOVER = 1.3 * 9.81 / 4
DIR = np.array(
    [
        [0, 0, 0, 0],
        [0.2, 0, 0, 0],
        [-0.2, 0, 0, 0],
        [0, 0.2, 0, 0],
        [0, -0.2, 0, 0],
        [0, 0, 0.2, 0],
        [0, 0, -0.2, 0],
        [0, 0, 0, -pi / 6],
        [0, 0, 0, pi / 6],
    ]
)


def wrap(x):
    return (x + pi) % (2 * pi) - pi


def anchors(x, ids, hold):
    g = DIR[ids].copy()
    c, s = cos(x[8]), sin(x[8])
    g[:, :2] = g[:, :2] @ np.array([[c, s], [-s, c]])
    g += x[[0, 1, 2, 8]]
    for r, j in enumerate(ids):
        if j not in (1, 2, 3, 4):
            g[r, :2] = hold[:2]
        if j not in (5, 6):
            g[r, 2] = hold[2]
        if j not in (0, 7, 8):
            g[r, 3] = hold[3]
    return g


def rollout(x, g, queue=None):
    x = np.ascontiguousarray(x, dtype="d")
    g = np.ascontiguousarray(g, dtype="d")
    assert x.shape == (16,) and g.ndim == 2 and g.shape[1] == 4
    if queue is not None:
        x = execute(x, queue[None])[-1]
    u = np.empty((len(g), 15, 4), "d")
    lib.plans(x.ctypes.data, g.ctypes.data, len(g), u.ctypes.data)
    if queue is not None:
        u[:, 1:] = u[:, :-1].copy()
        u[:, 0] = queue
    return u


def execute(x, u, wind=0.0, mass=1.3):
    x = np.ascontiguousarray(x, dtype="d")
    u = np.ascontiguousarray(u, dtype="d")
    assert x.shape == (16,) and u.ndim == 2 and u.shape[1] == 4 and len(u)
    y = np.empty((len(u) * 6, 16), "d")
    lib.execute(x.ctypes.data, u.ctypes.data, len(u), wind, mass, y.ctypes.data)
    return y


def state18(x):
    sr, sp, sy = np.sin(x[6:9])
    cr, cp, cy = np.cos(x[6:9])
    return np.array(
        [
            *x[:6],
            cy * cp,
            sy * cp,
            -sp,
            cy * sp * sr - sy * cr,
            sy * sp * sr + cy * cr,
            cp * sr,
            cy * sp * cr + sy * sr,
            sy * sp * cr - cy * sr,
            cp * cr,
            *x[9:12],
        ],
        np.float32,
    )


def init(x):
    # Drive the virtual vehicle for half a second before scoring.
    u = np.full((10, 4), HOVER)
    x[12:] = HOVER
    states = execute(x, u)[5::6]
    return states[-1].copy(), [state18(y) for y in states], list(u)


def check():
    for i in range(10):
        x = np.zeros(16)
        x[2] = 1
        x[8] = i * 0.27
        x, _h, _a = init(x)
        g = anchors(x, list(range(9)), x[[0, 1, 2, 8]])
        u = rollout(x, g)
        assert u.min() >= 0 and u.max() <= 12.753
        for j, plan in enumerate(u):
            path = execute(x, plan)
            goal = g[j] - g[0]
            disp = path[-1, [0, 1, 2, 8]] - g[0]
            disp[3] = wrap(disp[3])
            assert disp @ goal > 0 if j else np.linalg.norm(disp) < 1e-7
            np.testing.assert_array_equal(path, execute(x, plan))
            np.testing.assert_array_equal(path[:12], execute(x, plan[:2]))
        lag = rollout(x, g, u[1, 0])
        np.testing.assert_array_equal(lag[:, 0], np.broadcast_to(u[1, 0], (9, 4)))
        assert np.array_equal(u, rollout(x, g))
    print("10 origins, 90 branches including yaw and hover, 10 queue checks passed")


if __name__ == "__main__":
    check()
