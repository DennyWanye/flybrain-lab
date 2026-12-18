import numpy as np

from .local_map import Navigator
from .room_sensor import ANGLES, RADIUS, Odometry, depth, generate
from .world import HOVER


def check():
    x = np.zeros(16)
    x[2] = 1
    assert (
        depth(
            x[:2],
            np.array([0.0]),
            np.array([[1.0, -0.3, 1.2, 0.3], [0.4, -0.1, 0.5, 0.1]]),
        )[0]
        == 0.4
    )
    assert np.isinf(
        depth(x[:2], np.array([0.0]), np.array([[-1.0, -0.3, -0.5, 0.3]]))[0]
    )
    assert np.allclose(np.rad2deg(ANGLES[[0, -1]]), [-50, 50])
    r = generate(4, True)
    assert r.image(x, 0)[1] is None
    near = x.copy()
    near[0] = r.goal[0] - 0.25
    near[1] = r.goal[1]
    assert r.image(near, 0)[1] is not None
    near[8] = np.pi
    assert r.image(near, 0)[1] is None
    r = generate(1, True)
    path = np.zeros((12, 16))
    path[:, 0] = r.boxes[4, 0] - RADIUS + 0.001
    path[:, 1] = r.boxes[4, 1] + 0.02
    assert (r.clearances(path, 0) < 0).all()
    path[:, 0] -= 0.002
    assert (r.clearances(path, 0) > 0).all()
    assert not np.array_equal(
        generate(3, True).motion[0], generate(3, True).motion[120]
    )
    zero = Odometry().update(
        np.zeros(3), 1.0, np.zeros(3), np.zeros(3), np.full(4, HOVER), np.ones(9) * 0.02
    )
    assert not np.array_equal(zero[:2], x[:2])
    for i in range(10):
        r = generate(i, True)
        assert np.array_equal(r.noise, generate(i, True).noise)
        sensor = r.image(x, 0)
        a = Navigator(None)
        b = Navigator(None)
        a.sense(x, sensor, 0)
        b.sense(x, sensor, 0)
        assert np.array_equal(a.next(x)[0], b.next(x)[0])
    print(
        "view, occlusion, contact, moving obstacle, measurement error and seed checks passed"
    )


if __name__ == "__main__":
    check()
