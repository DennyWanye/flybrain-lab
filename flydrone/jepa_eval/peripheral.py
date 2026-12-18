"""Exploratory paired experiment, same G, retain every central pixel and add side rays."""

import json
import sys
from contextlib import contextmanager

import numpy as np

from . import local_map, room_sensor
from .bridge import assets
from .reference import LinearOnly
from .rooms import simulate


@contextmanager
def side_pixels(room):
    # This isolated process only handles crossing cases. Keep noise and dropout
    # in the original 100 degree region identical. Do not widen marker detection.
    assert room.kind == 3
    old = room_sensor.ANGLES
    extra = np.deg2rad(np.linspace(51, 85, 35))
    rng = np.random.default_rng(room.key + 3500000)
    a = np.r_[-extra[::-1], old, extra]
    images, drops = room.images, room.drops

    def extend(data, fn):
        size = (len(data), len(extra))
        return np.column_stack([fn(size), data, fn(size)])

    try:
        room.images = extend(images, lambda size: rng.normal(0, 0.018, size))
        room.drops = extend(drops, lambda size: rng.random(size) < 0.08)
        room_sensor.ANGLES = local_map.ANGLES = a
        yield
    finally:
        room_sensor.ANGLES = local_map.ANGLES = old
        room.images, room.drops = images, drops


def compare(room):
    p = LinearOnly()
    x = np.zeros(16)
    central = room.image(x, 0)[0]
    with side_pixels(room):
        np.testing.assert_equal(room.image(x, 0)[0][35:-35], central)
        result = simulate(room, "G", 0, None, p)
    return result


if __name__ == "__main__":
    trial = sys.argv[1] == "smoke"
    out = assets / "rooms" / ("wide-dev" if trial else "wide")
    out.mkdir(exist_ok=True)
    for i in range(10 if trial else 60):
        r = room_sensor.generate(5 * i + 3, trial)
        row = compare(r)
        print(r.key, row["result"], flush=True)
        (out / f"{r.key}.json").write_text(
            json.dumps({"key": r.key, "row": row}, allow_nan=False)
        )
