import argparse
import json
import os
import time

from .bridge import Fly, assets, np, t
from .predict import Predict
from .race import race
from .world import check


def main():
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("smoke", "full"))
    a.add_argument("output")
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--stride", type=int, default=1)
    args = a.parse_args()
    start = time.monotonic()
    trial = args.stage == "smoke"
    out = assets / args.output
    out.mkdir(exist_ok=True)
    fly = Fly()
    predictor = Predict()
    predictor.beta = dict(np.load(assets / "linear.npz"))
    check()
    with t.jit.optimized_execution(False):
        for k in "CD":
            predictor.features(k, np.zeros((3, 10, 18), "f"), np.ones((3, 25, 4), "f"))
        print("ready", time.monotonic() - start, flush=True)
        for i in range(args.start, 10 if trial else 300, args.stride):
            file = out / f"{i:03d}.json"
            if file.exists():
                continue
            before = time.monotonic()
            r = race(i, trial, fly, predictor)
            assert len(r["rows"]) == 16
            assert all(row["times"] and row["trajectory"] for row in r["rows"])
            temp = file.with_suffix(".tmp")
            temp.write_text(json.dumps(r, separators=(",", ":"), allow_nan=False))
            os.replace(temp, file)
            print(
                i,
                round(time.monotonic() - before, 3),
                [q["reason"] for q in r["rows"]],
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
