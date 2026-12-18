"""Post-protocol engineering comparison, not a seventh confirmatory test."""

import json
import sys

import numpy as np

from .bridge import assets
from .predict import Predict
from .race import episode, scene


class LinearOnly:
    # Do not instantiate or evaluate a neural model in this reference.
    features = Predict.features

    def __init__(self):
        with np.load(assets / "linear.npz") as data:
            self.beta = {"B": data["B"]}

    def predict(self, mode, history, past, u):
        assert mode == "E"
        return Predict.predict(self, "B", history, past, u)


if __name__ == "__main__":
    trial = sys.argv[1] == "smoke"
    out = assets / ("reference-smoke" if trial else "reference")
    out.mkdir(exist_ok=True)
    pred = LinearOnly()
    for i in range(10 if trial else 300):
        case = scene(i, trial)
        row = episode(case, "E", 0, None, pred)
        row["mode"] = "G"
        (out / f"{i:03d}.json").write_text(
            json.dumps({"key": case[-1], "row": row}, allow_nan=False)
        )
    print(
        sum(
            json.loads(p.read_text())["row"]["reason"] == "ok"
            for p in out.glob("*.json")
        ),
        i + 1,
    )
