"""Simulation-only interface to the unchanged C2W neural code."""

import copy
import ctypes as ct
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch as t
from scipy.sparse import csr_matrix

from flydrone.tellosim.training.spatial_continuous import (
    SKILLS,
    SpatialPool,
    load_spatial,
)

root = Path(__file__).resolve().parents[2]
assets = Path(os.environ["R"])
lib = ct.CDLL(str(assets / "kernel.dylib"))
vp = ct.c_void_p
size = ct.c_size_t
lib.step.argtypes = [size] + [vp] * 7
lib.plans.argtypes = [vp, vp, size, vp]
lib.execute.argtypes = [vp, vp, size, ct.c_double, ct.c_double, vp]
for fn in [lib.step, lib.plans, lib.execute]:
    fn.restype = None
t.set_num_threads(1)
t.set_grad_enabled(False)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Fly:
    def __init__(self):
        manifest = json.loads(
            (
                root / "reports/github_release_20260928/ARTIFACT_MANIFEST.json"
            ).read_text()
        )["files"]
        pool = SpatialPool(root, 11, 1, device="cpu", initialize=False)
        self.pool = pool
        self.models = {}
        brain = pool.brain
        assert brain.graph_sha256 == manifest["data/male-v1.npz"]["sha256"]
        for seed in (11, 22, 33):
            path = root / f"runs/tellosim-sdk9/spatial-continuous-s{seed}/checkpoint.pt"
            assert sha(path) == manifest[str(path.relative_to(root))]["sha256"]
            saved = t.load(path, map_location="cpu", weights_only=False)
            assert saved["seed"] == seed
            pool.original_sources = saved["contract"]["initial_sources"]
            load_spatial(path, pool, root)
            self.models[seed] = copy.deepcopy(pool.models)
        n = brain.n
        self.state = np.zeros((3, n), np.float32)
        self.acc = np.zeros(n, np.float64)
        self.outputs = brain.readout_indices
        self.inputs = brain.input_indices
        assert (
            self.inputs.dtype == np.int64
            and self.inputs.shape == (544,)
            and self.inputs.max() < n
            and self.inputs.min() >= 0
        )
        W = brain.w
        c = csr_matrix(
            (
                W.values().numpy().astype("f"),
                W.col_indices().numpy(),
                W.crow_indices().numpy(),
            ),
            shape=(n, n),
        ).tocsc()
        c.sort_indices()
        assert (
            c.indptr.dtype == c.indices.dtype == np.int32 and c.data.dtype == np.float32
        )
        self.c = c
        self.reset(11)

    def reset(self, seed):
        self.pool.models = self.models[seed]
        self.phase = None
        self.state.fill(0)

    def observe(self, skill, ob):
        if self.phase != skill:
            self.phase = skill
            self.state.fill(0)
        z = np.ascontiguousarray(self.pool.encoders[skill](ob[None]), np.float32)
        assert z.shape == (1, 34)
        c = self.c
        lib.step(
            len(self.acc),
            *(
                x.ctypes.data
                for x in (
                    c.indptr,
                    c.indices,
                    c.data,
                    self.inputs,
                    z,
                    self.state,
                    self.acc,
                )
            ),
        )
        return self.pool.brain.normalizer(self.state[::2, self.outputs].reshape(1, -1))[
            0
        ]

    def rank(self, feat, mask):
        lane = self.pool.lanes[0]
        lane.skill = self.phase
        _, _, _, info = lane.decision(feat, mask, True)
        pr = np.array(info["probabilities"])
        assert np.isfinite(pr).all() and abs(pr.sum() - 1) < 1e-5
        return np.argsort(-pr, kind="stable"), pr

    def verify(self):
        b = self.pool.brain
        for seed, skill in zip((11, 22, 33), SKILLS):
            self.reset(seed)
            b.reset()
            for i in range(4):
                ob = np.random.default_rng(seed + i).random(26).astype("f")
                ref = b.advance(self.pool.encoders[skill](ob[None]))[0]
                t0 = time.perf_counter()
                f = self.observe(skill, ob)
                elapsed = time.perf_counter() - t0
                print(
                    seed,
                    i,
                    elapsed,
                    int(self.state[1].sum()),
                    abs(f - ref).max(),
                    flush=True,
                )
                np.testing.assert_array_equal(
                    self.state, np.vstack([x.numpy().T for x in (b.v, b.s, b.trace)])
                )
                np.testing.assert_array_equal(f, ref)
                for name in self.models:
                    self.pool.models = self.models[name]
                    np.testing.assert_array_equal(
                        self.rank(f, np.ones(9, bool))[1],
                        self.rank(ref, np.ones(9, bool))[1],
                    )
                self.pool.models = self.models[seed]


if __name__ == "__main__":
    Fly().verify()
