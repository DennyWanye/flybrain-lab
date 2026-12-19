"""Independent 120 Hz action-replay auditor & post-hoc blind-spot collision analyzer for Round 7.

Replays every episode strictly from discrete actions and causal sensor observations on FovRoom
(100 / 180 / 270 deg), verifying <1e-7 position & yaw reconstruction error across all 120 Hz frames,
exact marker discovery tick, exact 240-frame steady-state mask, clearance, speed peak, and termination."""

import numpy as np

from .r5_audit import fuse_marker_obs
from .room_sensor import RANGE, TICKS, Odometry, depth
from .world import HOVER, anchors, execute, rollout, wrap


def audit_r7(r, row):
    """Independent 120 Hz physics reconstruction auditor (<1e-7 error)."""
    if "fov_deg" in row:
        assert int(row["fov_deg"]) == int(getattr(r, "fov_deg", 100))

    o = Odometry()
    x = np.zeros(16)
    x[2] = 1.0
    x[12:] = HOVER

    def measured(s, m, idx):
        return o.update(s[3:6], s[2], s[6:9], s[9:12], m, r.noise[idx])

    for j in range(10):
        u = np.full(4, HOVER)
        x = execute(x, u[None], mass=r.mass)[-1]
        y = measured(x, u, j)

    events = {d[0]: d for d in row["decisions"]}
    assert len(events) == len(row["latency"]) > 0
    assert all(cmd in ids for _, cmd, ids, *_ in events.values())
    hidden_marker = r.kind in (4, 5)
    has_motion = r.kind in (3, 5) and len(r.motion) > 0
    goal = None if hidden_marker else r.goal[:2].copy()
    anchor = np.array([0.0, 0.0, 1.0, 0.0])
    target_frame = None
    blocks = []
    busy = False
    cmd = age = 0
    withheld = set(row.get("hidden", []))
    use_fusion = bool(row.get("marker_fusion", False))

    for k, log in enumerate(row["trace"]):
        if hidden_marker and k % 2 == 0 and k not in withheld:
            _, m = r.image(x, k)
            if m is not None:
                if goal is None:
                    target_frame = k
                    goal = fuse_marker_obs(None, y, m)
                elif use_fusion:
                    goal = fuse_marker_obs(goal, y, m)
        if k in events:
            if busy:
                assert cmd != 0 and events[k][1] == 0 and events[k][2] == [0]
                anchor = y[[0, 1, 2, 8]].copy()
            cmd = events[k][1]
            age = 0
            anchor = anchors(y, [cmd], anchor)[0]
            if (
                cmd in (1, 2, 3, 4)
                and goal is not None
                and np.linalg.norm(goal - y[:2]) < 0.32
            ):
                unit = (anchor[:2] - y[:2]) / 0.2
                step = (goal - y[:2]) @ unit
                if 0 < step < 0.2:
                    anchor[:2] = y[:2] + max(0.04, step) * unit
        assert cmd == log[7]
        controls = rollout(y, anchor[None])[0, :2]
        path = execute(x, controls, mass=r.mass)
        measured(path[5], controls[0], 10 + 2 * k)
        x = path[-1]
        y = measured(x, controls[1], 11 + 2 * k)
        age += 1
        reached = (
            np.linalg.norm(y[:3] - anchor[:3]) < 0.021
            and abs(wrap(y[8] - anchor[3])) < 0.045
            and np.linalg.norm(y[3:6]) < 0.065
        )
        busy = age < 5 if cmd == 0 else (not reached and age < 15)
        assert abs(wrap(x[8] - log[4])) < 1e-7
        assert np.max(np.abs(x[:3] - log[1:4])) < 1.0e-7, (
            r.key,
            row.get("group", row["mode"]),
            row["seed"],
            k,
            log[1:4],
            x[:3],
            events.get(k),
        )
        blocks.append(path)

    assert target_frame == row["marker"]
    state = np.vstack(blocks)
    valid = (
        (np.linalg.norm(state[:, :3] - r.goal[:3], axis=1) <= 0.1)
        & (np.linalg.norm(state[:, 3:6], axis=1) <= 0.1)
        & (abs(wrap(state[:, 8] - r.goal[3])) <= np.pi / 18)
    )
    if hidden_marker:
        valid[: 12 * target_frame if target_frame is not None else len(state)] = False
    recorded = (
        np.unpackbits(
            np.array(row["stable"], dtype="<u2").view("u1"), bitorder="little"
        )
        .reshape(-1, 16)[:, :12]
        .reshape(-1)
    )
    assert np.array_equal(valid, recorded)

    a = state[:, :2]
    clearance = np.full(len(state), 1.0e6)

    def reduce(box):
        dx = np.maximum(0.0, np.maximum(box[..., 0] - a[:, 0], a[:, 0] - box[..., 2]))
        dy = np.maximum(0.0, np.maximum(box[..., 1] - a[:, 1], a[:, 1] - box[..., 3]))
        np.minimum(clearance, np.hypot(dx, dy) - 0.1, out=clearance)

    for box in r.boxes:
        reduce(box)
    if has_motion:
        reduce(r.motion[1 : len(state) + 1])

    speed = np.linalg.norm(state[:, 3:6], axis=1)
    danger = (clearance <= 0) | (speed > 1) | (state[:, 2] < 0.3) | (state[:, 2] > 2.0)
    first = int(np.argmax(danger)) if danger.any() else TICKS * 12
    n = valid.tobytes().find(bytes([1]) * 240)
    reached = n + 239 if n >= 0 else TICKS * 12
    last = min(reached, first, TICKS * 12 - 1)
    reason = "timeout"
    if reached <= last:
        reason = "ok"
    if first <= last:
        reason = "collision" if clearance[first] <= 0 else "limit"
    assert (
        row["result"] == reason
        and row["frames"] == last + 1
        and abs(row["seconds"] - (last + 1) / 120) < 1.0e-8
    )
    np.testing.assert_allclose(row["terminal_xyz"], state[last, :3], atol=1e-7)
    assert abs(row["clearance"] - clearance[: last + 1].min()) < 1e-7
    assert abs(row["peak"] - speed[: last + 1].max()) < 1e-7
    return [
        reason,
        last + 1,
        float(clearance[: last + 1].min()),
        float(speed[: last + 1].max()),
        *[float(v) for v in state[last, :3]],
    ]


def classify_collision_r7(r, row):
    """Post-hoc diagnostic classifier for collision episodes (read-only after simulation).
    Returns dict with:
      - cause: 'none' | 'static' | 'dyn_fov' | 'dyn_blind'
        Primary definition (consistent with Round 6 Section 5):
        at 4 trace steps (~0.3-0.4s) prior to collision, check whether moving obstacle center
        azimuth exceeds +-fov_half (or is occluded by static box).
      - ray_blind_08s: bool cross-check (whether mover received <3 depth rays in the 0.8s prior to collision).
    """
    if row["result"] != "collision":
        return {"cause": "none", "ray_blind_08s": False}

    tr = row["trace"]
    last_xy = np.array(row["terminal_xyz"][:2], dtype=float)
    last_frame = int(row["frames"])

    def box_clear(xy, box):
        dx = max(0.0, max(box[0] - xy[0], xy[0] - box[2]))
        dy = max(0.0, max(box[1] - xy[1], xy[1] - box[3]))
        return float(np.hypot(dx, dy) - 0.10)

    c_stat = min(box_clear(last_xy, b) for b in r.boxes)
    has_motion = r.kind in (3, 5) and len(r.motion) > 0
    if not has_motion:
        return {"cause": "static", "ray_blind_08s": False}

    m_idx = min(last_frame, len(r.motion) - 1)
    c_dyn = box_clear(last_xy, r.motion[m_idx])
    if c_stat <= c_dyn:
        return {"cause": "static", "ray_blind_08s": False}

    # Dynamic collision: check pre-collision azimuth (~0.3-0.4s before collision, consistent with R6)
    ref_i = max(0, len(tr) - 5)
    k_ref = int(tr[ref_i][0])
    p_ref = np.array([tr[ref_i][1], tr[ref_i][2]], dtype=float)
    yaw_ref = float(tr[ref_i][4])
    mb_ref = r.motion[min(k_ref * 12, len(r.motion) - 1)]
    mc_ref = np.array([(mb_ref[0] + mb_ref[2]) * 0.5, (mb_ref[1] + mb_ref[3]) * 0.5])
    delta = mc_ref - p_ref
    dist = float(np.linalg.norm(delta))
    az = abs(wrap(float(np.arctan2(delta[1], delta[0])) - yaw_ref))
    fov_half = float(getattr(r, "fov_half", np.deg2rad(50.0)))
    in_fov = (dist < RANGE) and (az <= fov_half)
    if in_fov:
        # Also verify line-of-sight isn't blocked by a static barrier
        d_stat = float(depth(p_ref, np.array([float(np.arctan2(delta[1], delta[0]))]), r.boxes)[0])
        if d_stat < dist - 0.08:
            in_fov = False

    # Cross-check: count rays hitting the dynamic box in the 0.8s window before collision
    angles = getattr(r, "angles", None)
    hit_rays = 0
    if angles is not None:
        k_end = int(tr[-1][0])
        for step in tr[max(0, len(tr) - 9) :]:
            ks = int(step[0])
            if ks % 2 != 0 or k_end - ks > 8:
                continue
            ps = np.array([step[1], step[2]], dtype=float)
            ys = float(step[4])
            d_s = depth(ps, angles + ys, r.boxes)
            d_m = depth(ps, angles + ys, r.motion[ks * 12 : ks * 12 + 1])
            hit_rays += int(np.sum((d_m < RANGE) & (d_m < d_s - 0.02)))

    return {
        "cause": "dyn_fov" if in_fov else "dyn_blind",
        "ray_blind_08s": hit_rays < 3,
    }
