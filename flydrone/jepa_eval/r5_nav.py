"""Round 5 navigators:
1. E1 CrossDecompNav: 4-factor orthogonal counterfactuals for crossing (phase vs fwd vision vs yaw vs new lateral pixels)
2. E2 SearchNav5: incremental mechanism ablation (M1 marker fusion, M2 anti-freeze/static-guard, M3 persistent log-odds map, frontier)
3. E3-c WMNav: scene-aware multi-step predictive rollout world model (online dynamic tracker + 2.0s joint ego/obstacle rollout)
All navigators use strictly causal online observations (zero simulator geometry/truth leakage)."""

from collections import deque
from heapq import heappop, heappush
from math import cos, pi, sin

import numpy as np
from scipy.ndimage import distance_transform_edt

from .local_map import Navigator, waypoint
from .look import Look
from .r5_audit import fuse_marker_obs
from .room_sensor import ANGLES
from .world import wrap


# =====================================================================
# E1: Crossing 4-Factor Decomposition Navigators
# =====================================================================
class CrossDecompNav(Look):
    """Clean counterfactual arms built directly on Round 4 Look for crossing (kind=3).
    Arms:
      - G0:      no turn, no delay (exact Round 4 G0)
      - H_blind: pure 1.5s hover delay (3x cmd=0) at Look trigger, blind during hover
      - H_see:   pure 1.5s hover delay (3x cmd=0) at Look trigger, forward scans kept
      - GX:      same-side yaw turn, full frame blackout (exact Round 4 GX)
      - G_fwd:   same-side yaw turn, ONLY rays outside original +-50deg forward cone masked
      - GT:      same-side yaw turn, all rays kept (exact Round 4 GT)
      - RX:      reverse-side yaw turn, full frame blackout (exact Round 4 RX)
      - R_fwd:   reverse-side yaw turn, ONLY rays outside original +-50deg forward cone masked
      - RT:      reverse-side yaw turn, all rays kept (exact Round 4 RT)
    """

    def __init__(self, target, arm):
        base_ver = {
            "G0": "0",
            "H_blind": "X",
            "H_see": "T",
            "GX": "X",
            "G_fwd": "T",
            "GT": "T",
            "RX": "X",
            "R_fwd": "T",
            "RT": "T",
        }[arm]
        super().__init__(target, base_ver)
        self.arm = arm
        self.ref_yaw = None
        self.lateral_masked_rays = 0

    def before(self, y, k, active):
        self.k = k
        if self.arm == "G0":
            return
        needed = 3 if self.arm in ("H_blind", "H_see") else 2
        if len(self.turns) == needed and not active and self.end is None:
            self.end = k
        if self.end is None and self.turns:
            self.paused = False

    def observe(self, y, img, k):
        turning = bool(self.turns) and self.end is None
        if turning and self.arm in ("H_blind", "GX", "RX"):
            self.hidden.append(k)
            self.scans.append(np.empty((0, 2)))
            self.track.clear()
            self.paused = False
            return
        if turning and self.arm in ("G_fwd", "R_fwd"):
            # Keep ALL rays inside the original forward +-50deg cone; mask ONLY newly uncovered lateral rays!
            d, marker = img
            d_masked = d.copy()
            rel_world = wrap(ANGLES + y[8] - self.ref_yaw)
            new_lateral = np.abs(rel_world) > ANGLES[-1]
            self.lateral_masked_rays += int(new_lateral.sum())
            d_masked[new_lateral] = np.nan
            super(Look, self).sense(y, (d_masked, marker), k)
            self.paused = False
            return
        # Normal observation (G0, H_see, GT, RT, or pre/post maneuver)
        super(Look, self).sense(y, img, k)
        if turning:
            self.paused = False
        if not self.turns:
            d = img[0]
            visible = np.flatnonzero((d < 1.15) & (np.abs(ANGLES) > 0.27))
            if len(visible) > 1:
                self.side = 1 if np.median(ANGLES[visible]) >= 0 else -1

    def force(self, y, k):
        self.peek = None
        if self.arm == "G0" or self.end is not None or self.paused:
            return None
        if self.arm in ("H_blind", "H_see"):
            if not self.turns:
                if y[0] < 0.12 and k < 16:
                    return None
                self.ref_yaw = float(y[8])
                self.peek = 0
            elif len(self.turns) < 3:
                self.peek = 0
            if self.peek is not None:
                self.turns.append([k, self.peek])
            return self.peek
        # Yaw-turn arms (GX, G_fwd, GT, RX, R_fwd, RT)
        if not self.turns:
            if y[0] < 0.12 and k < 16:
                return None
            self.ref_yaw = float(y[8])
            side = self.side or 1
            if self.arm in ("RX", "R_fwd", "RT"):
                side = -side
            self.peek = 8 if side > 0 else 7
        elif len(self.turns) == 1:
            self.peek = 15 - self.turns[0][1]
        if self.peek is not None:
            self.turns.append([k, self.peek])
        return self.peek

    def next(self, y):
        if self.peek is not None:
            if self.peek == 0:
                return np.array([*y[:2], 1.0, y[8]]), "navigation"
            return np.array(
                [*y[:2], 1.0, wrap(y[8] + (0.524 if self.peek == 8 else -0.524))]
            ), "heading"
        return super(Look, self).next(y)


# =====================================================================
# E2: Search Post-Discovery Navigation Mechanisms (M1, M2, M3, Nav5)
# =====================================================================
def waypoint_r5(p, target, points, log_odds=None, antifreeze=False):
    """Unified A* planner with optional anti-freeze (M2) and persistent log-odds penalty (M3)."""
    shift = np.array([10, 16])
    shape = (36, 33)
    grid = np.ones(shape, bool)
    if len(points):
        ij = np.rint(points * 10).astype(int) + shift
        ij = ij[((ij >= 0) & (ij < shape)).all(1)]
        grid[ij[:, 0], ij[:, 1]] = False
    d = distance_transform_edt(grid)
    root = tuple(np.clip(np.rint(p * 10).astype(int) + shift, 0, np.subtract(shape, 1)))
    end = tuple(
        np.clip(np.rint(target * 10).astype(int) + shift, 0, np.subtract(shape, 1))
    )
    if root == end:
        return target.copy()

    # Optional unknown-cell cost from persistent log-odds map (shift [10, 20], shape (42, 41))
    # Penalize flying blindly into never-observed cells (especially behind current x, where no rear sensor exists)
    unknown_pen = None
    if log_odds is not None:
        sub = log_odds[:36, 4:37]
        unk = (sub == 0.0).astype(np.float32)
        unknown_pen = unk * 1.4
        # Extra penalty for blind backing into never-seen space behind current drone x
        cur_i = max(0, min(35, root[0]))
        unknown_pen[:cur_i, :] *= 2.5

    def solve(min_clearance, repel_weight):
        q = [(0.0, 0.0, root)]
        parent = {root: None}
        seen = {root: 0.0}
        while q:
            _, cost, node = heappop(q)
            if node == end:
                return parent
            if cost > seen[node]:
                continue
            for dx, dy in ((1, 0), (0, 1), (0, -1), (-1, 0)):
                v = (node[0] + dx, node[1] + dy)
                if not (0 <= v[0] < 36 and 0 <= v[1] < 33):
                    continue
                if v != end and d[v] < min_clearance:
                    continue
                step_c = 1.0 + max(0.0, 3.2 - d[v]) * repel_weight
                if unknown_pen is not None:
                    step_c += float(unknown_pen[v])
                z = cost + step_c
                if z >= seen.get(v, 1e9):
                    continue
                parent[v] = node
                seen[v] = z
                heappush(q, (z + abs(v[0] - end[0]) + abs(v[1] - end[1]), z, v))
        return parent

    if not antifreeze:
        parent = solve(1.9, 0.65)
    else:
        # M2: Primary margin 1.8 (18 cm); fallback to 1.5 (15 cm > 10 cm body radius + odom margin) instead of freezing!
        parent = solve(1.8, 0.85)
        if end not in parent:
            parent = solve(1.5, 1.40)

    if end not in parent:
        if antifreeze and len(points):
            # Step away from closest obstacle if trapped inside clearance band
            rel = p - points
            dists = np.linalg.norm(rel, axis=1)
            idx = int(np.argmin(dists))
            if dists[idx] < 0.22 and dists[idx] > 1e-6:
                away = rel[idx] / dists[idx]
                return p + away * 0.20
        return p.copy()

    path = []
    node = end
    while node != root:
        path.append(node)
        node = parent[node]
    path.reverse()

    for n in range(min(len(path), 5), 0, -1):
        w = (np.asarray(path[n - 1]) - shift) * 0.1 if n != len(path) else target
        if not len(points):
            return w.copy()
        delta = w - p
        tt = np.clip(
            np.sum((points - p) * delta, axis=1) / (delta @ delta + 1.0e-12), 0.0, 1.0
        )
        min_sq = float(np.min(np.sum((points - p - tt[:, None] * delta) ** 2, axis=1)))
        thresh = (0.145 if n > 1 else 0.130) if antifreeze else 0.157
        if min_sq > thresh**2:
            return w.copy()
    if antifreeze:
        # Take immediate next A* waypoint if clear of physical collision (>11.8cm)
        w = (np.asarray(path[0]) - shift) * 0.1 if len(path) > 1 else target
        if not len(points):
            return w.copy()
        delta = w - p
        tt = np.clip(
            np.sum((points - p) * delta, axis=1) / (delta @ delta + 1.0e-12), 0.0, 1.0
        )
        if float(np.min(np.sum((points - p - tt[:, None] * delta) ** 2, axis=1))) > 0.118**2:
            return w.copy()
    return p.copy()


class SearchNav5(Navigator):
    """Modular Search & General Navigator with orthogonal flags:
      - m1_fusion:     continuous closed-loop marker re-localization (eliminates odom-drift miss)
      - m2_antifreeze: unified clearance + anti-freeze fallback + isolated-cluster static pause guard
      - m3_persist:    log-odds persistent occupancy grid with ray-casting free-space clearing
      - frontier:      lightweight frontier exploration while target is unknown (aborts immediately on discovery)
    """

    def __init__(
        self,
        target,
        m1_fusion=False,
        m2_antifreeze=False,
        m3_persist=False,
        frontier=False,
    ):
        super().__init__(target)
        self.use_marker_fusion = m1_fusion
        self.m2 = m2_antifreeze
        self.m3 = m3_persist
        self.use_frontier = frontier
        # Log-odds map: (42, 41) at 10cm, shift [10, 20] -> x in [-1.0, 3.1], y in [-2.0, 2.0]
        self.log_odds = np.zeros((42, 41), np.float32)
        self.recent_scans = deque(maxlen=16)
        self.vantages = []
        self.dest = None
        self.k = 0
        self.marker_updates = 0
        self.false_pause_suppressed = 0
        self.antifreeze_triggers = 0

    @staticmethod
    def cells(pts):
        return np.clip(np.rint(pts * 10).astype(int) + [10, 20], [0, 0], [41, 40])

    def _update_log_odds(self, y, d):
        ids = np.flatnonzero(np.isfinite(d))
        if not len(ids):
            return
        angles = y[8] + ANGLES[ids]
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))
        # Free-space clearing strictly in front of measured hits (missing NaN rays do NOT clear!)
        radii = np.arange(0.05, 1.51, 0.08)
        loc = y[:2] + dirs[:, None, :] * radii[None, :, None]
        free_mask = radii[None, :] < (d[ids, None] - 0.08)
        free_pts = loc[free_mask]
        if len(free_pts):
            fc = self.cells(free_pts)
            # Deduplicate per scan so a single scan applies uniform evidence per cell
            f_idx = np.unique(fc[:, 0] * 41 + fc[:, 1])
            fi, fj = f_idx // 41, f_idx % 41
            self.log_odds[fi, fj] = np.maximum(-3.0, self.log_odds[fi, fj] - 0.45)
        # Occupied hits
        hits = y[:2] + dirs * d[ids, None]
        hc = self.cells(hits)
        h_idx = np.unique(hc[:, 0] * 41 + hc[:, 1])
        hi, hj = h_idx // 41, h_idx % 41
        self.log_odds[hi, hj] = np.minimum(4.0, self.log_odds[hi, hj] + 0.90)
        # Drone's own cell is free
        ci, cj = self.cells(y[:2])
        self.log_odds[ci, cj] = np.maximum(-3.0, self.log_odds[ci, cj] - 0.5)

    def _occupied_points(self):
        occ_ij = np.argwhere(self.log_odds > 0.65)
        grid_pts = (occ_ij - np.array([10, 20])) * 0.1 if len(occ_ij) else np.zeros((0, 2))
        rec_pts = np.vstack(self.recent_scans) if self.recent_scans else np.zeros((0, 2))
        if len(grid_pts) and len(rec_pts):
            return np.vstack([grid_pts, rec_pts])
        return grid_pts if len(grid_pts) else rec_pts

    def sense(self, y, image, k):
        self.k = k
        distance, marker = image
        ok = np.isfinite(distance)
        angles = ANGLES[ok] + y[8]
        pts = y[:2] + distance[ok, None] * np.column_stack(
            [np.cos(angles), np.sin(angles)]
        )

        # Crossing obstacle pause detector
        near = pts[
            (pts[:, 0] > y[0] + 0.1)
            & (pts[:, 0] < y[0] + 1.0)
            & (abs(pts[:, 1] - y[1]) < 0.85)
        ]
        if len(near) >= 4:
            near = near[near[:, 0] < near[:, 0].min() + 0.19]
            is_compact = len(near) >= 4 and np.ptp(near[:, 1]) < 0.28
            if self.m2 and is_compact:
                # M2 static-wall guard: reject if drone is rotating fast OR cluster is connected
                # to a longer wall (points within 0.24m just outside the cluster bounds)
                cx_m = float(near[:, 0].mean())
                y_lo, y_hi = float(near[:, 1].min()), float(near[:, 1].max())
                adj = pts[
                    (np.abs(pts[:, 0] - cx_m) < 0.22)
                    & (
                        ((pts[:, 1] < y_lo - 0.01) & (pts[:, 1] > y_lo - 0.26))
                        | ((pts[:, 1] > y_hi + 0.01) & (pts[:, 1] < y_hi + 0.26))
                    )
                ]
                # Also reject if cluster is sitting on a previously confirmed static cell!
                on_static = False
                if self.m3:
                    cc = self.cells(near)
                    if np.mean(self.log_odds[cc[:, 0], cc[:, 1]] > 1.8) > 0.6:
                        on_static = True
                if abs(y[11]) > 0.15 or len(adj) > 0 or on_static:
                    is_compact = False
                    self.false_pause_suppressed += 1
            if is_compact:
                self.track.append((k, near[:, 0].mean(), np.median(near[:, 1])))
                old = self.track[0]
                _, cx, cy = self.track[-1]
                lateral = cy - y[1]
                dt = (k - old[0]) * 0.1
                if 0.39 <= dt <= 0.61 and abs(cx - old[1]) < 0.12:
                    vel = (cy - old[2]) / dt
                    crossing = (
                        abs(vel) > 0.20
                        and lateral * vel < 0
                        and abs(lateral) < abs(vel) * 2.0 + 0.16
                    )
                    if self.m2 and crossing:
                        # Require at least 3 consistent track samples with monotonic motion
                        if len(self.track) < 3:
                            crossing = False
                        else:
                            ys = [t_item[2] for t_item in self.track]
                            dys = np.diff(ys)
                            if not (np.all(dys * vel > -0.02) and abs(ys[-1] - ys[0]) > 0.08):
                                crossing = False
                    if crossing and 0.24 < cx - y[0] < 0.78:
                        self.wait_until = max(
                            self.wait_until, k + int(10 * (abs(lateral / vel) + 0.80))
                        )
            else:
                self.track.clear()
        else:
            self.track.clear()

        self.paused = k < self.wait_until
        if self.paused:
            self.scans.clear()
            self.recent_scans.clear()
        self.scans.append(pts)
        self.recent_scans.append(pts)
        if self.m3:
            self._update_log_odds(y, distance)

        # Marker detection + optional M1 continuous closed-loop fusion
        if marker is not None:
            if self.target is None:
                self.target = fuse_marker_obs(None, y, marker)
                self.discovery = k
                self.dest = None  # Immediately abort exploration on discovery!
            elif self.use_marker_fusion:
                self.target = fuse_marker_obs(self.target, y, marker)
                self.marker_updates += 1

    def _pick_frontier(self, y):
        p = y[:2]
        cands = p + np.array(
            [
                [0.4, 0.0],
                [0.4, 0.3],
                [0.4, -0.3],
                [0.2, 0.4],
                [0.2, -0.4],
                [0.0, 0.5],
                [0.0, -0.5],
                [0.6, 0.0],
                [0.6, 0.3],
                [0.6, -0.3],
            ]
        )
        cc = self.cells(cands)
        valid = self.log_odds[cc[:, 0], cc[:, 1]] < -0.1
        cands = cands[valid]
        if not len(cands):
            return None
        rays = np.linspace(-0.84, 0.84, 17)
        radii = np.arange(0.1, 1.51, 0.1)
        rays_xy = (
            np.column_stack([np.cos(rays), np.sin(rays)])[:, None, :]
            * radii[None, :, None]
        )
        samples = cands[:, None, None, :] + rays_xy[None]
        ij = self.cells(samples)
        unknown = self.log_odds[ij[..., 0], ij[..., 1]] == 0.0
        occ = self.log_odds > 0.65
        blocked = np.logical_or.accumulate(occ[ij[..., 0], ij[..., 1]], axis=2)
        gain = np.sum(unknown & ~blocked, axis=(1, 2))
        scores = (
            gain * 0.015
            + 1.4 * (cands[:, 0] - p[0])
            - 0.35 * np.linalg.norm(cands - p, axis=1)
        )
        for i in np.argsort(-scores):
            q = cands[i]
            if gain[i] < 6 or abs(q[1]) > 1.0 or q[0] < -0.3 or q[0] > 1.85:
                continue
            if any(np.linalg.norm(q - old[1:3]) < 0.22 for old in self.vantages):
                continue
            self.vantages.append([self.k, float(q[0]), float(q[1]), int(gain[i])])
            return q
        return None

    def next(self, y):
        if self.m3:
            self.points = self._occupied_points()
        else:
            self.points = np.vstack(self.scans) if self.scans else self.points
        p = y[:2]
        target = self.target
        if target is None:
            if self.use_frontier and self.m3:
                if self.dest is not None and (
                    np.linalg.norm(p - self.dest) < 0.14
                    or self.k - self.vantages[-1][0] >= 28
                ):
                    self.dest = None
                if self.dest is None and len(self.vantages) < 5:
                    self.dest = self._pick_frontier(y)
                if self.dest is not None:
                    w = waypoint_r5(
                        p, self.dest, self.points, self.log_odds, antifreeze=self.m2
                    )
                    return np.array([*w, 1.0, 0.0]), "navigation"
            sweep = np.array(
                [[1.45, 0], [1.25, 0.64], [1.25, -0.64], [0.86, 0.56], [0.86, -0.56]]
            )
            if np.linalg.norm(p - sweep[self.stage]) < 0.15:
                self.stage = (self.stage + 1) % len(sweep)
            target = sweep[self.stage]
        if self.target is not None and np.linalg.norm(p - target) < 0.095:
            return np.array([*target, 1.0, 0.0]), "heading"
        w = waypoint_r5(
            p,
            target,
            self.points,
            self.log_odds if self.m3 else None,
            antifreeze=self.m2,
        )
        return np.array([*w, 1.0, 0.0]), "navigation"

    def allowed(self, p, goals):
        if not len(self.points):
            return np.ones(len(goals), bool)
        delta = goals[:, :2] - p
        rel = self.points - p
        tt = np.clip(
            np.einsum("ij,kj->ik", rel, delta)
            / (np.sum(delta * delta, axis=1) + 1e-12),
            0.0,
            1.0,
        )
        sep = rel[:, None] - tt[:, :, None] * delta
        min_d2 = np.min(np.sum(sep * sep, axis=2), axis=0)
        ok = min_d2 > 0.145**2
        if self.m2 and not ok[1:5].any():
            # Anti-freeze rescue: if all 4 cardinal moves blocked, allow moves that strictly
            # increase clearance above 0.132m relative to current position!
            cur_d2 = float(np.min(np.sum(rel * rel, axis=1)))
            end_rel = self.points[:, None, :] - goals[None, :, :2]
            end_d2 = np.min(np.sum(end_rel * end_rel, axis=2), axis=0)
            rescue = (end_d2 > cur_d2 + 1e-4) & (min_d2 > 0.132**2)
            if rescue[1:5].any():
                ok[1:5] |= rescue[1:5]
                self.antifreeze_triggers += 1
        return ok


# =====================================================================
# E3-c: Scene-Aware Multi-Step Predictive World Model (WMNav)
# =====================================================================
class WMNav(Navigator):
    """Online Dynamic-Obstacle Multi-Step Predictive World-Model Planner.
    Zero simulator truth, zero neural training.
    Tracks freestanding moving cluster (cx, cy, vy) purely from online depth scans,
    excludes dynamic hits from static map (no ghost walls), and scores discrete actions
    by rolling out joint (ego + moving obstacle) trajectories over a 2.0s horizon."""

    def __init__(self, target, active_look=None):
        """active_look: None (no forced look), 'look' (on-demand side glance), 'look_fwd' (same glance with lateral rays masked)."""
        super().__init__(target)
        self.active_look = active_look
        self.obs_cx = None
        self.obs_cy = None
        self.obs_vy = 0.0
        self.obs_last_k = -999
        self.obs_hist = deque(maxlen=6)
        self.turns = []
        self.end = None
        self.hidden = []
        self.peek = None
        self.ref_yaw = None
        self.k = 0
        self.scans = deque(maxlen=12)

    def before(self, y, k, active):
        self.k = k
        if self.active_look is None:
            return
        if len(self.turns) == 2 and not active and self.end is None:
            self.end = k

    def _extract_dynamic_cluster(self, pts, y):
        """Find freestanding narrow obstacle cluster in aisle (not attached to outer walls)."""
        if not len(pts):
            return None, np.zeros(0, bool)
        # Filter out outer room walls (empirically |y| > 1.12 or x > 1.95 or x < -0.45)
        # and consider interior objects in front/beside drone
        interior = (
            (pts[:, 0] > 0.25)
            & (pts[:, 0] < 1.25)
            & (np.abs(pts[:, 1]) < 1.12)
        )
        idx_int = np.flatnonzero(interior)
        if len(idx_int) < 3:
            return None, np.zeros(len(pts), bool)
        cand = pts[idx_int]
        # Cluster around nearest interior x (or near previously tracked obs_cx)
        if self.obs_cx is not None:
            x_ref = self.obs_cx
            near_x = np.abs(cand[:, 0] - x_ref) < 0.22
        else:
            x_min = float(cand[:, 0].min())
            near_x = cand[:, 0] < x_min + 0.22
        sub_idx = idx_int[near_x]
        if len(sub_idx) < 3:
            return None, np.zeros(len(pts), bool)
        sub = pts[sub_idx]
        # Must be compact laterally (< 0.30m)
        if np.ptp(sub[:, 1]) > 0.32:
            # Take densest 0.26m lateral window
            order = np.argsort(sub[:, 1])
            ys_s = sub[order, 1]
            best_len, best_sl = 0, (0, 0)
            r_ptr = 0
            for l_ptr in range(len(ys_s)):
                while r_ptr < len(ys_s) and ys_s[r_ptr] - ys_s[l_ptr] <= 0.26:
                    r_ptr += 1
                if r_ptr - l_ptr > best_len:
                    best_len = r_ptr - l_ptr
                    best_sl = (l_ptr, r_ptr)
            if best_len < 3:
                return None, np.zeros(len(pts), bool)
            sub_idx = sub_idx[order[best_sl[0] : best_sl[1]]]
            sub = pts[sub_idx]
        cx = float(np.median(sub[:, 0])) + 0.06  # Front face -> approximate center (+6cm)
        cy = float(np.median(sub[:, 1]))
        dyn_mask = np.zeros(len(pts), bool)
        dyn_mask[sub_idx] = True
        return (cx, cy), dyn_mask

    def observe(self, y, img, k):
        turning = bool(self.turns) and self.end is None
        d, marker = img
        if turning and self.active_look == "look_fwd":
            d = d.copy()
            rel_world = wrap(ANGLES + y[8] - self.ref_yaw)
            d[np.abs(rel_world) > ANGLES[-1]] = np.nan
        self.sense(y, (d, marker), k)

    def sense(self, y, image, k):
        self.k = k
        distance, marker = image
        ok = np.isfinite(distance)
        angles = ANGLES[ok] + y[8]
        pts = y[:2] + distance[ok, None] * np.column_stack(
            [np.cos(angles), np.sin(angles)]
        )
        cluster, dyn_mask = self._extract_dynamic_cluster(pts, y)
        if cluster is not None:
            cx, cy = cluster
            if self.obs_cx is None or (k - self.obs_last_k) > 45:
                self.obs_cx = cx
                self.obs_cy = cy
                self.obs_vy = 0.0
                self.obs_hist.clear()
                self.obs_hist.append((k, cx, cy))
            else:
                self.obs_cx = 0.7 * self.obs_cx + 0.3 * cx
                self.obs_cy = 0.3 * self.obs_cy + 0.7 * cy
                self.obs_hist.append((k, self.obs_cx, self.obs_cy))
                # Estimate vy over 0.2-0.8s baseline for noise immunity
                best_vy = None
                for ok_k, _, ok_y in self.obs_hist:
                    dt = (k - ok_k) * 0.1
                    if 0.19 <= dt <= 0.85:
                        best_vy = (self.obs_cy - ok_y) / dt
                        break
                if best_vy is not None:
                    best_vy = float(np.clip(best_vy, -1.1, 1.1))
                    self.obs_vy = 0.4 * self.obs_vy + 0.6 * best_vy
            self.obs_last_k = k

        # Keep dynamic cluster OUT of static obstacle map so moving object never leaves ghost walls!
        static_pts = pts[~dyn_mask] if len(pts) else pts
        self.scans.append(static_pts)
        self.paused = False  # Multi-step rollout scorer handles wait/go/sidestep seamlessly!

    def force(self, y, k):
        self.peek = None
        if self.active_look is None or self.end is not None:
            return None
        if not self.turns:
            # On-demand glance: ONLY trigger when approaching crossing corridor (x >= 0.12)
            # AND dynamic obstacle has NOT been seen recently!
            if y[0] < 0.12:
                return None
            if (k - self.obs_last_k) <= 6:
                return None
            self.ref_yaw = float(y[8])
            # Glance toward side with less prior info (or toward goal's opposite side)
            self.peek = 8 if y[1] <= 0 else 7
        elif len(self.turns) == 1:
            self.peek = 15 - self.turns[0][1]
        if self.peek is not None:
            self.turns.append([k, self.peek])
        return self.peek

    def next(self, y):
        if self.peek is not None:
            return np.array(
                [*y[:2], 1.0, wrap(y[8] + (0.524 if self.peek == 8 else -0.524))]
            ), "heading"
        return super().next(y)

    def _rollout_obstacle(self, k, horizons):
        """Predict obstacle (cx, cy(t)) over future horizons (seconds) using generic bounded-corridor kinematics."""
        dt_unseen = max(0.0, (k - self.obs_last_k) * 0.1)
        cy = float(self.obs_cy)
        vy = float(self.obs_vy)
        # Propagate forward through dt_unseen in 0.1s steps
        n_past = int(round(dt_unseen / 0.1))
        for _ in range(n_past):
            cy += vy * 0.1
            if cy > 1.03:
                cy = 1.03 - (cy - 1.03)
                vy = -abs(vy)
            elif cy < -1.03:
                cy = -1.03 - (cy + 1.03)
                vy = abs(vy)
        out_y = []
        t_cur = 0.0
        for h_t in horizons:
            steps = max(1, int(round((h_t - t_cur) / 0.1)))
            dt_step = (h_t - t_cur) / steps
            for _ in range(steps):
                cy += vy * dt_step
                if cy > 1.03:
                    cy = 1.03 - (cy - 1.03)
                    vy = -abs(vy)
                elif cy < -1.03:
                    cy = -1.03 - (cy + 1.03)
                    vy = abs(vy)
            t_cur = h_t
            out_y.append(cy)
        return float(self.obs_cx), np.array(out_y), dt_unseen

    def score_candidates(self, y, target, z, ids, phase, k):
        """Multi-step joint ego + obstacle world-model scoring (horizon H = 1.8s)."""
        delta = y[:3] + z[:, :3] - target[:3]
        if phase == "altitude":
            base_cost = np.abs(delta[:, 2]) * 10 + 0.45 * np.abs(z[:, 5])
        else:
            base_cost = np.linalg.norm(delta, axis=1) * 10 + 0.45 * np.linalg.norm(
                z[:, 3:6], axis=1
            )
        if phase == "heading":
            base_cost += 0.25 * np.abs(wrap(y[8] + z[:, 6] - target[3])) / (pi / 18)

        # Only engage joint dynamic rollout when we have a recent obstacle track (< 4.5s old)
        # and are in navigation phase approaching/inside the crossing zone!
        if (
            phase != "navigation"
            or self.obs_cx is None
            or (k - self.obs_last_k) > 45
            or y[0] > self.obs_cx + 0.26  # Already safely past the moving obstacle line!
        ):
            return int(base_cost.argmin())

        horizons = np.array([0.1, 0.25, 0.4, 0.5, 0.75, 1.0, 1.3, 1.6, 1.9])
        obs_x, obs_ys, dt_unseen = self._rollout_obstacle(k, horizons)
        # Effective safety margin around obstacle box (half-width 0.085 + drone radius 0.10 = 0.185m)
        # plus small velocity/staleness uncertainty buffer
        has_vel = len(self.obs_hist) >= 2
        total_cost = base_cost.copy()

        for idx, cmd in enumerate(ids):
            if cmd in (7, 8):
                # Do not randomly spin yaw in navigation phase instead of cleanly hovering with cmd=0
                total_cost[idx] += 25.0
                continue
            p0 = y[:2]
            p05 = y[:2] + z[idx, :2]  # 0.5s predicted ego pos from Linear or JEPA!
            # Direction of continuation toward target after 0.5s (at ~0.20 m/s)
            rem = target[:2] - p05
            rem_n = float(np.linalg.norm(rem))
            cont_dir = rem / rem_n if rem_n > 1e-4 else np.zeros(2)
            max_risk = 0.0
            for ti, ht in enumerate(horizons):
                if ht <= 0.5:
                    frac = ht / 0.5
                    ep = p0 + frac * (p05 - p0)
                else:
                    # If cmd == 0 (waiting), evaluate staying held through 1.0s then advancing;
                    # if moving forward (cmd != 0), evaluate continuing smoothly across corridor!
                    dt_after = max(0.0, ht - (0.9 if cmd == 0 else 0.5))
                    step_d = min(rem_n, 0.20 * dt_after)
                    ep = p05 + cont_dir * step_d
                # Box clearance to obstacle (half-box 0.085m)
                dx = max(0.0, abs(ep[0] - obs_x) - 0.085)
                dy = max(0.0, abs(ep[1] - obs_ys[ti]) - 0.085)
                clear = float(np.hypot(dx, dy)) - 0.10  # physical clearance (0 = crash!)
                # Required safety buffer grows mildly with horizon & track staleness
                buf = (0.14 if has_vel else 0.24) + 0.03 * min(ht + dt_unseen, 2.5)
                if clear < buf:
                    # Near-term collision risk weighted more heavily than far-term
                    w_t = 1.0 if ht <= 1.0 else 0.55
                    risk = w_t * (55.0 * (buf - clear) + (18.0 if clear < 0.04 else 0.0))
                    if risk > max_risk:
                        max_risk = risk
            # If we are immediately in front of the corridor and obstacle hasn't even had 2 vel samples yet,
            # mildly prefer hovering 0.5s to measure velocity before entering x > obs_x - 0.30!
            if not has_vel and p05[0] > obs_x - 0.32 and cmd != 0:
                max_risk += 4.5
            total_cost[idx] += max_risk

        assert np.isfinite(total_cost).all()
        return int(total_cost.argmin())
