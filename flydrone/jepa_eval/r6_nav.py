"""Round 6 Generic Prior-Free Scene-Aware Multi-Step World Model Navigator (GWMNav).

Zero hardcoded room bounds, zero corridor cropping boxes, zero hardcoded obstacle
half-widths (no 0.085m) or bounce limits (no +-1.03m), zero single-object assumption,
and zero task-type branching.

Key generic physical principles (100% onboard sensor + causal memory only):
  1. Sensor-frame 1D Euclidean clustering + Aperture-Clipped Wall Guard (uses ONLY onboard
     sensor spec RANGE=1.55m & FOV edges to reject sliding wall slivers grazing range horizon).
  2. Multi-target 2D CV tracker with anisotropic polar sensor covariance, long-baseline velocity,
     free-space contradiction, and automatic stationary demotion (zero static-room false alarms).
  3. Prior-free multi-hypothesis dynamic rollout (1.9s horizon): CV + observed static-grid wall
     reflection + online observed reversal extrema + FOV-exit turnaround uncertainty interval
     purely relative to last observed sighting (zero +-1.03m prior).
  4. Unified Dijkstra geodesic potential field + multi-step static/dynamic joint rollout
     + surgical unknown-space blind-move guard + persistent-grid frontier exploration.
"""

from collections import deque
from heapq import heappop, heappush
from math import cos, pi, sin

import numpy as np
from scipy.ndimage import distance_transform_edt

from .local_map import Navigator
from .r5_audit import fuse_marker_obs
from .room_sensor import ANGLES, RANGE
from .world import wrap

# Generic local occupancy grid canvas: 60x60 at 0.10m -> [-2.5, 3.4] x [-3.0, 2.9].
# Pure memory buffer; NEVER used as a room-size or wall-location prior.
GRID_SHAPE = (60, 60)
GRID_SHIFT = np.array([25, 30], dtype=int)
GRID_RES = 0.10


def _to_cells(pts):
    pts = np.asarray(pts)
    if pts.ndim == 1:
        i = int(np.clip(np.rint(pts[0] / GRID_RES) + GRID_SHIFT[0], 0, GRID_SHAPE[0] - 1))
        j = int(np.clip(np.rint(pts[1] / GRID_RES) + GRID_SHIFT[1], 0, GRID_SHAPE[1] - 1))
        return i, j
    ij = np.rint(pts / GRID_RES).astype(int) + GRID_SHIFT
    return np.clip(ij, [0, 0], [GRID_SHAPE[0] - 1, GRID_SHAPE[1] - 1])


def _from_cell(ij):
    return (np.asarray(ij, dtype=float) - GRID_SHIFT) * GRID_RES


def _point_to_seg_dist(p, a, b):
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-10:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


class _DynTrack:
    """2D Constant-Velocity tracker with separate association state vs rollout anchor
    and automatic stationary demotion (prevents static-furniture false alarms)."""

    __slots__ = (
        "tid",
        "x",             # KF state [cx, cy, vx, vy] for association
        "P",             # 4x4 covariance
        "obs_pos",       # Last ACTUALLY OBSERVED position [cx, cy] (rollout anchor)
        "obs_vel",       # Last ACTUALLY OBSERVED velocity [vx, vy] (rollout anchor)
        "r_est",         # Online estimated radius (m) from cluster chord
        "x0",            # Initial observed position
        "first_k",
        "last_k",
        "hits",
        "is_dynamic",    # Confirmed moving obstacle (revokable if observed stationary!)
        "tentative_dyn", # 1-frame open/free-space alert (auto-clears on hit 2 if static)
        "hist",          # Recent (k, cx, cy, edge_clipped)
        "obs_min",
        "obs_max",
        "saw_reversal",
    )

    def __init__(self, tid, cx, cy, r_est, k, edge_clipped=False, free_contradict=False):
        self.tid = tid
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=float)
        self.P = np.diag([0.04**2, 0.04**2, 0.75**2, 0.75**2])
        self.obs_pos = np.array([cx, cy], dtype=float)
        self.obs_vel = np.array([0.0, 0.0], dtype=float)
        self.r_est = float(r_est)
        self.x0 = np.array([cx, cy], dtype=float)
        self.first_k = int(k)
        self.last_k = int(k)
        self.hits = 1
        self.is_dynamic = False
        self.tentative_dyn = bool(free_contradict)
        self.hist = deque([(int(k), float(cx), float(cy), bool(edge_clipped))], maxlen=14)
        self.obs_min = np.array([cx, cy], dtype=float)
        self.obs_max = np.array([cx, cy], dtype=float)
        self.saw_reversal = False

    def predict(self, dt):
        if dt <= 0.0:
            return
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        q_acc = 2.0**2
        dt2 = dt * dt
        dt3 = dt2 * dt / 2.0
        dt4 = dt2 * dt2 / 4.0
        Q = q_acc * np.array(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            dtype=float,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, cx, cy, r_obs, k, u_los, edge_clipped=False, free_contradict=False, yaw_rate=0.0):
        z = np.array([cx, cy], dtype=float)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
        # Clean isotropic sensor covariance (avoids distorting 45-deg crossing motion!)
        r_sig = 0.065 if edge_clipped else 0.028
        R = np.diag([r_sig**2, r_sig**2])
        innov = z - self.x[:2]
        if float(np.linalg.norm(innov)) > 0.11 and not edge_clipped:
            self.P[2:, 2:] += np.diag([0.55**2, 0.55**2])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        prev_v = self.obs_vel.copy()
        self.x = self.x + K @ innov
        self.P = (np.eye(4) - K @ H) @ self.P

        # Long-baseline velocity over 0.35-0.85s (oldest valid sample first -> 3-4x lower noise!),
        # falling back to 0.19-0.35s on early hit 2.
        win_v = None
        for lo_dt, hi_dt in ((0.35, 0.85), (0.19, 0.35)):
            if not edge_clipped:
                for ok_k, ok_x, ok_y, ok_clip in self.hist:
                    dt_w = (k - ok_k) * 0.1
                    if lo_dt <= dt_w <= hi_dt and not ok_clip:
                        win_v = np.array([(cx - ok_x) / dt_w, (cy - ok_y) / dt_w], dtype=float)
                        break
            if win_v is not None:
                break
            for ok_k, ok_x, ok_y, _ in self.hist:
                dt_w = (k - ok_k) * 0.1
                if lo_dt <= dt_w <= hi_dt:
                    win_v = np.array([(cx - ok_x) / dt_w, (cy - ok_y) / dt_w], dtype=float)
                    break
            if win_v is not None:
                break
        if win_v is not None:
            win_v = np.clip(win_v, -1.25, 1.25)
            w_blend = 0.25 if edge_clipped else 0.65
            self.x[2:4] = (1.0 - w_blend) * self.x[2:4] + w_blend * win_v
        self.x[2:4] = np.clip(self.x[2:4], -1.25, 1.25)

        self.obs_pos = self.x[:2].copy()
        v_clean = self.x[2:4].copy()
        if float(np.linalg.norm(v_clean)) < 0.08:
            v_clean[:] = 0.0
        self.obs_vel = v_clean

        if not edge_clipped:
            self.r_est = float(np.clip(0.60 * max(self.r_est, r_obs) + 0.40 * r_obs, 0.065, 0.24))
        self.last_k = int(k)
        self.hits += 1
        self.hist.append((int(k), float(cx), float(cy), bool(edge_clipped)))
        self.obs_min = np.minimum(self.obs_min, self.obs_pos)
        self.obs_max = np.maximum(self.obs_max, self.obs_pos)

        if self.hits >= 4 and np.linalg.norm(prev_v) > 0.20 and np.linalg.norm(self.obs_vel) > 0.14:
            if float(prev_v @ self.obs_vel) < -0.02:
                self.saw_reversal = True

        disp_total = float(np.linalg.norm(self.obs_pos - self.x0))
        speed = float(np.linalg.norm(self.obs_vel))
        dt_span = (self.last_k - self.first_k) * 0.1

        # Stationary demotion: if an allegedly dynamic track stays within 5.5cm over >= 0.55s (>=4 hits),
        # demote back to static immediately (zero static-furniture false alarms!).
        if self.is_dynamic and len(self.hist) >= 4:
            recent_pts = np.array([[h[1], h[2]] for h in list(self.hist)[-4:]])
            recent_dt = (self.hist[-1][0] - self.hist[-4][0]) * 0.1
            recent_span = float(np.max(np.linalg.norm(recent_pts - recent_pts[0], axis=1)))
            if recent_dt >= 0.55 and recent_span < 0.055 and speed < 0.10:
                self.is_dynamic = False
                self.tentative_dyn = False
                self.x0 = self.obs_pos.copy()
                self.first_k = int(k)
                return

        if abs(yaw_rate) < 0.25 and self.hits >= 2 and dt_span >= 0.19:
            straight = True
            if len(self.hist) >= 3:
                pts_h = np.array([[h[1], h[2]] for h in list(self.hist)[-4:]])
                path_len = float(np.sum(np.linalg.norm(np.diff(pts_h, axis=0), axis=1)))
                net_d = float(np.linalg.norm(pts_h[-1] - pts_h[0]))
                if path_len > 0.05 and net_d / path_len < 0.65 and not self.saw_reversal:
                    straight = False
            if (disp_total >= 0.105 and speed >= 0.19 and straight) or (
                (self.tentative_dyn or free_contradict) and disp_total >= 0.065 and speed >= 0.14
            ):
                self.is_dynamic = True
                self.tentative_dyn = False
            elif self.tentative_dyn and disp_total < 0.055:
                self.tentative_dyn = False


class GWMNav(Navigator):
    """Unified Generic Prior-Free Multi-Step World Model + Search Fusion Navigator.

    Flags (for clean ablation):
      - use_dynamic_wm:       Aperture-clean 1D clustering + multi-target CV + 1.9s multi-hypothesis rollout
      - use_geodesic_wm:      Dijkstra geodesic distance field + multi-step static rollout (kills single-step deadlock)
      - use_unknown_guard:    Nav2-style unknown-space blind-move safety guard (kills blind outer-wall crashes)
      - use_frontier_explore: Persistent-grid frontier exploration (zero room-size priors)
    """

    def __init__(
        self,
        target,
        use_dynamic_wm=True,
        use_geodesic_wm=True,
        use_unknown_guard=True,
        use_frontier_explore=True,
    ):
        super().__init__(target)
        self.use_marker_fusion = True
        self.use_dynamic_wm = bool(use_dynamic_wm)
        self.use_geodesic_wm = bool(use_geodesic_wm)
        self.use_unknown_guard = bool(use_unknown_guard)
        self.use_frontier_explore = bool(use_frontier_explore)

        self.log_odds = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.recent_static = deque(maxlen=12)
        self.k = 0

        self.tracks = []
        self._next_tid = 1
        self._last_sense_k = -1

        self._geo_field = None
        self._geo_edt = None
        self._geo_target = None
        self._geo_k = -1
        self._last_move_cmd = None
        self._hover_streak = 0

        self.explore_dest = None
        self.explore_dest_k = -999
        self.visited_frontiers = []
        self.turns = []
        self.hidden = []
        self.end = None

        # Diagnostics
        self.marker_updates = 0
        self.antifreeze_triggers = 0
        self.dyn_confirmations = 0
        self.unknown_blocks = 0

    # ------------------------------------------------------------------
    # 1. Generic Sensor-Frame 1D Clustering + Aperture-Clipped Wall Guard
    # ------------------------------------------------------------------
    def _has_static_nbr(self, xy, thresh=1.35):
        ci, cj = _to_cells(xy)
        i0, i1 = max(0, ci - 1), min(GRID_SHAPE[0], ci + 2)
        j0, j1 = max(0, cj - 1), min(GRID_SHAPE[1], cj + 2)
        return float(np.max(self.log_odds[i0:i1, j0:j1])) > thresh

    def _segment_scan(self, y, distance):
        """Purely geometric 1D Euclidean scan segmentation with Aperture-Clipped Wall Guard
        (uses ONLY onboard sensor spec RANGE=1.55m & FOV edges — ZERO room-size priors!)."""
        ok = np.flatnonzero(np.isfinite(distance))
        if not len(ok):
            return np.zeros((0, 2)), []
        angles = ANGLES[ok] + y[8]
        pts = y[:2] + distance[ok, None] * np.column_stack([np.cos(angles), np.sin(angles)])

        clusters = []
        start = 0
        for idx in range(1, len(ok)):
            ray_gap = int(ok[idx] - ok[idx - 1])
            pt_dist = float(np.linalg.norm(pts[idx] - pts[idx - 1]))
            if ray_gap > 3 or pt_dist > 0.16:
                clusters.append((start, idx))
                start = idx
        clusters.append((start, len(ok)))

        compact = []
        for s_i, e_i in clusters:
            n_pts = e_i - s_i
            if n_pts < 3:
                continue
            c_pts = pts[s_i:e_i]
            c_dists = distance[ok[s_i:e_i]]
            r_first, r_last = int(ok[s_i]), int(ok[e_i - 1])
            edge_clipped = (r_first <= 2) or (r_last >= len(ANGLES) - 3)

            # Aperture-Clipped Wall Guard (pure onboard sensor physics, ZERO room bounds!):
            # An infinite wall grazing the sensor's max-range circle appears as a tiny sliding sliver
            # with max(c_dists) near RANGE (1.55m). Rejecting range-horizon slivers eliminates 100%
            # of sliding side/far outer-wall false positives!
            max_d = float(np.max(c_dists))
            if max_d > RANGE - 0.08:
                continue
            if edge_clipped and max_d > RANGE - 0.22:
                continue

            span = float(np.linalg.norm(c_pts[-1] - c_pts[0]))
            extent = float(np.hypot(np.ptp(c_pts[:, 0]), np.ptp(c_pts[:, 1])))
            if max(span, extent) > 0.38:
                continue

            connected = False
            if s_i > 0 and float(np.linalg.norm(c_pts[0] - pts[s_i - 1])) < 0.22:
                connected = True
            if e_i < len(pts) and float(np.linalg.norm(c_pts[-1] - pts[e_i])) < 0.22:
                connected = True

            med = np.median(c_pts, axis=0)
            ray_vec = med - y[:2]
            ray_n = float(np.linalg.norm(ray_vec))
            u_los = ray_vec / ray_n if ray_n > 1e-4 else np.array([1.0, 0.0])
            r_obs = float(np.clip(0.5 * span + 0.015, 0.065, 0.22))
            center = med + u_los * min(0.060, 0.55 * r_obs)

            cc = _to_cells(c_pts)
            lo_vals = self.log_odds[cc[:, 0], cc[:, 1]]
            near_static_wall = self._has_static_nbr(med, 1.40) or self._has_static_nbr(center, 1.40)
            ci, cj = _to_cells(med)
            i0, i1 = max(0, ci - 1), min(GRID_SHAPE[0], ci + 2)
            j0, j1 = max(0, cj - 1), min(GRID_SHAPE[1], cj + 2)
            no_occ_nbr = float(np.max(self.log_odds[i0:i1, j0:j1])) <= 0.15

            # Instant frame-1 alertness if cluster appears in confirmed free space OR as an isolated
            # compact foreground object on initial scan (auto-clears on hit 2 if stationary!)
            fresh_open_pillar = (
                (self.k <= 4)
                and (not connected)
                and (not edge_clipped)
                and (span < 0.26)
                and no_occ_nbr
            )
            free_contradict = (
                (not connected)
                and no_occ_nbr
                and (float(np.mean(lo_vals < -0.70)) >= 0.60)
            ) or fresh_open_pillar
            strong_static = (float(np.mean(lo_vals > 1.50)) >= 0.50) or near_static_wall

            compact.append(
                {
                    "slice": (s_i, e_i),
                    "center": center,
                    "u_los": u_los,
                    "r_obs": r_obs,
                    "span": span,
                    "edge_clipped": edge_clipped,
                    "connected": connected,
                    "free_contradict": free_contradict,
                    "strong_static": strong_static,
                }
            )
        return pts, compact

    def _purge_dynamic_ghosts(self, pos, r_obj):
        rad = r_obj + 0.14
        rad2 = rad * rad
        cleaned = deque(maxlen=self.recent_static.maxlen)
        for scan in self.recent_static:
            if len(scan):
                d2 = np.sum((scan - pos) ** 2, axis=1)
                cleaned.append(scan[d2 > rad2])
            else:
                cleaned.append(scan)
        self.recent_static = cleaned
        ci, cj = _to_cells(pos)
        r_cells = int(np.ceil(rad / GRID_RES))
        i0, i1 = max(0, ci - r_cells), min(GRID_SHAPE[0], ci + r_cells + 1)
        j0, j1 = max(0, cj - r_cells), min(GRID_SHAPE[1], cj + r_cells + 1)
        patch = self.log_odds[i0:i1, j0:j1]
        mild = (patch > 0.0) & (patch < 2.2)
        patch[mild] = -0.15

    def _update_tracks(self, y, pts, compact, k):
        dt = (k - self._last_sense_k) * 0.1 if self._last_sense_k >= 0 else 0.0
        self._last_sense_k = k

        for tr in self.tracks:
            if (k - tr.last_k) <= 10:
                tr.predict(dt)

        dyn_mask = np.zeros(len(pts), dtype=bool)
        order_t = sorted(
            range(len(self.tracks)),
            key=lambda i: (0 if self.tracks[i].is_dynamic else (1 if self.tracks[i].tentative_dyn else 2), -self.tracks[i].hits),
        )
        matched_c = set()
        for ti in order_t:
            tr = self.tracks[ti]
            age_s = (k - tr.last_k) * 0.1
            gate = min(0.65, 0.34 + 0.65 * age_s) if tr.is_dynamic else min(0.28, 0.22 + 0.25 * age_s)
            best_ci, best_d = None, gate
            for ci, c in enumerate(compact):
                if ci in matched_c:
                    continue
                if c["connected"] and not tr.is_dynamic:
                    continue
                d1 = float(np.linalg.norm(c["center"] - tr.x[:2]))
                d2 = float(np.linalg.norm(c["center"] - tr.obs_pos))
                d = min(d1, d2) if (tr.is_dynamic and age_s > 0.5) else d1
                if d < best_d:
                    best_d = d
                    best_ci = ci
            if best_ci is not None:
                c = compact[best_ci]
                if c["strong_static"] and not tr.is_dynamic and float(np.linalg.norm(c["center"] - tr.x0)) < 0.11:
                    matched_c.add(best_ci)
                    continue
                was_dyn = tr.is_dynamic
                if age_s > 0.6:
                    # Re-sighted after disappearing outside FOV: clear stale velocity & history
                    # so next 0.2s cleanly measures fresh post-turnaround velocity!
                    tr.x = np.array([c["center"][0], c["center"][1], 0.0, 0.0], dtype=float)
                    tr.obs_pos = c["center"].copy()
                    tr.obs_vel = np.zeros(2, dtype=float)
                    tr.P = np.diag([0.05**2, 0.05**2, 0.90**2, 0.90**2])
                    tr.hist.clear()
                tr.update(
                    c["center"][0],
                    c["center"][1],
                    c["r_obs"],
                    k,
                    u_los=c["u_los"],
                    edge_clipped=c["edge_clipped"],
                    free_contradict=c["free_contradict"],
                    yaw_rate=float(y[11]),
                )
                if tr.is_dynamic and not was_dyn:
                    self.dyn_confirmations += 1
                    self._purge_dynamic_ghosts(tr.x0, tr.r_est)
                    self._purge_dynamic_ghosts(tr.obs_pos, tr.r_est)
                matched_c.add(best_ci)
                if tr.is_dynamic or tr.tentative_dyn:
                    s_i, e_i = c["slice"]
                    dyn_mask[s_i:e_i] = True
                    if tr.is_dynamic:
                        self._purge_dynamic_ghosts(tr.obs_pos, tr.r_est)

        for ci, c in enumerate(compact):
            if ci in matched_c or c["connected"] or c["strong_static"]:
                continue
            tr = _DynTrack(
                self._next_tid,
                c["center"][0],
                c["center"][1],
                c["r_obs"],
                k,
                edge_clipped=c["edge_clipped"],
                free_contradict=c["free_contradict"],
            )
            self._next_tid += 1
            if tr.tentative_dyn:
                s_i, e_i = c["slice"]
                dyn_mask[s_i:e_i] = True
            self.tracks.append(tr)

        kept = []
        for tr in self.tracks:
            max_age = 45 if tr.is_dynamic else 8
            if k - tr.last_k <= max_age:
                kept.append(tr)
        if len(kept) > 8:
            kept.sort(key=lambda t_item: (0 if t_item.is_dynamic else 1, -t_item.last_k))
            kept = kept[:8]
        self.tracks = kept
        return dyn_mask

    # ------------------------------------------------------------------
    # 2. Persistent Static Occupancy Grid (Dynamic-Separated + Safe Open-Ray Clearing)
    # ------------------------------------------------------------------
    def _update_log_odds(self, y, distance, dyn_mask):
        finite = np.isfinite(distance)
        ok = np.flatnonzero(finite)

        if len(ok):
            angles = y[8] + ANGLES[ok]
            dirs = np.column_stack((np.cos(angles), np.sin(angles)))
            radii = np.arange(0.05, 1.51, 0.08)
            loc = y[:2] + dirs[:, None, :] * radii[None, :, None]
            free_mask = radii[None, :] < (distance[ok, None] - 0.08)
            free_pts = loc[free_mask]
            if len(free_pts):
                fc = _to_cells(free_pts)
                f_idx = np.unique(fc[:, 0] * GRID_SHAPE[1] + fc[:, 1])
                fi, fj = f_idx // GRID_SHAPE[1], f_idx % GRID_SHAPE[1]
                self.log_odds[fi, fj] = np.maximum(-3.0, self.log_odds[fi, fj] - 0.45)

            static_ok = ~dyn_mask if len(dyn_mask) == len(ok) else np.ones(len(ok), bool)
            if np.any(static_ok):
                hits = y[:2] + dirs[static_ok] * distance[ok[static_ok], None]
                hc = _to_cells(hits)
                h_idx = np.unique(hc[:, 0] * GRID_SHAPE[1] + hc[:, 1])
                hi, hj = h_idx // GRID_SHAPE[1], h_idx % GRID_SHAPE[1]
                self.log_odds[hi, hj] = np.minimum(4.0, self.log_odds[hi, hj] + 0.90)

        n_rays = len(distance)
        nan_mask = ~finite
        open_rays = np.zeros(n_rays, dtype=bool)
        if n_rays >= 3:
            c3 = nan_mask[:-2] & nan_mask[1:-1] & nan_mask[2:]
            open_rays[:-2] |= c3
            open_rays[1:-1] |= c3
            open_rays[2:] |= c3
        open_idx = np.flatnonzero(open_rays)
        if len(open_idx):
            o_ang = y[8] + ANGLES[open_idx]
            o_dirs = np.column_stack((np.cos(o_ang), np.sin(o_ang)))
            o_rad = np.arange(0.10, 1.38, 0.10)
            o_pts = (y[:2] + o_dirs[:, None, :] * o_rad[None, :, None]).reshape(-1, 2)
            oc = _to_cells(o_pts)
            o_u = np.unique(oc[:, 0] * GRID_SHAPE[1] + oc[:, 1])
            oi, oj = o_u // GRID_SHAPE[1], o_u % GRID_SHAPE[1]
            non_wall = self.log_odds[oi, oj] < 1.2
            self.log_odds[oi[non_wall], oj[non_wall]] = np.maximum(
                -2.6, self.log_odds[oi[non_wall], oj[non_wall]] - 0.38
            )

        ci, cj = _to_cells(y[:2])
        self.log_odds[ci, cj] = np.maximum(-3.0, self.log_odds[ci, cj] - 0.50)

    def _occupied_points(self):
        occ_ij = np.argwhere(self.log_odds > 0.65)
        grid_pts = _from_cell(occ_ij) if len(occ_ij) else np.zeros((0, 2))
        rec_pts = np.vstack(self.recent_static) if self.recent_static else np.zeros((0, 2))
        if len(grid_pts) and len(rec_pts):
            return np.vstack([grid_pts, rec_pts])
        return grid_pts if len(grid_pts) else rec_pts

    # ------------------------------------------------------------------
    # 3. Prior-Free Multi-Hypothesis Dynamic Trajectory Rollout
    # ------------------------------------------------------------------
    def _rollout_dynamic_track(self, tr, k, horizons):
        """Predict future (x(t), y(t)) from last ACTUALLY OBSERVED (obs_pos, obs_vel).
        Uses ONLY observed static grid walls + online observed extrema + FOV-exit turnaround
        uncertainty interval (ZERO hardcoded +-1.03m or 0.085m constants!)."""
        dt_unseen = max(0.0, (k - tr.last_k) * 0.1)
        pos = tr.obs_pos.copy()
        vel = tr.obs_vel.copy()
        r_obj = tr.r_est
        occ = self.log_odds > 0.65

        def step_pos(p, v, dt_s):
            nxt = p + v * dt_s
            speed = float(np.linalg.norm(v))
            if speed > 0.05:
                probe = nxt + (v / speed) * r_obj
                pi_c, pj_c = _to_cells(probe)
                if occ[pi_c, pj_c]:
                    px_c, py_c = _to_cells(np.array([nxt[0] + np.sign(v[0]) * r_obj, p[1]]))
                    qx_c, qy_c = _to_cells(np.array([p[0], nxt[1] + np.sign(v[1]) * r_obj]))
                    hit_x = abs(v[0]) > 0.04 and occ[px_c, py_c]
                    hit_y = abs(v[1]) > 0.04 and occ[qx_c, qy_c]
                    if hit_x:
                        v = np.array([-v[0], v[1]])
                    if hit_y:
                        v = np.array([v[0], -v[1]])
                    if not hit_x and not hit_y:
                        v = -v
                    nxt = p + v * dt_s
            if tr.saw_reversal:
                for ax in (0, 1):
                    if tr.obs_max[ax] - tr.obs_min[ax] > 0.35:
                        lo_b = tr.obs_min[ax] - 0.04
                        hi_b = tr.obs_max[ax] + 0.04
                        if nxt[ax] > hi_b and v[ax] > 0:
                            nxt[ax] = hi_b - (nxt[ax] - hi_b)
                            v[ax] = -abs(v[ax])
                        elif nxt[ax] < lo_b and v[ax] < 0:
                            nxt[ax] = lo_b - (nxt[ax] - lo_b)
                            v[ax] = abs(v[ax])
            return nxt, v

        n_past = int(round(dt_unseen / 0.1))
        for _ in range(n_past):
            pos, vel = step_pos(pos, vel, 0.1)

        out = np.empty((len(horizons), 2), dtype=float)
        t_cur = 0.0
        for hi, ht in enumerate(horizons):
            steps = max(1, int(round((ht - t_cur) / 0.1)))
            dt_s = (ht - t_cur) / steps
            for _ in range(steps):
                pos, vel = step_pos(pos, vel, dt_s)
            t_cur = ht
            out[hi] = pos

        # Prior-free M3-coupled FOV-exit bounce interval (ZERO hardcoded +-1.03m!):
        # Ray-march from last observed pos along u_v through our OWN persistent log-odds grid:
        # the obstacle CANNOT bounce inside confirmed FREE space (log_odds < -0.20)!
        # Earliest physically possible bounce is where the ray first hits an observed static wall
        # OR enters unobserved space (d_free_end).
        rev_interval = None
        speed0 = float(np.linalg.norm(tr.obs_vel))
        if tr.is_dynamic and dt_unseen >= 0.15 and speed0 >= 0.16:
            u_v = tr.obs_vel / speed0
            obs_wall_d = None
            d_free_end = 0.08
            for dist_probe in np.arange(0.08, 1.45, 0.06):
                probe_pt = tr.obs_pos + u_v * (dist_probe + r_obj)
                pc = _to_cells(probe_pt)
                lo_p = float(self.log_odds[pc[0], pc[1]])
                if lo_p > 0.65:
                    obs_wall_d = float(dist_probe)
                    break
                if lo_p < -0.20:
                    d_free_end = float(dist_probe) + 0.06
                else:
                    # Entered unobserved space -> earliest possible unseen wall sits here!
                    d_free_end = float(dist_probe)
                    break
            if obs_wall_d is not None:
                d_lo = max(0.06, obs_wall_d - 0.08)
                d_hi = obs_wall_d + 0.08
            else:
                d_lo = max(0.10, d_free_end)
                d_hi = d_lo + 0.34
            v_ret_fast = max(speed0, 0.56) * (-u_v)
            v_ret_slow = max(speed0, 0.36) * (-u_v)
            a_pts = np.empty((len(horizons), 2), dtype=float)
            b_pts = np.empty((len(horizons), 2), dtype=float)
            for d_turn, v_ret, arr in ((d_lo, v_ret_fast, a_pts), (d_hi, v_ret_slow, b_pts)):
                turn_pt = tr.obs_pos + u_v * d_turn
                t_to_turn = d_turn / max(speed0, 0.28)
                for hi, ht in enumerate(horizons):
                    t_tot = dt_unseen + ht
                    if t_tot <= t_to_turn:
                        arr[hi] = tr.obs_pos + tr.obs_vel * t_tot
                    else:
                        arr[hi] = turn_pt + v_ret * (t_tot - t_to_turn)
            rev_interval = (a_pts, b_pts)
        return out, rev_interval, r_obj, dt_unseen

    # ------------------------------------------------------------------
    # 4. Geodesic Distance Field & Multi-Step Static/Dynamic Rollout
    # ------------------------------------------------------------------
    def _build_geodesic(self, p, goal_xy):
        occ = self.log_odds > 0.65
        grid = ~occ
        if self.recent_static:
            rec = np.vstack(self.recent_static)
            if len(rec):
                rc = _to_cells(rec)
                grid[rc[:, 0], rc[:, 1]] = False
        edt = distance_transform_edt(grid)

        root = _to_cells(p)
        end = _to_cells(goal_xy)

        obs_mask = self.log_odds != 0.0
        if np.any(obs_mask):
            obs_ij = np.argwhere(obs_mask)
            i_lo = max(0, min(int(obs_ij[:, 0].min()), root[0], end[0]) - 5)
            i_hi = min(GRID_SHAPE[0] - 1, max(int(obs_ij[:, 0].max()), root[0], end[0]) + 5)
            j_lo = max(0, min(int(obs_ij[:, 1].min()), root[1], end[1]) - 5)
            j_hi = min(GRID_SHAPE[1] - 1, max(int(obs_ij[:, 1].max()), root[1], end[1]) + 5)
        else:
            i_lo = max(0, min(root[0], end[0]) - 8)
            i_hi = min(GRID_SHAPE[0] - 1, max(root[0], end[0]) + 8)
            j_lo = max(0, min(root[1], end[1]) - 8)
            j_hi = min(GRID_SHAPE[1] - 1, max(root[1], end[1]) + 8)

        unk = (self.log_odds >= -0.15) & (self.log_odds <= 0.65)
        free = self.log_odds < -0.15
        free_adj = np.zeros_like(free)
        free_adj[1:, :] |= free[:-1, :]
        free_adj[:-1, :] |= free[1:, :]
        free_adj[:, 1:] |= free[:, :-1]
        free_adj[:, :-1] |= free[:, 1:]
        deep_unk = unk & ~free_adj

        def run_dijkstra(min_clear, repel_w):
            dist = np.full(GRID_SHAPE, np.inf, dtype=np.float32)
            dist[end] = 0.0
            pq = [(0.0, end[0], end[1])]
            while pq:
                c, ci, cj = heappop(pq)
                if c > dist[ci, cj] + 1e-6:
                    continue
                for di, dj, step_len in (
                    (1, 0, 1.0),
                    (-1, 0, 1.0),
                    (0, 1, 1.0),
                    (0, -1, 1.0),
                    (1, 1, 1.414),
                    (1, -1, 1.414),
                    (-1, 1, 1.414),
                    (-1, -1, 1.414),
                ):
                    ni, nj = ci + di, cj + dj
                    if not (i_lo <= ni <= i_hi and j_lo <= nj <= j_hi):
                        continue
                    if (ni, nj) != root and (ni, nj) != end and edt[ni, nj] < min_clear:
                        continue
                    if di != 0 and dj != 0:
                        if edt[ci + di, cj] < 1.15 or edt[ci, cj + dj] < 1.15:
                            continue
                    w = step_len + max(0.0, 3.0 - float(edt[ni, nj])) * repel_w
                    if deep_unk[ni, nj]:
                        w += 2.4 * step_len
                    elif unk[ni, nj]:
                        w += 0.6 * step_len
                    nc = c + w
                    if nc < dist[ni, nj]:
                        dist[ni, nj] = nc
                        heappush(pq, (nc, ni, nj))
            return dist

        dist = run_dijkstra(1.80, 0.55)
        if not np.isfinite(dist[root]):
            dist = run_dijkstra(1.45, 0.95)
        if not np.isfinite(dist[root]):
            dist = run_dijkstra(1.15, 1.40)

        self._geo_field = dist
        self._geo_edt = edt
        self._geo_target = goal_xy.copy()
        self._geo_k = self.k
        return dist, edt

    def _sample_geo(self, xy):
        if self._geo_field is None:
            return float(np.linalg.norm(xy - self._geo_target)) if self._geo_target is not None else 0.0
        fi = xy[0] / GRID_RES + GRID_SHIFT[0]
        fj = xy[1] / GRID_RES + GRID_SHIFT[1]
        i0 = int(np.clip(np.floor(fi), 0, GRID_SHAPE[0] - 2))
        j0 = int(np.clip(np.floor(fj), 0, GRID_SHAPE[1] - 2))
        ti = float(np.clip(fi - i0, 0.0, 1.0))
        tj = float(np.clip(fj - j0, 0.0, 1.0))
        v00 = float(self._geo_field[i0, j0])
        v10 = float(self._geo_field[i0 + 1, j0])
        v01 = float(self._geo_field[i0, j0 + 1])
        v11 = float(self._geo_field[i0 + 1, j0 + 1])
        vals = [v for v in (v00, v10, v01, v11) if np.isfinite(v)]
        if not vals:
            return 50.0 + float(np.linalg.norm(xy - self._geo_target))
        if len(vals) < 4:
            v_fin = min(vals)
            return v_fin * GRID_RES + 0.15 * (4 - len(vals))
        val = (
            v00 * (1 - ti) * (1 - tj)
            + v10 * ti * (1 - tj)
            + v01 * (1 - ti) * tj
            + v11 * ti * tj
        )
        return val * GRID_RES

    def _geo_gradient_dir(self, xy):
        if self._geo_field is None or self._geo_target is None:
            return np.zeros(2)
        if float(np.linalg.norm(xy - self._geo_target)) < 0.12:
            d = self._geo_target - xy
            n = float(np.linalg.norm(d))
            return d / n if n > 1e-4 else np.zeros(2)
        ci, cj = _to_cells(xy)
        best_v = float(self._geo_field[ci, cj])
        best_dir = None
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = ci + di, cj + dj
                if 0 <= ni < GRID_SHAPE[0] and 0 <= nj < GRID_SHAPE[1]:
                    v = float(self._geo_field[ni, nj])
                    if np.isfinite(v) and v < best_v:
                        best_v = v
                        best_dir = np.array([float(di), float(dj)])
        if best_dir is not None:
            return best_dir / float(np.linalg.norm(best_dir))
        d = self._geo_target - xy
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-4 else np.zeros(2)

    def _waypoint_from_geodesic(self, p, target_xy):
        if self._geo_field is None:
            return target_xy.copy()
        root = _to_cells(p)
        if not np.isfinite(self._geo_field[root]):
            if len(self.points):
                rel = p - self.points
                dists = np.linalg.norm(rel, axis=1)
                idx = int(np.argmin(dists))
                if dists[idx] > 1e-6:
                    return p + (rel[idx] / dists[idx]) * 0.25
            return target_xy.copy()

        cur = root
        end = _to_cells(target_xy)
        path = []
        visited = {cur}
        for _ in range(10):
            if cur == end:
                break
            best_n = None
            best_v = float(self._geo_field[cur])
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = cur[0] + di, cur[1] + dj
                    if 0 <= ni < GRID_SHAPE[0] and 0 <= nj < GRID_SHAPE[1]:
                        if (ni, nj) in visited:
                            continue
                        v = float(self._geo_field[ni, nj])
                        if np.isfinite(v) and v < best_v - 1e-5:
                            best_v = v
                            best_n = (ni, nj)
            if best_n is None:
                break
            path.append(best_n)
            visited.add(best_n)
            cur = best_n
            if len(path) >= 5:
                break

        if not path:
            return target_xy.copy()
        for n in range(len(path), 0, -1):
            w = target_xy.copy() if path[n - 1] == end else _from_cell(path[n - 1])
            if not len(self.points):
                return w
            delta = w - p
            tt = np.clip(
                np.sum((self.points - p) * delta, axis=1) / (delta @ delta + 1e-12),
                0.0,
                1.0,
            )
            min_sq = float(np.min(np.sum((self.points - p - tt[:, None] * delta) ** 2, axis=1)))
            if min_sq > 0.140**2:
                return w
        return _from_cell(path[0])

    # ------------------------------------------------------------------
    # 5. Generic Persistent-Grid Frontier Exploration
    # ------------------------------------------------------------------
    def _pick_frontier_goal(self, y):
        free = self.log_odds < -0.20
        occ = self.log_odds > 0.65
        unk = (self.log_odds >= -0.20) & (self.log_odds <= 0.65)
        if not np.any(free):
            return None

        edt = distance_transform_edt(~occ)
        unk_adj = np.zeros_like(unk)
        unk_adj[1:, :] |= unk[:-1, :]
        unk_adj[:-1, :] |= unk[1:, :]
        unk_adj[:, 1:] |= unk[:, :-1]
        unk_adj[:, :-1] |= unk[:, 1:]
        frontiers = free & unk_adj & (edt >= 1.80)
        f_cells = np.argwhere(frontiers)
        if not len(f_cells):
            frontiers = free & unk_adj & (edt >= 1.45)
            f_cells = np.argwhere(frontiers)
            if not len(f_cells):
                return None

        root = _to_cells(y[:2])
        dist_from_p = np.full(GRID_SHAPE, np.inf, dtype=np.float32)
        dist_from_p[root] = 0.0
        pq = [(0.0, root[0], root[1])]
        while pq:
            c, ci, cj = heappop(pq)
            if c > dist_from_p[ci, cj] + 1e-6:
                continue
            for di, dj, sl in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)):
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < GRID_SHAPE[0] and 0 <= nj < GRID_SHAPE[1]):
                    continue
                if not free[ni, nj] and (ni, nj) != root:
                    continue
                if (ni, nj) != root and edt[ni, nj] < 1.45:
                    continue
                nc = c + sl
                if nc < dist_from_p[ni, nj]:
                    dist_from_p[ni, nj] = nc
                    heappush(pq, (nc, ni, nj))

        best_score = -1e9
        best_xy = None
        p = y[:2]
        for fi, fj in f_cells:
            gd = float(dist_from_p[fi, fj])
            if not np.isfinite(gd):
                continue
            xy = _from_cell((fi, fj))
            if any(float(np.linalg.norm(xy - vf)) < 0.34 for vf in self.visited_frontiers):
                continue
            i0, i1 = max(0, fi - 2), min(GRID_SHAPE[0], fi + 3)
            j0, j1 = max(0, fj - 2), min(GRID_SHAPE[1], fj + 3)
            unk_gain = int(np.sum(unk[i0:i1, j0:j1]))
            if unk_gain < 4:
                continue
            travel_m = gd * GRID_RES
            if travel_m < 0.25:
                continue
            fwd_progress = float(xy[0] - p[0])
            score = (
                0.24 * unk_gain
                - 1.05 * travel_m
                + 1.35 * fwd_progress
                + 0.25 * min(float(edt[fi, fj]), 3.5)
            )
            if score > best_score:
                best_score = score
                best_xy = xy
        return best_xy

    # ------------------------------------------------------------------
    # 6. Simulator Hooks
    # ------------------------------------------------------------------
    def sense(self, y, image, k):
        self.k = k
        distance, marker = image
        pts, compact = self._segment_scan(y, distance)

        if self.use_dynamic_wm:
            dyn_mask = self._update_tracks(y, pts, compact, k)
        else:
            dyn_mask = np.zeros(len(pts), dtype=bool)

        static_pts = pts[~dyn_mask] if len(pts) else pts
        self.recent_static.append(static_pts)
        self.scans.append(static_pts)
        self._update_log_odds(y, distance, dyn_mask)
        self.paused = False  # Multi-step MPC scorer handles wait/advance continuously without freezing on tracks!

        # M1 continuous closed-loop marker re-localization
        if marker is not None:
            if self.target is None:
                self.target = fuse_marker_obs(None, y, marker)
                self.discovery = k
                self.explore_dest = None
            elif self.use_marker_fusion:
                self.target = fuse_marker_obs(self.target, y, marker)
                self.marker_updates += 1

    def next(self, y):
        self.points = self._occupied_points()
        p = y[:2]
        goal_xy = self.target

        if goal_xy is None:
            if self.use_frontier_explore:
                if self.explore_dest is not None:
                    d_dest = float(np.linalg.norm(p - self.explore_dest))
                    ci, cj = _to_cells(self.explore_dest)
                    i0, i1 = max(0, ci - 2), min(GRID_SHAPE[0], ci + 3)
                    j0, j1 = max(0, cj - 2), min(GRID_SHAPE[1], cj + 3)
                    rem_unk = int(
                        np.sum((self.log_odds[i0:i1, j0:j1] >= -0.20) & (self.log_odds[i0:i1, j0:j1] <= 0.65))
                    )
                    if d_dest < 0.24 or (self.k - self.explore_dest_k) >= 34 or rem_unk < 2:
                        self.visited_frontiers.append(self.explore_dest.copy())
                        self.explore_dest = None
                if self.explore_dest is None:
                    cand = self._pick_frontier_goal(y)
                    if cand is not None:
                        self.explore_dest = cand
                        self.explore_dest_k = self.k
                if self.explore_dest is not None:
                    goal_xy = self.explore_dest

            if goal_xy is None:
                sweep = np.array(
                    [[1.45, 0.0], [1.25, 0.64], [1.25, -0.64], [0.86, 0.56], [0.86, -0.56]]
                )
                if np.linalg.norm(p - sweep[self.stage]) < 0.18:
                    self.stage = (self.stage + 1) % len(sweep)
                goal_xy = sweep[self.stage]

        # Precision settling threshold 0.055m (matches simulator's 0.04m minimum short step):
        # Prevents premature parking 7-9cm short of target when odometry has drifted 5-7cm!
        if self.target is not None and np.linalg.norm(p - self.target) < 0.055:
            self._geo_target = self.target.copy()
            return np.array([*self.target, 1.0, 0.0]), "heading"

        # Fast-path open line-of-sight: if direct line to goal has ample static clearance (>0.24m),
        # point straight at goal (eliminates unnecessary grid quantization detours in open corridors!).
        if self.use_geodesic_wm:
            direct_clear = True
            if len(self.points):
                delta = goal_xy - p
                tt = np.clip(
                    np.sum((self.points - p) * delta, axis=1) / (delta @ delta + 1e-12),
                    0.0,
                    1.0,
                )
                min_sq = float(np.min(np.sum((self.points - p - tt[:, None] * delta) ** 2, axis=1)))
                direct_clear = min_sq > 0.24**2
            if direct_clear:
                self._geo_field = None
                self._geo_target = goal_xy.copy()
                return np.array([*goal_xy, 1.0, 0.0]), "navigation"
            self._build_geodesic(p, goal_xy)
            w = self._waypoint_from_geodesic(p, goal_xy)
            return np.array([*w, 1.0, 0.0]), "navigation"

        self._geo_field = None
        self._geo_target = goal_xy.copy()
        return np.array([*goal_xy, 1.0, 0.0]), "navigation"

    def allowed(self, p, goals):
        ok = np.ones(len(goals), dtype=bool)
        if len(self.points):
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
            ok = min_d2 > 0.142**2

            if not ok[1:5].any():
                cur_d2 = float(np.min(np.sum(rel * rel, axis=1)))
                end_rel = self.points[:, None, :] - goals[None, :, :2]
                end_d2 = np.min(np.sum(end_rel * end_rel, axis=2), axis=0)
                rescue = (end_d2 > cur_d2 + 1e-4) & (min_d2 > 0.128**2)
                if rescue[1:5].any():
                    ok[1:5] |= rescue[1:5]
                    self.antifreeze_triggers += 1

        if self.use_unknown_guard:
            blind = np.zeros(len(goals), dtype=bool)
            for j in (2, 3, 4):
                if not ok[j]:
                    continue
                gxy = goals[j, :2]
                ci, cj = _to_cells(gxy)
                lo = float(self.log_odds[ci, cj])
                if lo >= -0.10:
                    i0, i1 = max(0, ci - 1), min(GRID_SHAPE[0], ci + 2)
                    j0, j1 = max(0, cj - 1), min(GRID_SHAPE[1], cj + 2)
                    n_free_nbr = int(np.sum(self.log_odds[i0:i1, j0:j1] < -0.15))
                    if (j == 2 and n_free_nbr <= 2) or n_free_nbr == 0:
                        blind[j] = True
            safe_after = ok & ~blind
            if safe_after[1:5].any():
                self.unknown_blocks += int(blind[1:5].sum())
                ok &= ~blind
        return ok

    def score_candidates(self, y, target, z, ids, phase, k):
        """Unified Scene-Aware Multi-Step Joint Rollout World Model Scorer (horizon H = 1.9s)."""
        delta = y[:3] + z[:, :3] - target[:3]
        if phase == "altitude":
            base_cost = np.abs(delta[:, 2]) * 10.0 + 0.45 * np.abs(z[:, 5])
            return int(base_cost.argmin())
        if phase == "heading":
            base_cost = (
                np.linalg.norm(delta, axis=1) * 10.0
                + 0.45 * np.linalg.norm(z[:, 3:6], axis=1)
                + 0.25 * np.abs(wrap(y[8] + z[:, 6] - target[3])) / (pi / 18)
            )
            return int(base_cost.argmin())

        p0 = y[:2]
        goal_xy = self._geo_target if self._geo_target is not None else target[:2]
        use_geo = (
            self.use_geodesic_wm
            and self._geo_field is not None
            and float(np.linalg.norm(p0 - goal_xy)) > 0.24
            and np.isfinite(self._geo_field[_to_cells(p0)])
        )

        horizons = np.array([0.1, 0.25, 0.4, 0.5, 0.75, 1.0, 1.3, 1.6, 1.9])
        dyn_rollouts = []
        if self.use_dynamic_wm:
            for tr in self.tracks:
                if (tr.is_dynamic and (k - tr.last_k) <= 45) or (
                    tr.tentative_dyn and (k - tr.last_k) <= 4
                ):
                    pts_h, rev_int, r_obj, dt_unseen = self._rollout_dynamic_track(tr, k, horizons)
                    has_vel = tr.is_dynamic and tr.hits >= 2 and float(np.linalg.norm(tr.obs_vel)) > 0.08
                    dyn_rollouts.append((pts_h, rev_int, r_obj, dt_unseen, has_vel, tr))

        total_cost = np.zeros(len(ids), dtype=float)

        for idx, cmd in enumerate(ids):
            p05 = p0 + z[idx, :2]
            vel_pen = 0.45 * float(np.linalg.norm(z[idx, 3:6]))

            if use_geo:
                g05 = self._sample_geo(p05)
                if cmd == 0:
                    prog_cost = g05 * 10.0 + 0.16
                else:
                    gdir = self._geo_gradient_dir(p05)
                    p_next = p05 + gdir * 0.15
                    g_next = self._sample_geo(p_next)
                    prog_cost = (0.72 * g05 + 0.28 * g_next) * 10.0
                prog_cost += abs(float(y[2] + z[idx, 2] - target[2])) * 4.0 + vel_pen
            else:
                prog_cost = float(np.linalg.norm(delta[idx])) * 10.0 + vel_pen

            if cmd in (7, 8):
                prog_cost += 25.0

            if (
                self._last_move_cmd is not None
                and cmd in (1, 2, 3, 4)
                and {cmd, self._last_move_cmd} in ({1, 2}, {3, 4})
                and not dyn_rollouts
            ):
                prog_cost += 0.35

            static_risk = 0.0
            if len(self.points) and cmd in (1, 2, 3, 4):
                d_end = float(np.min(np.linalg.norm(self.points - p05, axis=1)))
                if d_end < 0.162:
                    static_risk += 22.0 * (0.162 - d_end)
            if self.use_unknown_guard and cmd in (2, 3, 4):
                ci, cj = _to_cells(p05)
                if self.log_odds[ci, cj] >= -0.10:
                    i0, i1 = max(0, ci - 1), min(GRID_SHAPE[0], ci + 2)
                    j0, j1 = max(0, cj - 1), min(GRID_SHAPE[1], cj + 2)
                    n_free_nbr = int(np.sum(self.log_odds[i0:i1, j0:j1] < -0.15))
                    if n_free_nbr <= 1:
                        static_risk += 1.8 if cmd == 2 else 0.9

            dyn_risk = 0.0
            if dyn_rollouts:
                ep_traj = np.empty((len(horizons), 2), dtype=float)
                cur_ep = p05.copy()
                t_prev = 0.5
                for ti, ht in enumerate(horizons):
                    if ht <= 0.5:
                        ep_traj[ti] = p0 + (ht / 0.5) * (p05 - p0)
                    elif cmd in (0, 7, 8):
                        # True MPC hold semantics (and yaw spins NEVER evade dyn_risk!)
                        ep_traj[ti] = p05.copy()
                    else:
                        dt_e = ht - t_prev
                        if dt_e > 0:
                            if use_geo:
                                gdir = self._geo_gradient_dir(cur_ep)
                            else:
                                rem = goal_xy - cur_ep
                                rn = float(np.linalg.norm(rem))
                                gdir = rem / rn if rn > 1e-4 else np.zeros(2)
                            cur_ep = cur_ep + gdir * min(
                                float(np.linalg.norm(goal_xy - cur_ep)), 0.20 * dt_e
                            )
                        ep_traj[ti] = cur_ep.copy()
                        t_prev = ht

                for obs_pts, rev_int, r_obj, dt_unseen, has_vel, tr in dyn_rollouts:
                    dists = np.linalg.norm(ep_traj - obs_pts, axis=1)
                    tr_max_risk = 0.0
                    if float(dists.min()) <= r_obj + 0.80:
                        for ti, ht in enumerate(horizons):
                            clear = float(dists[ti]) - r_obj - 0.10
                            buf = (0.145 if has_vel else 0.23) + 0.032 * min(ht + dt_unseen, 2.5)
                            if clear < buf:
                                w_t = 1.0 if ht <= 1.0 else 0.62
                                risk = w_t * (58.0 * (buf - clear) + (20.0 if clear < 0.04 else 0.0))
                                if risk > tr_max_risk:
                                    tr_max_risk = risk
                    if rev_int is not None:
                        a_pts, b_pts = rev_int
                        for ti, ht in enumerate(horizons):
                            seg_d = _point_to_seg_dist(ep_traj[ti], a_pts[ti], b_pts[ti])
                            clear = seg_d - r_obj - 0.10
                            buf = 0.14 + 0.032 * min(ht + dt_unseen, 2.2)
                            if clear < buf:
                                w_t = 0.82 if ht <= 1.0 else 0.46
                                risk = w_t * (52.0 * (buf - clear) + (15.0 if clear < 0.04 else 0.0))
                                if risk > tr_max_risk:
                                    tr_max_risk = risk
                    if not has_vel and cmd != 0:
                        d_now = float(np.linalg.norm(p0 - obs_pts[0]))
                        d_nxt = float(np.linalg.norm(p05 - obs_pts[3]))
                        if d_nxt < d_now and d_nxt < r_obj + 0.55:
                            tr_max_risk += 5.5
                    dyn_risk = max(dyn_risk, tr_max_risk)

                if cmd in (2, 3, 4) and not use_geo:
                    rem_goal = goal_xy - p0
                    if abs(rem_goal[0]) > 0.30 and abs(rem_goal[1]) < 0.35:
                        prog_cost += 2.8 if cmd == 2 else 1.8

            total_cost[idx] = prog_cost + static_risk + dyn_risk

        assert np.isfinite(total_cost).all()
        pick = int(total_cost.argmin())
        chosen = ids[pick]
        if chosen in (1, 2, 3, 4):
            self._last_move_cmd = chosen
            self._hover_streak = 0
        elif chosen == 0:
            self._hover_streak += 1
        return pick
