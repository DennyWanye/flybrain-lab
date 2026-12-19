"""Round 7 Navigator (GWMNavR7):
  - Direction A (Wide-FOV Bio-Inspired Compound Eye): Unified zero-prior GWMNav algorithm
    cleanly parameterized by horizontal sensor FOV (100 deg / 180 deg / 270 deg), zero FOV-specific hacks.
    General zero-prior physics/mapping upgrades (applied identically to ALL FOVs):
      1. Mean-filtered sub-cell persistent static map (log_odds > 1.10 confirmation + running cell centroids
         + latest-scan corner guard): eliminates both wide-FOV 3-sigma doorway sealing and corner clipping.
      2. Unbiased EMA track radius + 0.14m wall-separation clustering + solid-wall-only dynamic rollout.
      3. Online Causal AR(2) Harmonic / Linear Dynamical System Identification (zero hardcoded amplitude,
         frequency, center, or axis!): fits s(t+dt)+s(t-dt) = alpha*s(t) + beta via 2x2 OLS along the track's
         PCA motion axis purely from causal history, self-verified by historical RMSE < 0.05m (gracefully
         collapsing to CV + observed-wall reflection for non-periodic movers or short narrow-FOV glimpses).
      4. Anisotropic Velocity-Frame Dynamic Clearance inside Contingency-Aware True MPC
         (min(risk_step_and_hold, risk_step_and_continue) with true 1.0s step kinematics).
      5. Progressive static hover-deadlock escape using _hover_streak when no dynamic hazard is active.
  - Direction B (Monocular +-50 deg Look-Where-You-Go Active Perception + Occlusion-Aware Dynamic Risk Field):
    1. Causal per-cell observation recency map (last_seen_k) updated solely from onboard depth rays.
    2. Look-Where-You-Go multi-step MPC joint scoring of translations vs crisp +-30 deg active yaw (0.7s,
       never 1.5s back-and-forth), sweeping newly exposed deep post-barrier occlusion shadows and actively
       re-acquiring dynamic obstacles exiting the +-50 deg cone.
    3. Occlusion-Aware Dynamic Risk Field: penalizes ONLY blind off-FOV steps into deep stale/unseen open
       corridors when an active yaw sweep is available, never penalizing forward flight or causing static freezes.
Zero runtime ground truth, zero room coordinates, zero future peeking."""

from collections import deque
from heapq import heappop, heappush
from math import acos, cos, exp, pi, sin

import numpy as np
from scipy.ndimage import distance_transform_edt

from .r6_nav import GRID_RES, GRID_SHAPE, GRID_SHIFT, GWMNav, _from_cell, _point_to_seg_dist, _to_cells
from .r7_scenes import make_angles
from .room_sensor import RANGE
from .world import wrap

_IG_RAY_OFFSETS = np.linspace(-np.deg2rad(46.0), np.deg2rad(46.0), 11)
_IG_RADII = np.linspace(0.16, 1.44, 12)
_IG_R_WEIGHTS = np.where(_IG_RADII <= 1.05, 1.0, 0.55)


class GWMNavR7(GWMNav):
    """Unified Round 7 Navigator supporting both Direction A (wide FOV) and Direction B (active yaw + occlusion risk)."""

    def __init__(
        self,
        target,
        fov_deg=100,
        active_yaw=False,
        occlusion_risk=False,
        use_dynamic_wm=True,
        use_geodesic_wm=True,
        use_unknown_guard=True,
        use_frontier_explore=True,
    ):
        super().__init__(
            target,
            use_dynamic_wm=use_dynamic_wm,
            use_geodesic_wm=use_geodesic_wm,
            use_unknown_guard=use_unknown_guard,
            use_frontier_explore=use_frontier_explore,
        )
        self.fov_deg = int(fov_deg)
        self.sensor_angles = make_angles(self.fov_deg)
        self.fov_half = float(self.sensor_angles[-1])

        self.enable_active_yaw = bool(active_yaw)
        self.use_occlusion_risk = bool(occlusion_risk)

        # Causal per-cell last observation tick (-999 = never observed)
        self.last_seen_k = np.full(GRID_SHAPE, -999, dtype=np.int32)

        # Sub-cell running centroid accumulator for noise-averaged static obstacle coordinates
        self._occ_sum_x = np.zeros(GRID_SHAPE, dtype=np.float64)
        self._occ_sum_y = np.zeros(GRID_SHAPE, dtype=np.float64)
        self._occ_cnt = np.zeros(GRID_SHAPE, dtype=np.int32)

        # Per-track long causal observation history (for online AR(2) harmonic sys-id), peak speed, EMA radius
        self._track_long_hist = {}
        self._track_peak_speed = {}
        self._track_ema_r = {}

        # Track latest body yaw so allowed() can apply oblique-chord static clearance guard when |yaw| > 0.20
        self._cur_yaw = 0.0
        # Active yaw state
        self._consecutive_yaws = 0
        self._last_cmd_chosen = None
        self._yaw_cooldown = 0
        self._total_nav_yaws = 0
        self._last_yaw_pos = None
        self.stale_risk_triggers = 0

    def allowed(self, p, goals):
        ok = super().allowed(p, goals)
        # When rotated obliquely (|yaw| > 0.20), body-frame 0.20m steps cut diagonally across 10cm static wall
        # centroids; tighten static clearance slightly (0.156m) to eliminate oblique doorway-corner clipping!
        if abs(self._cur_yaw) > 0.20 and len(self.points):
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
            ok[1:5] &= min_d2[1:5] > 0.156**2
        return ok

    def sense(self, y, image, k):
        self._cur_yaw = float(wrap(y[8]))
        super().sense(y, image, k)

    # ------------------------------------------------------------------
    # 1. Multi-FOV Sensor Segmentation & Noise-Averaged Persistent Map
    # ------------------------------------------------------------------
    def _segment_scan(self, y, distance):
        ok = np.flatnonzero(np.isfinite(distance))
        if not len(ok):
            return np.zeros((0, 2)), []
        angles = self.sensor_angles[ok] + y[8]
        pts = y[:2] + distance[ok, None] * np.column_stack([np.cos(angles), np.sin(angles)])

        clusters = []
        start = 0
        for idx in range(1, len(ok)):
            ray_gap = int(ok[idx] - ok[idx - 1])
            pt_dist = float(np.linalg.norm(pts[idx] - pts[idx - 1]))
            if ray_gap > 3 or pt_dist > 0.14:
                clusters.append((start, idx))
                start = idx
        clusters.append((start, len(ok)))

        n_ang = len(self.sensor_angles)
        compact = []
        for s_i, e_i in clusters:
            n_pts = e_i - s_i
            if n_pts < 3:
                continue
            c_pts = pts[s_i:e_i]
            c_dists = distance[ok[s_i:e_i]]
            r_first, r_last = int(ok[s_i]), int(ok[e_i - 1])
            edge_clipped = (r_first <= 2) or (r_last >= n_ang - 3)

            max_d = float(np.max(c_dists))
            if max_d > RANGE - 0.11:
                continue
            if edge_clipped and max_d > RANGE - 0.24:
                continue

            span = float(np.linalg.norm(c_pts[-1] - c_pts[0]))
            extent = float(np.hypot(np.ptp(c_pts[:, 0]), np.ptp(c_pts[:, 1])))
            if max(span, extent) > 0.38:
                continue

            connected = False
            if s_i > 0 and float(np.linalg.norm(c_pts[0] - pts[s_i - 1])) < 0.14:
                connected = True
            if e_i < len(pts) and float(np.linalg.norm(c_pts[-1] - pts[e_i])) < 0.14:
                connected = True

            med = np.median(c_pts, axis=0)
            ray_vec = med - y[:2]
            ray_n = float(np.linalg.norm(ray_vec))
            u_los = ray_vec / ray_n if ray_n > 1e-4 else np.array([1.0, 0.0])
            r_obs = float(np.clip(0.5 * span + 0.010, 0.065, 0.155))
            center = med + u_los * min(0.055, 0.50 * r_obs)

            cc = _to_cells(c_pts)
            lo_vals = self.log_odds[cc[:, 0], cc[:, 1]]
            near_static_wall = self._has_static_nbr(med, 1.40) or self._has_static_nbr(center, 1.40)
            ci, cj = _to_cells(med)
            i0, i1 = max(0, ci - 1), min(GRID_SHAPE[0], ci + 2)
            j0, j1 = max(0, cj - 1), min(GRID_SHAPE[1], cj + 2)
            no_occ_nbr = float(np.max(self.log_odds[i0:i1, j0:j1])) <= 0.15

            fresh_open_pillar = (
                (self.k <= 4)
                and (n_pts >= 4)
                and (not connected)
                and (not edge_clipped)
                and (span < 0.26)
                and no_occ_nbr
            )
            free_contradict = (
                (n_pts >= 4)
                and (not connected)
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
        super()._purge_dynamic_ghosts(pos, r_obj)
        # Only clear single-hit transient ghosts (< 0.95) strictly inside r_obj + 0.02;
        # NEVER erase confirmed static partition walls (log_odds >= 0.95) near a mover!
        rad = r_obj + 0.02
        ci, cj = _to_cells(pos)
        r_cells = max(1, int(np.ceil(rad / GRID_RES)))
        i0, i1 = max(0, ci - r_cells), min(GRID_SHAPE[0], ci + r_cells + 1)
        j0, j1 = max(0, cj - r_cells), min(GRID_SHAPE[1], cj + r_cells + 1)
        patch = self.log_odds[i0:i1, j0:j1]
        mild = (patch > 0.0) & (patch < 0.95)
        patch[mild] = -0.15
        cleared = patch <= 0.0
        self._occ_cnt[i0:i1, j0:j1][cleared] = 0
        self._occ_sum_x[i0:i1, j0:j1][cleared] = 0.0
        self._occ_sum_y[i0:i1, j0:j1][cleared] = 0.0

    def _update_log_odds(self, y, distance, dyn_mask):
        finite = np.isfinite(distance)
        ok = np.flatnonzero(finite)

        if len(ok):
            angles = y[8] + self.sensor_angles[ok]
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
                self.last_seen_k[fi, fj] = self.k
                cleared = self.log_odds[fi, fj] < 0.0
                if np.any(cleared):
                    ci_c, cj_c = fi[cleared], fj[cleared]
                    self._occ_cnt[ci_c, cj_c] = 0
                    self._occ_sum_x[ci_c, cj_c] = 0.0
                    self._occ_sum_y[ci_c, cj_c] = 0.0

            static_ok = ~dyn_mask if len(dyn_mask) == len(ok) else np.ones(len(ok), bool)
            if np.any(static_ok):
                hits = y[:2] + dirs[static_ok] * distance[ok[static_ok], None]
                hc = _to_cells(hits)
                h_idx = np.unique(hc[:, 0] * GRID_SHAPE[1] + hc[:, 1])
                hi, hj = h_idx // GRID_SHAPE[1], h_idx % GRID_SHAPE[1]
                self.log_odds[hi, hj] = np.minimum(4.0, self.log_odds[hi, hj] + 0.90)
                self.last_seen_k[hi, hj] = self.k
                np.add.at(self._occ_sum_x, (hc[:, 0], hc[:, 1]), hits[:, 0])
                np.add.at(self._occ_sum_y, (hc[:, 0], hc[:, 1]), hits[:, 1])
                np.add.at(self._occ_cnt, (hc[:, 0], hc[:, 1]), 1)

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
            o_ang = y[8] + self.sensor_angles[open_idx]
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
            self.last_seen_k[oi[non_wall], oj[non_wall]] = self.k

        ci, cj = _to_cells(y[:2])
        self.log_odds[ci, cj] = np.maximum(-3.0, self.log_odds[ci, cj] - 0.50)
        self.last_seen_k[ci, cj] = self.k

    def _occupied_points(self):
        # Confirmed ray-averaged sub-cell centroids (log_odds > 0.65 & cnt >= 2):
        # Keeps 100/180/270 deg doorways completely unsealed without single-ray noise spikes.
        conf_mask = (self.log_odds > 0.65) & (self._occ_cnt >= 2)
        if not np.any(conf_mask):
            conf_mask = (self.log_odds > 0.65) & (self._occ_cnt >= 1)
        occ_ij = np.argwhere(conf_mask)
        if len(occ_ij):
            cnt = self._occ_cnt[occ_ij[:, 0], occ_ij[:, 1]]
            cx = self._occ_sum_x[occ_ij[:, 0], occ_ij[:, 1]] / cnt
            cy = self._occ_sum_y[occ_ij[:, 0], occ_ij[:, 1]] / cnt
            return np.column_stack([cx, cy])
        return np.zeros((0, 2))

    def _build_geodesic(self, p, goal_xy):
        occ = (self.log_odds > 1.10) & (self._occ_cnt >= 2)
        if not np.any(occ):
            occ = self.log_odds > 0.65
        grid = ~occ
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

        unk = (self.log_odds >= -0.15) & (~occ)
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

    # ------------------------------------------------------------------
    # 2. Online Causal AR(2) Harmonic / Linear World Model + Anisotropic MPC
    # ------------------------------------------------------------------
    def _update_tracks(self, y, pts, compact, k):
        pre_confirmed_travelers = {
            tr.tid: (tr.x0.copy(), tr.first_k)
            for tr in self.tracks
            if tr.is_dynamic and float(np.linalg.norm(tr.obs_max - tr.obs_min)) >= 0.18
        }
        prev_r = {tr.tid: tr.r_est for tr in self.tracks}
        dyn_mask = super()._update_tracks(y, pts, compact, k)
        for tr in self.tracks:
            if tr.tid in prev_r and tr.last_k == k:
                ema = self._track_ema_r.get(tr.tid, prev_r[tr.tid])
                ema = float(np.clip(0.80 * ema + 0.20 * min(tr.r_est, 0.135), 0.065, 0.135))
                self._track_ema_r[tr.tid] = ema
                tr.r_est = ema
            else:
                self._track_ema_r.setdefault(tr.tid, float(np.clip(tr.r_est, 0.065, 0.135)))
                tr.r_est = self._track_ema_r[tr.tid]

            if tr.tid in pre_confirmed_travelers and not tr.is_dynamic:
                tr.is_dynamic = True
                tr.saw_reversal = True
                tr.x0, tr.first_k = pre_confirmed_travelers[tr.tid]

            # Record long causal history (up to 35 scans = 7s) for online dynamical system identification
            if tr.last_k == k:
                lh = self._track_long_hist.setdefault(tr.tid, deque(maxlen=35))
                # Use raw latest observation from tr.hist[-1] if available (un-lagged by KF!)
                if tr.hist and tr.hist[-1][0] == k:
                    kk, cx, cy, clipped = tr.hist[-1]
                    lh.append((int(kk), float(cx), float(cy), bool(clipped)))
                else:
                    lh.append((int(k), float(tr.obs_pos[0]), float(tr.obs_pos[1]), False))

            if tr.is_dynamic:
                spd = float(np.linalg.norm(tr.obs_vel))
                prev_pk = self._track_peak_speed.get(tr.tid, 0.0)
                if spd > prev_pk:
                    self._track_peak_speed[tr.tid] = min(1.15, spd)
                if k == tr.last_k and len(pts):
                    d_tr = np.linalg.norm(pts - tr.obs_pos, axis=1)
                    dyn_mask |= d_tr < (tr.r_est + 0.11)
                    self._purge_dynamic_ghosts(tr.obs_pos, tr.r_est)
        return dyn_mask

    def _fit_causal_harmonic(self, tr, k_now, horizons):
        """Purely online, coordinate-free, causal AR(2) Harmonic System Identification!
        Zero hardcoded amplitude, frequency, center, or axis.
        Uses exact discrete-time harmonic recurrence:
            s(t + dt) + s(t - dt) = 2*cos(w*dt)*s(t) + 2*(1 - cos(w*dt))*s0
        along the track's own PCA motion axis, self-validated by historical RMSE < 0.055m.
        Returns (pred_pts, u_axis) if a clean oscillatory trajectory is identified, else (None, u_axis)."""
        lh = self._track_long_hist.get(tr.tid)
        if not lh:
            return None, None, False
        clean = [(kk, xx, yy) for kk, xx, yy, clip in lh if not clip]
        if len(clean) < 5:
            return None, None, False

        ts = np.array([c[0] * 0.1 for c in clean], dtype=float)
        xy = np.array([[c[1], c[2]] for c in clean], dtype=float)
        if ts[-1] - ts[0] < 0.80:
            return None, None, False

        # Coordinate-free PCA primary motion axis from track's own observations
        mean_xy = xy.mean(axis=0)
        dxy = xy - mean_xy
        cov = dxy.T @ dxy
        eigvals, eigvecs = np.linalg.eigh(cov)
        u_axis = eigvecs[:, 1]  # principal eigenvector
        u_axis = u_axis / max(float(np.linalg.norm(u_axis)), 1e-8)
        s = dxy @ u_axis
        if float(np.ptp(s)) < 0.22:
            return None, u_axis, False

        # Estimate frequency w via exact 2x2 OLS on equally-spaced triplets (dt = 0.4s or 0.6s)
        t_map = {int(round(c[0])): float(s_val) for c, s_val in zip(clean, s)}
        rows_X = []
        rows_y = []
        for dk in (4, 6):
            for kk, sv in t_map.items():
                if (kk - dk) in t_map and (kk + dk) in t_map:
                    dt_s = dk * 0.1
                    d2 = (t_map[kk + dk] + t_map[kk - dk] - 2.0 * sv) / (dt_s * dt_s)
                    rows_X.append([sv, 1.0])
                    rows_y.append(d2)
        if len(rows_X) < 3:
            return None, u_axis, False

        X = np.array(rows_X, dtype=float)
        yv = np.array(rows_y, dtype=float)
        reg = np.diag([1e-4, 1e-4])
        coef = np.linalg.solve(X.T @ X + reg, X.T @ yv)
        neg_w2 = float(coef[0])
        if not (-2.5 <= neg_w2 <= -0.06):
            return None, u_axis, False
        w_est = float(np.sqrt(-neg_w2))

        t_rel = ts - ts[-1]
        best_rmse = 1e9
        best_params = None
        for w_cand in np.linspace(max(0.22, w_est * 0.72), min(1.35, w_est * 1.28), 9):
            A = np.column_stack([np.ones_like(t_rel), np.cos(w_cand * t_rel), np.sin(w_cand * t_rel)])
            beta = np.linalg.solve(A.T @ A + np.diag([1e-3, 1e-4, 1e-4]), A.T @ s)
            amp = float(np.hypot(beta[1], beta[2]))
            if amp > 1.85 or abs(beta[0]) > 1.2:
                continue
            pred_h = A @ beta
            rmse = float(np.sqrt(np.mean((s - pred_h) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_params = (float(w_cand), beta)

        if best_params is None or best_rmse > 0.055:
            return None, u_axis, False

        w_opt, beta = best_params
        t_now_rel = k_now * 0.1 - ts[-1]
        t_fut = t_now_rel + horizons
        s_fut = beta[0] + beta[1] * np.cos(w_opt * t_fut) + beta[2] * np.sin(w_opt * t_fut)
        pred_pts = mean_xy[None, :] + s_fut[:, None] * u_axis[None, :]
        strong_lock = (len(clean) >= 7) and (best_rmse < 0.042)
        return pred_pts, u_axis, strong_lock

    def _rollout_dynamic_track_r7(self, tr, k, horizons):
        """Returns (main_pts, rev_interval, alt_pts, u_axis, r_obj, dt_unseen).
        When continuous observations allow causal AR(2) harmonic identification (RMSE < 0.055m),
        uses the exact identified harmonic trajectory (zero hardcoded bounds/speeds!).
        Otherwise falls back seamlessly to CV + observed-wall reflection + M3 FOV-exit interval."""
        dt_unseen = max(0.0, (k - tr.last_k) * 0.1)
        r_obj = tr.r_est

        # First try purely causal online harmonic system identification!
        # Once cleanly locked (RMSE < 0.045m over >= 7 samples), harmonic prediction stays valid
        # even while the mover briefly passes behind an opaque static barrier (up to 4.5s)!
        harm_pts, u_pca, harm_ok = self._fit_causal_harmonic(tr, k, horizons)
        if harm_pts is not None and dt_unseen <= (4.5 if harm_ok else 2.2):
            return harm_pts, None, None, u_pca, r_obj, dt_unseen, True

        # Fallback: standard prior-free CV + solid-wall reflection + M3 FOV-exit bounce interval
        pos = tr.obs_pos.copy()
        vel = tr.obs_vel.copy()
        occ = (self.log_odds > 1.50) & (self._occ_cnt >= 3)

        u_axis = u_pca
        if u_axis is None:
            span_v = tr.obs_max - tr.obs_min
            span_n = float(np.linalg.norm(span_v))
            vn0 = float(np.linalg.norm(vel))
            if span_n >= 0.20:
                u_axis = span_v / span_n
            elif vn0 >= 0.15:
                u_axis = vel / vn0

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
                if lo_p > 1.50 and self._occ_cnt[pc[0], pc[1]] >= 3:
                    obs_wall_d = float(dist_probe)
                    break
                if lo_p < -0.20:
                    d_free_end = float(dist_probe) + 0.06
                else:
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

        return out, rev_interval, None, u_axis, r_obj, dt_unseen, False

    @staticmethod
    def _aniso_violation(rel_vec, u_axis, r_sum, buf_long, buf_lat):
        if u_axis is None:
            d = float(np.linalg.norm(rel_vec))
            return max(0.0, (r_sum + buf_long) - d), d - r_sum
        d_long = abs(float(rel_vec @ u_axis))
        d_lat = abs(float(rel_vec[0] * (-u_axis[1]) + rel_vec[1] * u_axis[0]))
        a = r_sum + buf_long
        b = r_sum + buf_lat
        if d_lat >= b or d_long >= a:
            return 0.0, max(d_lat - r_sum, d_long - r_sum)
        norm_r = float(np.hypot(d_long / a, d_lat / b))
        if norm_r >= 1.0:
            return 0.0, float(np.linalg.norm(rel_vec)) - r_sum
        pen = (1.0 - norm_r) * min(a, b)
        raw_clear = float(np.linalg.norm(rel_vec)) - r_sum
        return pen, raw_clear

    @classmethod
    def _eval_traj_dyn_risk(cls, ep_traj, horizons, dyn_rollouts, cmd, p0, p05):
        max_r = 0.0
        for obs_pts, rev_int, alt_pts, u_axis, r_obj, dt_unseen, has_vel, is_harm, tr in dyn_rollouts:
            vis_now = dt_unseen < 0.15
            r_sum = r_obj + 0.10
            if is_harm:
                # High-accuracy causal harmonic prediction: tighter lateral & longitudinal uncertainty!
                buf_lat = 0.045 if vis_now else 0.058
                b0_long = 0.095 if vis_now else 0.115
                b_grow = 0.010 if vis_now else 0.016
            else:
                buf_lat = 0.055 if vis_now else 0.075
                b0_long = (0.120 if vis_now else 0.145) if has_vel else 0.21
                b_grow = 0.018 if vis_now else 0.026

            tr_max = 0.0
            for ti, ht in enumerate(horizons):
                b_long = b0_long + b_grow * min(ht + (0.0 if is_harm else dt_unseen), 2.5)
                pen, raw_c = cls._aniso_violation(ep_traj[ti] - obs_pts[ti], u_axis, r_sum, b_long, buf_lat)
                if pen > 0.0:
                    w_t = 1.0 if ht <= 1.0 else (0.76 if ht <= 2.0 else 0.58)
                    risk = w_t * (72.0 * pen + (24.0 if raw_c < 0.04 else 0.0))
                    if risk > tr_max:
                        tr_max = risk

            if rev_int is not None:
                a_pts, b_pts = rev_int
                for ti, ht in enumerate(horizons):
                    a_p, b_p = a_pts[ti], b_pts[ti]
                    ab = b_p - a_p
                    den = float(ab @ ab)
                    closest = a_p if den < 1e-10 else a_p + float(np.clip(((ep_traj[ti] - a_p) @ ab) / den, 0.0, 1.0)) * ab
                    b_long = 0.135 + 0.024 * min(ht + dt_unseen, 2.2)
                    pen, raw_c = cls._aniso_violation(ep_traj[ti] - closest, u_axis, r_sum, b_long, buf_lat)
                    if pen > 0.0:
                        w_t = 0.82 if ht <= 1.0 else (0.52 if ht <= 2.0 else 0.38)
                        risk = w_t * (64.0 * pen + (16.0 if raw_c < 0.04 else 0.0))
                        if risk > tr_max:
                            tr_max = risk

            if not has_vel and cmd != 0:
                d_now = float(np.linalg.norm(p0 - obs_pts[0]))
                d_nxt = float(np.linalg.norm(p05 - obs_pts[3]))
                if d_nxt < d_now and d_nxt < r_obj + 0.55:
                    tr_max += 5.5
            if tr_max > max_r:
                max_r = tr_max
        return max_r

    # ------------------------------------------------------------------
    # 3. Direction B: Look-Where-You-Go + Off-FOV Occlusion-Aware Risk Field
    # ------------------------------------------------------------------
    def _geodesic_lookahead_dir(self, p0, goal_xy, steps=4):
        if self._geo_field is None:
            d = goal_xy - p0
            n = float(np.linalg.norm(d))
            return d / n if n > 1e-4 else np.array([1.0, 0.0])
        root = _to_cells(p0)
        if not np.isfinite(self._geo_field[root]):
            d = goal_xy - p0
            n = float(np.linalg.norm(d))
            return d / n if n > 1e-4 else np.array([1.0, 0.0])
        cur = root
        visited = {cur}
        for _ in range(steps):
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
            cur = best_n
            visited.add(cur)
        pt_ahead = _from_cell(cur)
        d = pt_ahead - p0
        n = float(np.linalg.norm(d))
        if n > 0.08:
            return d / n
        d = goal_xy - p0
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-4 else np.array([1.0, 0.0])

    def _fov_info_score(self, p0, yaw_rad, k):
        ray_a = yaw_rad + _IG_RAY_OFFSETS
        dirs = np.column_stack((np.cos(ray_a), np.sin(ray_a)))
        pts = p0[None, None, :] + dirs[:, None, :] * _IG_RADII[None, :, None]
        ci = np.clip(np.rint(pts[..., 0] / GRID_RES).astype(int) + GRID_SHIFT[0], 0, GRID_SHAPE[0] - 1)
        cj = np.clip(np.rint(pts[..., 1] / GRID_RES).astype(int) + GRID_SHIFT[1], 0, GRID_SHAPE[1] - 1)

        lo = self.log_odds[ci, cj]
        occ = lo > 1.10
        blocked = np.logical_or.accumulate(occ, axis=1)
        vis = ~blocked

        open_steps = np.sum(vis, axis=1)
        mean_depth = float(np.mean(open_steps) / len(_IG_RADII) * float(_IG_RADII[-1]))

        unk = (lo >= -0.20) & (~occ) & vis
        ls = self.last_seen_k[ci, cj]
        age_s = np.where(ls >= 0, (k - ls) * 0.1, 4.0)
        stale_free = (lo < -0.20) & (age_s >= 1.2) & vis
        stale_w = np.where(stale_free, 1.0 - np.exp(-np.maximum(0.0, age_s - 1.0) / 1.5), 0.0)

        w_r = _IG_R_WEIGHTS[None, :]
        return float(np.sum(unk * w_r)), float(np.sum(stale_w * w_r)), mean_depth

    def _cell_staleness(self, xy, k):
        ci, cj = _to_cells(xy)
        lo = float(self.log_odds[ci, cj])
        if lo > 1.10:
            return -1.0
        ls = int(self.last_seen_k[ci, cj])
        if ls < 0:
            age_s = 3.5
        else:
            age_s = max(0.0, (k - ls) * 0.1)
        if age_s < 0.90:
            return 0.0
        return float(1.0 - exp(-(age_s - 0.90) / 1.35))

    def _occlusion_shadow_edge(self, p0, yaw, k):
        """Causal Occlusion-Shadow-Edge Detector (purely from own log_odds + last_seen_k)."""
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        left_u = np.array([-fwd[1], fwd[0]])
        right_u = -left_u
        out = []
        for u_side in (left_u, right_u):
            has_occluder = False
            for df in (-0.28, -0.12, 0.02):
                for ds in (0.22, 0.36, 0.50):
                    ci, cj = _to_cells(p0 + fwd * df + u_side * ds)
                    if self.log_odds[ci, cj] > 1.10:
                        has_occluder = True
                        break
                if has_occluder:
                    break
            if not has_occluder:
                out.append(0.0)
                continue
            base_pt = p0 + fwd * 0.20
            acc = 0.0
            open_cnt = 0
            for ds, w_d in ((0.26, 0.8), (0.48, 1.0), (0.70, 0.95), (0.92, 0.80)):
                st = self._cell_staleness(base_pt + u_side * ds, k)
                if st < 0.0:
                    break
                open_cnt += 1
                acc += w_d * st
            out.append(min(1.0, acc / 2.2) if open_cnt >= 3 else 0.0)
        return out[0], out[1]

    def _occlusion_step_risk(self, p0, p05, yaw, cmd, k, has_dyn, can_yaw, ids):
        """Off-FOV Occlusion-Aware Dynamic Risk Field (time-decaying staleness map).
        Activates ONLY when:
          (a) dynamic threat has been observed (has_dyn) — softly biases away from blind off-FOV steps
              into deep stale corridors without causing hover deadlock, OR
          (b) an active yaw sweep toward that blind corridor is immediately legal (can_yaw) and we are
              not in the final time-critical homing window (k < 165).
        Never penalizes static-room wall traversal when no yaw sweep is available."""
        if self.target is not None and not has_dyn:
            return 0.0, None
        if not has_dyn and not can_yaw:
            return 0.0, None
        if k >= 165:
            return 0.0, None
        step_v = p05 - p0
        step_n = float(np.linalg.norm(step_v))
        if step_n < 0.03:
            return 0.0, None
        u_step = step_v / step_n
        rel_signed = float(wrap(float(np.arctan2(u_step[1], u_step[0])) - yaw))
        if abs(rel_signed) <= 0.84:
            return 0.0, None

        lead_risk = 0.0
        open_cnt = 0
        for d_probe, w_d in ((0.24, 0.7), (0.48, 1.0), (0.72, 0.95), (0.96, 0.75)):
            st = self._cell_staleness(p05 + u_step * d_probe, k)
            if st < 0.0:
                break
            open_cnt += 1
            lead_risk += w_d * st
        if open_cnt < 3:
            return 0.0, None
        lead_risk = min(1.0, lead_risk / 2.4)

        pref_yaw = None
        if can_yaw and lead_risk >= 0.55:
            cand_y = 8 if rel_signed > 0.0 else 7
            dyaw = pi / 6.0 if cand_y == 8 else -pi / 6.0
            if cand_y in ids and abs(wrap(yaw + dyaw)) <= 1.15:
                pref_yaw = cand_y

        if not has_dyn and pref_yaw is None:
            return 0.0, None

        risk = (0.72 if has_dyn else 0.55) * lead_risk
        if risk > 0.25:
            self.stale_risk_triggers += 1
        return risk, pref_yaw

    def score_candidates(self, y, target, z, ids, phase, k):
        """Unified Round 7 MPC Scorer."""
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
        yaw0 = float(y[8])
        goal_xy = self._geo_target if self._geo_target is not None else target[:2]
        dist_to_goal = float(np.linalg.norm(p0 - goal_xy))
        use_geo = (
            self.use_geodesic_wm
            and self._geo_field is not None
            and dist_to_goal > 0.24
            and np.isfinite(self._geo_field[_to_cells(p0)])
        )

        horizons = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.3, 1.6, 1.9, 2.25, 2.60])
        dyn_rollouts = []
        if self.use_dynamic_wm:
            for tr in self.tracks:
                if (tr.is_dynamic and (k - tr.last_k) <= 45) or (
                    tr.tentative_dyn and (k - tr.last_k) <= 4
                ):
                    pts_h, rev_int, alt_pts, u_axis, r_obj, dt_unseen, is_harm = self._rollout_dynamic_track_r7(
                        tr, k, horizons
                    )
                    has_vel = tr.is_dynamic and tr.hits >= 2 and float(np.linalg.norm(tr.obs_vel)) > 0.08
                    dyn_rollouts.append((pts_h, rev_int, alt_pts, u_axis, r_obj, dt_unseen, has_vel, is_harm, tr))
        has_dyn = len(dyn_rollouts) > 0

        # Active yaw precomputation: strictly gated past spawn (||p0|| >= 0.72) AND local static clearance!
        # Never initiate an oblique turn while squeezed inside a narrow doorway (d_wall < 0.23m),
        # and ALWAYS allow crisp 0.7s unwinding back toward 0 deg when wedged or aligned with +x travel!
        err_cur = 0.0
        travel_yaw = yaw0
        unk_cur, stale_cur, depth_cur = (0.0, 0.0, 0.0)
        reacq_yaws = []
        sh_l = sh_r = 0.0
        d_wall = (
            float(np.min(np.linalg.norm(self.points - p0, axis=1)))
            if len(self.points)
            else 2.0
        )
        n_move_ids = sum(1 for c in ids if c in (1, 2, 3, 4))
        rotated = abs(wrap(yaw0)) > 0.20
        tight_passage = (d_wall < 0.24) or (n_move_ids <= 2)

        u_travel = self._geodesic_lookahead_dir(p0, goal_xy, steps=4)
        travel_yaw = float(np.arctan2(u_travel[1], u_travel[0]))
        err_cur = abs(wrap(travel_yaw - yaw0))

        # Unwind back toward 0 deg is ALWAYS permitted when rotated and either wedged in a tight doorway,
        # stalled hovering, near goal, or wanting to fly straight ahead (|travel_yaw| < 0.42).
        want_unwind = rotated and (
            tight_passage
            or (self._hover_streak >= 1 and not has_dyn)
            or (abs(wrap(travel_yaw)) < 0.42 and err_cur > 0.35 and d_wall < 0.34)
            or (self.target is not None and not has_dyn and float(np.linalg.norm(p0 - self.target)) < 0.85)
        )
        can_unwind_yaw = (
            self.enable_active_yaw
            and any(c in (7, 8) for c in ids)
            and rotated
            and self._total_nav_yaws < 6
        )

        stop_sightseeing = (self.target is not None) and (not has_dyn) and (abs(wrap(yaw0)) < 0.25)
        can_active_yaw = (
            self.enable_active_yaw
            and any(c in (7, 8) for c in ids)
            and not stop_sightseeing
            and k < 165
            and float(np.linalg.norm(p0)) >= 0.72
            and d_wall >= 0.23
            and n_move_ids >= 2
            and self._total_nav_yaws < 4
            and self._consecutive_yaws < 1
        )
        if can_active_yaw and self._last_yaw_pos is not None:
            if float(np.linalg.norm(p0 - self._last_yaw_pos)) < 0.45:
                can_active_yaw = False

        if can_active_yaw:
            unk_cur, stale_cur, depth_cur = self._fov_info_score(p0, yaw0, k)
            if self.use_occlusion_risk:
                sh_l, sh_r = self._occlusion_shadow_edge(p0, yaw0, k)
            if has_dyn:
                for pts_h, _, _, _, _, dt_unseen, _, _, tr in dyn_rollouts:
                    if tr.is_dynamic and 0.20 <= dt_unseen <= 2.4:
                        dv = pts_h[2] - p0
                        dn = float(np.linalg.norm(dv))
                        if 0.25 < dn < RANGE + 0.15:
                            tyaw = float(np.arctan2(dv[1], dv[0]))
                            if abs(wrap(tyaw - yaw0)) > self.fov_half - 0.10:
                                reacq_yaws.append(tyaw)

        # Precompute continuous off-FOV occlusion step risks (active even when yaw is on cooldown,
        # gently shaping trajectories around blind occluder corners; couples into yaw credit only when yaw ready!)
        occ_risks = {}
        yaw_risk_credit = {7: 0.0, 8: 0.0}
        if self.use_occlusion_risk:
            yaw_ready = can_active_yaw and (self._yaw_cooldown == 0)
            for idx_c, cmd_c in enumerate(ids):
                if cmd_c in (1, 2, 3, 4):
                    r_occ, pref_y = self._occlusion_step_risk(
                        p0, p0 + z[idx_c, :2], yaw0, cmd_c, k, has_dyn, yaw_ready, ids
                    )
                    occ_risks[idx_c] = r_occ
                    if pref_y is not None and r_occ > 0.35:
                        yaw_risk_credit[pref_y] = max(yaw_risk_credit[pref_y], 0.95 * r_occ)

        total_cost = np.zeros(len(ids), dtype=float)

        for idx, cmd in enumerate(ids):
            p05 = p0 + z[idx, :2]
            vel_pen = 0.45 * float(np.linalg.norm(z[idx, 3:6]))

            if use_geo:
                g05 = self._sample_geo(p05)
                if cmd in (0, 7, 8):
                    prog_cost = g05 * 10.0 + 0.16
                else:
                    gdir = self._geo_gradient_dir(p05)
                    p_next = p05 + gdir * 0.15
                    g_next = self._sample_geo(p_next)
                    prog_cost = (0.72 * g05 + 0.28 * g_next) * 10.0
                prog_cost += abs(float(y[2] + z[idx, 2] - target[2])) * 4.0 + vel_pen
            else:
                prog_cost = float(np.linalg.norm(delta[idx])) * 10.0 + vel_pen

            if cmd == 0 and not has_dyn and self._hover_streak >= 1:
                prog_cost += 1.6 * min(self._hover_streak, 4)

            if cmd in (7, 8):
                dyaw = -pi / 6.0 if cmd == 7 else pi / 6.0
                yaw_cand = float(wrap(yaw0 + dyaw))
                unwinding = abs(yaw_cand) < abs(wrap(yaw0)) - 0.15
                err_new = abs(wrap(travel_yaw - yaw_cand))

                if unwinding and want_unwind and can_unwind_yaw and not (self._last_cmd_chosen in (7, 8) and cmd != self._last_cmd_chosen):
                    # Crisp 0.7s unwind back to axis-aligned flight when wedged in tight passage or heading straight!
                    if tight_passage or (self._hover_streak >= 1 and not has_dyn):
                        prog_cost += 0.25  # beats hover deadlock immediately and unlocks narrow doorway!
                    else:
                        prog_cost += 1.25 - 1.10 * (abs(wrap(yaw0)) - abs(yaw_cand))
                else:
                    # Speculative sweeps capped at +-37 deg; allow +-60 deg ONLY when actively aligning with travel
                    # direction (err_cur > 0.85) or reacquiring a lost dynamic track!
                    strong_travel_align = (err_cur > 0.85) and (err_new < err_cur - 0.15)
                    strong_reacq = bool(
                        self.use_occlusion_risk
                        and any(abs(wrap(ty - yaw_cand)) < abs(wrap(ty - yaw0)) - 0.15 for ty in reacq_yaws)
                    )
                    cap_ok = (abs(yaw_cand) <= 0.65) or (
                        abs(yaw_cand) <= 1.15 and (strong_travel_align or strong_reacq)
                    )
                    if (
                        not can_active_yaw
                        or (self._last_cmd_chosen in (7, 8) and cmd != self._last_cmd_chosen)
                        or not cap_ok
                    ):
                        prog_cost += 25.0
                    elif self.target is not None and not has_dyn:
                        prog_cost += 25.0
                    else:
                        turn_cost = 1.80 + (0.95 if self._yaw_cooldown > 0 else 0.0)
                        if abs(yaw_cand) > 0.65:
                            turn_cost += 0.45

                        unk_cand, stale_cand, depth_cand = self._fov_info_score(p0, yaw_cand, k)
                        d_unk = max(0.0, unk_cand - unk_cur)
                        d_stale = max(0.0, stale_cand - stale_cur)
                        deep_ok = depth_cand >= 0.88

                        align_credit = 0.0
                        corridor_info = unk_cand + (stale_cand if self.use_occlusion_risk else 0.0)
                        if deep_ok and err_cur > 0.78 and err_new < err_cur - 0.15 and corridor_info >= 11.0:
                            align_credit = 3.6 * (err_cur - err_new)

                        info_credit = 0.0
                        if deep_ok and self.target is None and d_unk >= 10.0 and unk_cur < 17.0:
                            info_credit += min(2.4, 0.15 * (d_unk - 7.5))
                        if self.use_occlusion_risk:
                            sh_side = sh_l if cmd == 8 else sh_r
                            # Only sweep a post-barrier shadow edge if it aligns with travel side (err_new < err_cur + 0.25)
                            # so we NEVER turn away from our travel path toward an irrelevant wall!
                            if (
                                sh_side > 0.50
                                and (d_unk + d_stale) >= 6.0
                                and deep_ok
                                and err_new <= err_cur + 0.25
                                and self._total_nav_yaws < 3
                            ):
                                info_credit += 2.6 * sh_side
                            elif deep_ok and d_stale >= 9.0 and has_dyn and err_new <= err_cur + 0.15:
                                info_credit += min(1.5, 0.15 * (d_stale - 6.0))
                            info_credit += yaw_risk_credit.get(cmd, 0.0)

                        reacq_credit = 0.0
                        if self.use_occlusion_risk and reacq_yaws:
                            for tyaw in reacq_yaws:
                                ec = abs(wrap(tyaw - yaw0))
                                en = abs(wrap(tyaw - yaw_cand))
                                if en < ec - 0.15:
                                    reacq_credit = max(reacq_credit, 3.2 * (ec - en))

                        prog_cost += turn_cost - align_credit - info_credit - reacq_credit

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

            occ_risk = occ_risks.get(idx, 0.0)

            dyn_risk = 0.0
            if dyn_rollouts:
                step_d = p05 - p0
                sn = float(np.linalg.norm(step_d))
                p_step = p0 + (step_d / sn) * min(0.185, max(sn, 0.185)) if (cmd in (1, 2, 3, 4) and sn > 0.02) else p05

                ep_hold = np.empty((len(horizons), 2), dtype=float)
                for ti, ht in enumerate(horizons):
                    if ht <= 1.0:
                        ep_hold[ti] = p0 + ht * (p_step - p0)
                    else:
                        ep_hold[ti] = p_step
                r_hold = self._eval_traj_dyn_risk(ep_hold, horizons, dyn_rollouts, cmd, p0, p_step)

                if cmd in (0, 7, 8) or r_hold < 1e-6:
                    dyn_risk = r_hold
                else:
                    ep_cont = ep_hold.copy()
                    cur_ep = p_step.copy()
                    t_prev = 1.0
                    for ti, ht in enumerate(horizons):
                        if ht > 1.0:
                            dt_e = ht - t_prev
                            if dt_e > 0:
                                if use_geo:
                                    gdir = self._geo_gradient_dir(cur_ep)
                                else:
                                    rem = goal_xy - cur_ep
                                    rn = float(np.linalg.norm(rem))
                                    gdir = rem / rn if rn > 1e-4 else np.zeros(2)
                                cur_ep = cur_ep + gdir * min(
                                    float(np.linalg.norm(goal_xy - cur_ep)), 0.185 * dt_e
                                )
                            ep_cont[ti] = cur_ep
                            t_prev = ht
                    r_cont = self._eval_traj_dyn_risk(ep_cont, horizons, dyn_rollouts, cmd, p0, p_step)
                    dyn_risk = min(r_hold, r_cont)

                if cmd in (1, 2, 3, 4) and not use_geo:
                    rem_goal = goal_xy - p0
                    rn = float(np.linalg.norm(rem_goal))
                    sv = p05 - p0
                    sn = float(np.linalg.norm(sv))
                    if rn > 0.35 and sn > 0.05:
                        cos_align = float((sv @ rem_goal) / (sn * rn))
                        if cos_align < -0.4:
                            prog_cost += 2.6
                        elif cos_align < 0.3:
                            prog_cost += 1.4

            total_cost[idx] = prog_cost + static_risk + occ_risk + dyn_risk

        assert np.isfinite(total_cost).all()
        pick = int(total_cost.argmin())
        chosen = ids[pick]
        self._last_cmd_chosen = chosen
        if chosen in (1, 2, 3, 4):
            self._last_move_cmd = chosen
            self._hover_streak = 0
            self._consecutive_yaws = 0
            self._yaw_cooldown = max(0, self._yaw_cooldown - 1)
        elif chosen in (7, 8):
            self._consecutive_yaws += 1
            self._total_nav_yaws += 1
            self._yaw_cooldown = 2
            self._hover_streak = 0
            self._last_yaw_pos = p0.copy()
        elif chosen == 0:
            self._hover_streak += 1
        return pick
