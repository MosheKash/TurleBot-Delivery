"""Scan-to-frozen-map localization (numpy only, no ROS).

map->odom is a pose c = (x, y, yaw) with map_pose = c o odom_pose. It stays identity until a
map is set. Each deskewed scan is matched to the map's distance field starting from the
prediction; bad matches are rejected and the robot coasts on odometry (c unchanged). After
sustained rejection a wide search runs, and ambiguous answers are refused.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Config:
    lidar_x: float = -0.032
    lidar_y: float = 0.0
    r_min: float = 0.15
    r_max: float = 3.5
    n_points: int = 300
    field_cap: float = 0.30       # m, distance field saturates here
    iters: int = 12
    inlier_m: float = 0.04
    min_inlier: float = 0.60      # accept a tracked match
    max_resid: float = 0.020      # m, mean distance of inliers
    max_jump_m: float = 0.10      # per scan, match vs prediction
    max_jump_rad: float = math.radians(6)
    gain: float = 0.30            # fraction of each accepted correction applied
    lost_after: int = 15          # consecutive rejected scans
    search_every: int = 9         # scans between wide searches while lost
    # Rejected scans before searching the WHOLE map; 0 = never. Off: on a partly mapped arena it
    # accepted a 180 degree alias, and odometry alone is never that wrong.
    global_after: int = 0
    rec_inlier: float = 0.75
    rec_ratio: float = 1.6        # runner-up cost must be this much worse
    rec_confirm: int = 2          # consecutive agreeing searches required
    anchor_after: int = 45        # consecutive accepted scans before a correction is trusted
    anchor_m: float = 0.50        # recovery must stay this close to the last trusted correction
    anchor_rad: float = math.radians(35)
    occ_thresh: int = 50


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2])])


def distance_field(occ, res, cap):
    """Exact Euclidean distance (m) to the nearest occupied cell, saturated at cap."""
    n = int(math.ceil(cap / res))
    big = float((n + 1) ** 2)
    sq = np.where(occ, 0.0, big).astype(np.float32)
    for axis in (0, 1):
        src = np.moveaxis(sq, axis, 0)
        best = src.copy()
        for k in range(1, min(n, src.shape[0] - 1) + 1):
            np.minimum(best[k:], src[:-k] + k * k, out=best[k:])
            np.minimum(best[:-k], src[k:] + k * k, out=best[:-k])
        sq = np.moveaxis(best, 0, axis)
    return np.minimum(np.sqrt(sq) * res, cap).astype(np.float32)


class Field:
    """grid: HxW int8 (-1 unknown, 0 free, 100 occ; row 0 = min y), origin = (x, y) of cell (0, 0)."""

    def __init__(self, grid, res, origin, cfg):
        grid = np.asarray(grid)
        pad = int(math.ceil(cfg.field_cap / res)) + 2
        occ = np.pad(grid >= cfg.occ_thresh, pad)
        self.n_occ = int(occ.sum())
        self.res, self.cap = res, cfg.field_cap
        self.ox, self.oy = origin[0] - pad * res, origin[1] - pad * res
        self.d = distance_field(occ, res, cfg.field_cap)
        self.h, self.w = self.d.shape
        self.flat = self.d.ravel()
        fr, fc = np.nonzero(np.pad(grid == 0, pad))
        self.free_xy = np.c_[self.ox + (fc + .5) * res, self.oy + (fr + .5) * res]

    def look(self, x, y):
        """Bilinear distance and its gradient."""
        u, v = (x - self.ox) / self.res - .5, (y - self.oy) / self.res - .5
        ok = (u >= 0) & (v >= 0) & (u < self.w - 1) & (v < self.h - 1)
        u, v = np.where(ok, u, 0), np.where(ok, v, 0)
        i, j = u.astype(np.int64), v.astype(np.int64)
        a, b, k = u - i, v - j, j * self.w + i
        f = self.flat
        d00, d10, d01, d11 = f[k], f[k + 1], f[k + self.w], f[k + self.w + 1]
        top, bot = d00 + a * (d10 - d00), d01 + a * (d11 - d01)
        d = np.where(ok, top + b * (bot - top), self.cap)
        gx = np.where(ok, ((1 - b) * (d10 - d00) + b * (d11 - d01)) / self.res, 0.)
        gy = np.where(ok, (bot - top) / self.res, 0.)
        return d, gx, gy

    def nearest(self, x, y):
        i = np.clip(((x - self.ox) / self.res).astype(np.int64), 0, self.w - 1)
        j = np.clip(((y - self.oy) / self.res).astype(np.int64), 0, self.h - 1)
        return self.flat[j * self.w + i]


def scan_points(ranges, amin, inc, cfg):
    """Scan -> points in base_footprint, subsampled."""
    r = np.asarray(ranges, dtype=np.float64)
    idx = np.nonzero(np.isfinite(r) & (r > cfg.r_min) & (r < cfg.r_max))[0]
    if idx.size > cfg.n_points:
        idx = idx[np.linspace(0, idx.size - 1, cfg.n_points).astype(np.int64)]
    a = amin + idx * inc
    return np.c_[r[idx] * np.cos(a) + cfg.lidar_x, r[idx] * np.sin(a) + cfg.lidar_y]


def transform(p, v):
    c, s = math.cos(v[2]), math.sin(v[2])
    return c * p[:, 0] - s * p[:, 1] + v[0], s * p[:, 0] + c * p[:, 1] + v[1]


def quality(field, p, v, cfg):
    x, y = transform(p, v)
    d = field.look(x, y)[0]
    inl = d < cfg.inlier_m
    return float(inl.mean()), float(d[inl].mean()) if inl.any() else cfg.field_cap


def refine(field, p, v, cfg, iters=None):
    """Robust (Cauchy) damped Gauss-Newton on the distance field. Returns the pose."""
    v = np.array(v, float)
    lam, scale, best = 1e-3, 0.06, None
    for it in range(iters or cfg.iters):
        if it in (4, 8):
            scale, best, lam = (0.03 if it == 4 else 0.015), None, 1e-3
        x, y = transform(p, v)
        d, gx, gy = field.look(x, y)
        cost = float(np.log1p((d / scale) ** 2).sum())
        if best is not None and cost > best[0]:
            v, lam = best[1].copy(), lam * 10
            H, g = best[2], best[3]
        else:
            w = 1.0 / (1.0 + (d / scale) ** 2)
            J = np.c_[gx, gy, -gx * (y - v[1]) + gy * (x - v[0])]
            JW = J * w[:, None]
            H, g = JW.T @ J, JW.T @ d
            best, lam = (cost, v.copy(), H, g), max(lam / 3, 1e-4)
        A = H + lam * np.diag(np.diag(H) + 1e-6 * len(p) + 1e-9)
        try:
            step = -np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            break
        step[:2] = np.clip(step[:2], -.05, .05)
        step[2] = min(max(step[2], -.06), .06)
        v = v + step
        if abs(step[0]) + abs(step[1]) < 2e-4 and abs(step[2]) < 2e-4 and it >= 8:
            break
    x, y = transform(p, v)
    if best is not None and float(np.log1p((field.look(x, y)[0] / scale) ** 2).sum()) > best[0]:
        v = best[1]
    v[2] = wrap(v[2])
    return v


def wide_search(field, p, center, cfg, whole_map=False):
    """-> (pose, info) or (None, info). Refuses ambiguous results."""
    q = p[:: max(1, len(p) // 60)]
    if whole_map:
        xy = field.free_xy
        key = np.floor(xy / .10).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        xy = xy[first]
        yaws = np.arange(-math.pi, math.pi, math.radians(6))
    else:
        g = np.arange(-.30, .301, .075)
        xy = np.array([[center[0] + a, center[1] + b] for a in g for b in g])
        yaws = center[2] + np.radians(np.arange(-28, 28.1, 4))
    if len(xy) == 0:
        return None, {'why': 'no free cells'}
    cand = []
    for yaw in yaws:
        c, s = math.cos(yaw), math.sin(yaw)
        rx, ry = c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]
        cost = field.nearest(xy[:, :1] + rx, xy[:, 1:] + ry).mean(1)
        for k in np.argsort(cost)[:3]:
            cand.append((float(cost[k]), xy[k, 0], xy[k, 1], yaw))
    cand.sort()
    out = []
    for _, x, y, yaw in cand[:16 if whole_map else 10]:
        v = refine(field, p, (x, y, yaw), cfg)
        xx, yy = transform(p, v)
        out.append((float(np.minimum(field.look(xx, yy)[0], .10).mean()), v))
    out.sort(key=lambda o: o[0])
    cost, v = out[0]
    inl, res = quality(field, p, v, cfg)
    other = [o[0] for o in out[1:] if np.hypot(*(o[1][:2] - v[:2])) > .10
             or abs(wrap(o[1][2] - v[2])) > math.radians(5)]
    # 90/180 degree aliases about the map center, whatever the coarse grid ranked
    mid = field.free_xy.mean(0) if len(field.free_xy) else v[:2]
    if whole_map:
        for k in (1, 2, 3):
            c, s = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
            e = v[:2] - mid
            a = refine(field, p, (mid[0] + c * e[0] - s * e[1], mid[1] + s * e[0] + c * e[1],
                                  wrap(v[2] + k * math.pi / 2)), cfg)
            xx, yy = transform(p, a)
            other.append(float(np.minimum(field.look(xx, yy)[0], .10).mean()))
    ratio = (min(other) + .002) / (cost + .002) if other else float('inf')
    info = {'inlier': inl, 'resid': res, 'ratio': ratio}
    if inl < cfg.rec_inlier or res > cfg.max_resid:
        return None, dict(info, why='poor fit')
    if ratio < cfg.rec_ratio:
        return None, dict(info, why='ambiguous')
    return v, dict(info, why='ok')


class Localizer:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.reset()

    def reset(self):
        self.field = None
        self.c = np.zeros(3)
        self.rejects = 0
        self.state = 'unfrozen'
        self._rec = None
        self.anchor, self.good = self.c.copy(), 0
        self.info = {}

    def set_map(self, grid, res, origin):
        f = Field(grid, res, origin, self.cfg)
        if f.n_occ < 50:
            return False
        self.field, self.rejects, self._rec, self.state = f, 0, None, 'tracking'
        return True

    def update(self, odom_pose, ranges, amin, inc):
        """One scan with the odometry pose at its stamp. Returns map->odom (x, y, yaw)."""
        if self.field is None:
            return self.c.copy()
        cfg = self.cfg
        odom = np.asarray(odom_pose, float)
        pred = compose(self.c, odom)
        p = scan_points(ranges, amin, inc, cfg)
        if len(p) < 60:
            return self._reject('few points')
        if self.state == 'lost':
            return self._recover(p, odom, pred)
        v = refine(self.field, p, pred, cfg)
        inl, res = quality(self.field, p, v, cfg)
        e = compose(inverse(pred), v)
        self.info = {'inlier': inl, 'resid': res, 'dx': float(np.hypot(e[0], e[1])),
                     'dyaw': float(e[2])}
        if inl < cfg.min_inlier:
            return self._reject('inlier')
        if res > cfg.max_resid:
            return self._reject('residual')
        if self.info['dx'] > cfg.max_jump_m or abs(e[2]) > cfg.max_jump_rad:
            return self._reject('jump')
        self.rejects, self.state = 0, 'tracking'
        self.info['why'] = 'ok'
        self.c = compose(compose(pred, e * cfg.gain), inverse(odom))
        self.good += 1
        if self.good >= cfg.anchor_after:
            self.anchor = self.c.copy()
        return self.c.copy()

    def _reject(self, why):
        self.rejects += 1
        self.good = 0
        self.info['why'] = why
        self.state = 'lost' if self.rejects >= self.cfg.lost_after else 'coasting'
        return self.c.copy()

    def _recover(self, p, odom, pred):
        cfg = self.cfg
        self.rejects += 1
        # tracking may simply work again
        v = refine(self.field, p, pred, cfg)
        inl, res = quality(self.field, p, v, cfg)
        e = compose(inverse(pred), v)
        if (inl >= cfg.rec_inlier and res <= cfg.max_resid and np.hypot(e[0], e[1]) < cfg.max_jump_m
                and abs(e[2]) < cfg.max_jump_rad):
            self._offer(v, odom, 'tracking regained')
        elif (self.rejects - cfg.lost_after) % cfg.search_every == 1:
            v, info = wide_search(self.field, p, pred, cfg, 0 < cfg.global_after < self.rejects)
            self.info = info
            if v is None:
                self._rec = None
            else:
                self._offer(v, odom, 'recovered')
        return self.c.copy()

    def _offer(self, v, odom, why):
        """Accept only after rec_confirm searches agree on map->odom."""
        cfg = self.cfg
        c = compose(v, inverse(odom))
        a = compose(inverse(compose(self.anchor, odom)), v)
        if not cfg.global_after and (np.hypot(a[0], a[1]) > cfg.anchor_m or abs(a[2]) > cfg.anchor_rad):
            self._rec = None
            self.info['why'] = 'too far from the last trusted correction'
            return
        if self._rec is not None:
            d = compose(inverse(compose(self._rec[0], odom)), v)
            same = np.hypot(d[0], d[1]) < .08 and abs(d[2]) < math.radians(4)
        n = self._rec[1] + 1 if self._rec is not None and same else 1
        self._rec = (c, n)
        if n >= cfg.rec_confirm:
            self.c, self.rejects, self.state, self._rec = c, 0, 'tracking', None
            self.info['why'] = why
