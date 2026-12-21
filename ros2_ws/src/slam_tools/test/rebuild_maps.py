"""Progressive occupancy maps from the recorded drives (Karto-like hit/pass counting)."""
import os
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
RES, N, ORG = 0.01, 520, np.array([-2.6, -2.6])


def load(name):
    d = np.load(os.path.join(D, name + '.npz'))
    return {k: d[k] for k in ('odom', 'm2o', 'fix_meta', 'fix_R')}


def poses(d, mode):
    o = d['odom']; t = d['fix_meta'][:, 0]
    x, y, h = (np.interp(t, o[:, 0], q) for q in (o[:, 1], o[:, 2], np.unwrap(o[:, 3])))
    if mode == 'slam':
        m = d['m2o']; a, b, c = (np.interp(t, m[:, 0], q) for q in (m[:, 1], m[:, 2], np.unwrap(m[:, 3])))
        x, y, h = a + np.cos(c)*x - np.sin(c)*y, b + np.sin(c)*x + np.cos(c)*y, h + c
    return np.c_[x, y, h]


class Builder:
    def __init__(self):
        self.hit = np.zeros((N, N), np.int32); self.pas = np.zeros((N, N), np.int32)

    def add(self, p, r):
        A = np.arange(1440) * 2*np.pi/1440
        ok = np.isfinite(r) & (r > .12) & (r < 8)
        r, a = r[ok], A[ok] + p[2]
        s = p[:2] + [-.032*np.cos(p[2]), -.032*np.sin(p[2])]
        k = np.arange(0, r.max() / (RES*.7) + 1) * RES*.7
        L = np.where(k[None] < r[:, None] - RES*.7, k[None], np.nan)
        q = np.stack([s[0] + L*np.cos(a)[:, None], s[1] + L*np.sin(a)[:, None]], -1)
        ray = np.repeat(np.arange(len(r)), len(k)).reshape(len(r), -1)
        f = np.isfinite(L)
        ij = np.floor((q[f] - ORG)/RES).astype(int); good = ((ij >= 0) & (ij < N)).all(1)
        key = np.unique(ray[f][good].astype(np.int64)*N*N + ij[good, 1]*N + ij[good, 0]) % (N*N)
        np.add.at(self.pas.ravel(), key, 1)
        e = np.floor((s + np.c_[r*np.cos(a), r*np.sin(a)] - ORG)/RES).astype(int)
        e = e[((e >= 0) & (e < N)).all(1)]
        np.add.at(self.hit, (e[:, 1], e[:, 0]), 1); np.add.at(self.pas, (e[:, 1], e[:, 0]), 1)

    def grid(self):
        g = np.full((N, N), -1, np.int8); seen = self.pas >= 2
        g[seen] = 0; g[seen & (self.hit > 0.1*self.pas)] = 100
        return g


def progressive(name, mode, every=3.0):
    """yield (t, grid, robot_xy); scans added like slam_toolbox: every 5 cm of travel."""
    d = load(name); P = poses(d, mode); t = d['fix_meta'][:, 0] - d['odom'][0, 0]
    b, last, nxt, n = Builder(), None, 0.0, 0
    for k in range(len(t)):
        if last is None or n < 5 or np.hypot(*(P[k, :2] - last)) > .045:
            b.add(P[k], d['fix_R'][k]); last = P[k, :2].copy(); n += 1
        if t[k] >= nxt:
            nxt = t[k] + every
            yield t[k], b.grid(), P[k, :2]
    yield t[-1], b.grid(), P[-1, :2]
