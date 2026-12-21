import sys, json, math, itertools, numpy as np
sys.path.insert(0, 'ros2_ws/src/semantic_map')
from semantic_map import core
from concurrent.futures import ProcessPoolExecutor
d = np.load('data/slam/20261208_run2/run2.npz', allow_pickle=True)
O, SM, SC = d['odom'], d['scan_meta'], d['scans']; yu = np.unwrap(O[:, 3])
def op(t): return np.array([np.interp(t, O[:, 0], O[:, 1]), np.interp(t, O[:, 0], O[:, 2]), np.interp(t, O[:, 0], yu)])
frames = {}
for t, col, x, y, w, h, c in d['dets']:
    frames.setdefault(t, [])
    if col: frames[t].append((core.COLORS.index(col), x, w))
# truth: object centers (map frame, m2o ~ 0 before freeze) and colors
OBJ = [((1.80, 1.62), 3), ((0.87, 2.24), 1), ((0.99, 1.63), 2), ((1.63, 2.35), 0)]
st = SM[:, 0]; LX = -0.032
def prep():
    out = []
    for t in sorted(frames):
        s = int(np.argmin(abs(st - t)))
        if abs(st[s] - t) > 0.12: continue
        r = np.asarray(SC[s], float); amin, inc, rmin, rmax = SM[s, 1:]
        ok = np.isfinite(r) & (r >= rmin) & (r <= rmax); ang = amin + np.nonzero(ok)[0] * inc
        pts = np.c_[r[ok] * np.cos(ang), r[ok] * np.sin(ang)]
        so = op(st[s]); lid = (so[0] + LX * math.cos(so[2]), so[1] + LX * math.sin(so[2]), so[2])
        out.append((t, core.transform(pts, lid), frames[t]))
    return out
F = prep()
def score(p):
    hfov, yaw, cx, lag, maxturn = p
    cam = core.Camera(hfov_deg=hfov, yaw_deg=yaw, x=cx, y=-0.04)
    tot = np.zeros((len(OBJ), 5))
    for t, odom_pts, boxes in F:
        tc = t - lag
        a, b = op(tc), op(tc - 0.1)
        if abs(a[2] - b[2]) / 0.1 > maxturn: continue
        c_, s_ = math.cos(-a[2]), math.sin(-a[2]); dd = odom_pts - a[:2]
        base = np.c_[c_ * dd[:, 0] - s_ * dd[:, 1], s_ * dd[:, 0] + c_ * dd[:, 1]]
        v = core.vote_points(base, boxes, cam)
        for k, (ctr, col) in enumerate(OBJ):
            m = (np.hypot(odom_pts[:, 0] - ctr[0], odom_pts[:, 1] - ctr[1]) < 0.18) & (v >= 0)
            if m.any(): tot[k] += np.bincount(v[m], minlength=5)
    sc = [tot[k, col + 1] / max(1, tot[k, col + 1] + 0.4 * tot[k, 0]) for k, (_, col) in enumerate(OBJ)]
    return p, [round(x, 2) for x in sc], round(min(sc), 3), round(float(np.mean(sc)), 3)
if __name__ == '__main__':
    grid = list(itertools.product([45, 50, 55, 60, 65, 70], [-6, -3, 0, 3, 6], [0.06, 0.12], [0.0, 0.1, 0.2, 0.3], [0.2]))
    with ProcessPoolExecutor(22) as ex: R = list(ex.map(score, grid, chunksize=4))
    R.sort(key=lambda r: -(r[2] + r[3]))
    base = [r for r in R if r[0] == (50, 0, 0.12, 0.0, 0.2)]
    print('current (hfov 50, yaw 0, x .12, lag 0):', base)
    for r in R[:12]: print(r)
