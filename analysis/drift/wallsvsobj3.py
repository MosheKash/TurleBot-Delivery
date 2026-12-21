import sys, numpy as np
from scipy.ndimage import distance_transform_edt
exec(open(sys.argv[2]).read().split("def render")[0])
v = sys.argv[3]
if v != 'odom':
    mm = np.load(v); tm, mx, my, myaw = mm[:, 0], mm[:, 1], mm[:, 2], np.unwrap(mm[:, 3])
slam = tuple(np.array(q) for q in zip(*[pose(t, 'slam') for t in ot])) if v != 'odom' else (ox, oy, yu)
print('POSES:', sys.argv[3])
ts_ = np.array([fm[k, 0] - t0 for k in sel]); edges = np.linspace(ts_[0], ts_[-1], 6)
def pts_for(ks):
    out = []
    for k in ks:
        t = fm[k, 0]; r = fR[k]; ok = np.isfinite(r) & (r < 3.5)
        x, y, th = (np.interp(t, ot, P) for P in slam)
        out.append(np.c_[x + LX*np.cos(th) + r[ok]*np.cos(th + A[ok]), y + LX*np.sin(th) + r[ok]*np.sin(th + A[ok])])
    return np.vstack(out)
S_ = [pts_for([k for k, t in zip(sel, ts_) if edges[i] <= t < edges[i+1]]) for i in range(5)]
c = np.median(np.vstack(S_), 0)
def split(P):
    rr = np.hypot(*(P - c).T); return P[rr > 0.80], P[rr < 0.62]
res = 0.0025
def field(P):
    lo = P.min(0) - 0.5; sh = ((P.max(0) + 0.5 - lo) / res).astype(int) + 1
    occ = np.ones(sh, bool); ij = ((P - lo) / res).astype(int); occ[ij[:, 0], ij[:, 1]] = False
    return lo, sh, distance_transform_edt(occ) * res
def fit(P, F, y0=0, x0=0, yy0=0, ys=np.arange(-20, 20.01, 0.5), ts=np.arange(-0.25, 0.2501, 0.025)):
    lo, sh, e = F; best = (9, 0, 0, 0)
    P = P[::max(1, len(P) // 3000)]
    for yaw in np.radians(y0 + ys):
        cs, sn = np.cos(yaw), np.sin(yaw); Q = (P - c) @ np.array([[cs, sn], [-sn, cs]]) + c
        for dx in x0 + ts:
            for dy in yy0 + ts:
                ij = np.clip(((Q + [dx, dy] - lo) / res).astype(int), 0, sh - 1)
                v = np.mean(np.minimum(e[ij[:, 0], ij[:, 1]], 0.03))
                if v < best[0]: best = (v, np.degrees(yaw), dx, dy)
    return best
def fit2(P, F):
    b = fit(P, F)
    return fit(P, F, b[1], b[2], b[3], np.arange(-0.6, 0.61, 0.1), np.arange(-0.02, 0.0201, 0.005))
W0, O0 = split(S_[0]); FW, FO = field(W0), field(O0)
print('points slice0: walls %d objects %d' % (len(W0), len(O0)))
for i in (4,):
    W, O = split(S_[i])
    fw, fo = fit2(W, FW), fit2(O, FO)
    print('slice %d vs 0:  walls  yaw %+5.1f deg dx %+5.2f dy %+5.2f m (resid %.1f mm) | objects yaw %+5.1f deg dx %+5.2f dy %+5.2f m (resid %.1f mm)' % (
        i, fw[1], fw[2], fw[3], fw[0] * 1e3, fo[1], fo[2], fo[3], fo[0] * 1e3))
