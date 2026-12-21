import sys, numpy as np
from scipy.ndimage import distance_transform_edt
d = np.load(sys.argv[1]); npre = int(d['npre'])
meta, R, NB, od = d['scan_meta'], d['ranges'], d['nbeams'], d['odom']
ot, ox, oy, oyaw, ov, ow = od.T
yu = np.unwrap(oyaw); wd = np.gradient(yu, ot)
LX = -0.032
def pts(k, model, delta=0.0):
    """scan k -> points in the odom frame (x, y) plus the robot (x, y) at stamp."""
    stamp, amin, inc, tinc, T = meta[k]; n_true = NB[k]; n = min(n_true, R.shape[1])
    r = R[k, :n]; a = amin + np.arange(n) * inc
    frac = np.arange(n) / max(n_true - 1, 1)
    off = {'none': 0 * frac, 'fwd': -T + frac * T, 'rev': -frac * T, 'mid': 0 * frac - T / 2}[model]
    t = stamp + off + delta
    ok = np.isfinite(r) & (r > 0.12) & (r < 3.5)
    px, py, yw = np.interp(t[ok], ot, ox), np.interp(t[ok], ot, oy), np.interp(t[ok], ot, yu)
    sx, sy = px + LX * np.cos(yw), py + LX * np.sin(yw)
    return np.c_[sx + r[ok] * np.cos(yw + a[ok]), sy + r[ok] * np.sin(yw + a[ok])], (np.interp(stamp, ot, ox), np.interp(stamp, ot, oy))
# reference distance field from the still scans before the spin
ref = np.vstack([pts(k, 'none')[0] for k in range(npre)])
res = 0.0025; lo = ref.min(0) - 1.0; shape = ((ref.max(0) + 1.0 - lo) / res).astype(int) + 1
occ = np.ones(shape, bool); ij = ((ref - lo) / res).astype(int); occ[ij[:, 0], ij[:, 1]] = False
edt = distance_transform_edt(occ) * res
def err(p):
    ij = np.clip(((p - lo) / res).astype(int), 0, np.array(shape) - 1)
    return np.mean(np.minimum(edt[ij[:, 0], ij[:, 1]], 0.03))
YAWS = np.radians(np.arange(-10, 10.01, 0.05))
def fit(p, c):
    best = (9, 0)
    for y in YAWS:
        cs, sn = np.cos(y), np.sin(y); q = p - c
        e = err(np.c_[cs * q[:, 0] - sn * q[:, 1], sn * q[:, 0] + cs * q[:, 1]] + c)
        if e < best[0]: best = (e, y)
    return best
stamps = meta[:, 0]
w_at = np.interp(stamps, ot, wd)
still_end = [k for k in range(npre, len(meta)) if stamps[k] > ot[-1] - 8 and abs(w_at[k]) < 0.01]
e0 = [fit(*pts(k, 'none')) for k in still_end[-5:]]
print('still scans after the spin: odom yaw error %+.2f deg (fit residual %.1f mm)  -> odom drift over %.0f deg of turning' % (
    np.degrees(np.median([e[1] for e in e0])), 1e3 * np.median([e[0] for e in e0]), np.degrees(np.sum(abs(np.diff(yu))))))
spin = [k for k in range(npre, len(meta)) if abs(w_at[k]) > 0.25]
ws = w_at[spin]
for model in ('none', 'mid', 'fwd', 'rev'):
    F = np.array([fit(*pts(k, model)) for k in spin])
    resid, yerr = F[:, 0], np.degrees(F[:, 1])
    A = np.c_[ws, np.ones_like(ws)]; (slope, icpt), *_ = np.linalg.lstsq(A, yerr, rcond=None)
    print('%-4s residual after yaw fit: median %4.1f mm | yaw correction = %+.2f deg per rad/s %+.2f deg  (=> timing error %+.0f ms)'
          % (model, 1e3 * np.median(resid), slope, icpt, -1e3 * np.radians(slope)))
    if model == 'none':
        for lo_, hi_ in ((0.25, 0.6), (0.6, 1.2), (1.2, 2.5)):
            m = (abs(ws) >= lo_) & (abs(ws) < hi_)
            for sgn, nm in ((1, 'left '), (-1, 'right')):
                mm = m & (np.sign(ws) == sgn)
                if mm.any(): print('      |w| %.2f-%.2f %s n=%2d  yaw correction median %+5.2f deg' % (lo_, hi_, nm, mm.sum(), np.median(yerr[mm])))
print('--- left vs right after correction (mean clipped residual mm, yaw corr deg) ---')
for model in ('none', 'rev', 'fwd', 'mid'):
    F = np.array([fit(*pts(k, model)) for k in spin])
    for sgn, nm in ((1, 'left'), (-1, 'right')):
        m = (np.sign(ws) == sgn) & (abs(ws) > 1.0)
        print('%-4s %-5s fast n=%2d  resid %.2f mm  yaw %+5.2f deg' % (model, nm, m.sum(), 1e3 * F[m, 0].mean(), np.degrees(np.median(F[m, 1]))))
