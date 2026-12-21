import sys, numpy as np
from scipy.ndimage import distance_transform_edt
d = np.load(sys.argv[1]); o = np.load(sys.argv[2]); npre = int(d['npre'])
ot, ox, oy, oyaw = d['odom'].T[:4]; yu = np.unwrap(oyaw); wd = np.gradient(yu, ot)
LX = -0.032; inc = 2 * np.pi / 1440; A = np.arange(1440) * inc
def pts(k):
    st = o['st'][k]; r = o['ranges'][k]; ok = np.isfinite(r) & (r < 3.5)
    x, y, th = np.interp(st, ot, ox), np.interp(st, ot, oy), np.interp(st, ot, yu)
    sx, sy = x + LX * np.cos(th), y + LX * np.sin(th)
    return np.c_[sx + r[ok] * np.cos(th + A[ok]), sy + r[ok] * np.sin(th + A[ok])], (x, y)
ref = np.vstack([pts(k)[0] for k in range(npre)])
res = 0.0025; lo = ref.min(0) - 1; shape = ((ref.max(0) + 1 - lo) / res).astype(int) + 1
occ = np.ones(shape, bool); ij = ((ref - lo) / res).astype(int); occ[ij[:, 0], ij[:, 1]] = False
edt = distance_transform_edt(occ) * res
def err(p):
    ij = np.clip(((p - lo) / res).astype(int), 0, np.array(shape) - 1); return np.mean(np.minimum(edt[ij[:, 0], ij[:, 1]], 0.03))
def fit(p, c):
    best = (9, 0)
    for y in np.radians(np.arange(-10, 10.01, 0.05)):
        cs, sn = np.cos(y), np.sin(y); q = p - c
        e = err(np.c_[cs*q[:, 0]-sn*q[:, 1], sn*q[:, 0]+cs*q[:, 1]] + c)
        if e < best[0]: best = (e, y)
    return best
w = np.interp(o['st'], ot, wd)
for sgn, nm in ((1, 'left'), (-1, 'right')):
    m = [k for k in range(npre, len(w)) if np.sign(w[k]) == sgn and abs(w[k]) > 1.0]
    F = np.array([fit(*pts(k)) for k in m])
    print('%s: %-5s fast n=%2d  resid %.2f mm  yaw %+5.2f deg' % (sys.argv[3], nm, len(m), 1e3 * F[:, 0].mean(), np.degrees(np.median(F[:, 1]))))
