import sys, numpy as np
d = np.load(sys.argv[1]); out = sys.argv[2]
od = d['odom']; m = d['m2o']; fm, fR = d['fix_meta'], d['fix_R']
ot, ox, oy, oyaw = od.T[:4]; yu = np.unwrap(oyaw); t0 = ot[0]
a, b = 207.5, 368.0
A = np.arange(1440) * 2 * np.pi / 1440; LX = -0.032
sel = [k for k in range(len(fm)) if a < fm[k, 0] - t0 < b]
print('scans in segment', len(sel))
tm = m[:, 0]; mx, my, myaw = m[:, 1], m[:, 2], np.unwrap(m[:, 3])
i0 = np.searchsorted(ot, t0 + a); y0 = yu[i0]
abs_turn = np.r_[np.zeros(i0 + 1), np.cumsum(abs(np.diff(yu[i0:])))] if i0 > 0 else np.r_[0, np.cumsum(abs(np.diff(yu)))]
abs_turn = abs_turn[:len(ot)]
def pose(t, mode, k=None):
    x, y, th = np.interp(t, ot, ox), np.interp(t, ot, oy), np.interp(t, ot, yu)
    if mode == 'slam':
        cx, cy, cth = np.interp(t, tm, mx), np.interp(t, tm, my), np.interp(t, tm, myaw)
        return cx + np.cos(cth) * x - np.sin(cth) * y, cy + np.sin(cth) * x + np.cos(cth) * y, th + cth
    if mode == 'scaled':  # integrate corrected heading increments: dth_true = (1 + k[0]) dth + k[1] |dth|
        return None
    return x, y, th
# scaled-odom: re-integrate the trajectory with corrected heading
def reintegrate(k_net, k_abs):
    dth = np.diff(yu); dx, dy = np.diff(ox), np.diff(oy)
    # body-frame increments from odom
    c, s = np.cos(yu[:-1]), np.sin(yu[:-1])
    fwd, lat = c * dx + s * dy, -s * dx + c * dy
    th = np.r_[yu[0], yu[0] + np.cumsum(dth * (1 + k_net) + k_abs * abs(dth))]
    X = np.r_[ox[0], ox[0] + np.cumsum(np.cos(th[:-1]) * fwd - np.sin(th[:-1]) * lat)]
    Y = np.r_[oy[0], oy[0] + np.cumsum(np.sin(th[:-1]) * fwd + np.cos(th[:-1]) * lat)]
    return X, Y, th
def render(poses, name):
    res = 0.01; pts = []
    for k in sel:
        t = fm[k, 0]; r = fR[k]; ok = np.isfinite(r) & (r < 3.5)
        x, y, th = (np.interp(t, ot, P) for P in poses)
        sx, sy = x + LX * np.cos(th), y + LX * np.sin(th)
        pts.append(np.c_[sx + r[ok] * np.cos(th + A[ok]), sy + r[ok] * np.sin(th + A[ok])])
    P = np.vstack(pts); c = np.median(P, 0)
    H, _, _ = np.histogram2d(P[:, 0], P[:, 1], bins=[np.arange(c[0] - 1.4, c[0] + 1.4, res)] * 1 + [np.arange(c[1] - 1.4, c[1] + 1.4, res)])
    img = 255 - np.clip(H.T[::-1] * 8, 0, 255).astype(np.uint8)
    # sharpness: fraction of hits in the top 3% most-hit cells
    flat = np.sort(H.ravel())[::-1]; n = (flat > 0).sum()
    print('%-28s occupied cells %5d   hits in top-2000 cells %.1f%%' % (name, n, 100 * flat[:2000].sum() / flat.sum()))
    with open('%s/%s.pgm' % (out, name), 'wb') as f:
        f.write(b'P5 %d %d 255\n' % (img.shape[1], img.shape[0])); f.write(img.tobytes())
odo = (ox, oy, yu)
sx_, sy_, sth_ = [], [], []
slam = tuple(np.array(v) for v in zip(*[pose(t, 'slam') for t in ot]))
render(odo, 'odom_only')
render(slam, 'slam')
for kn, ka in ((-0.0165, 0), (0.0095, 0.0132), (-0.02, 0), (-0.025, 0)):
    render(reintegrate(kn, ka), 'odom_k%+.4f_a%+.4f' % (kn, ka))
print('--- search ---')
def reint_bias(k_net, bias_dps):
    dth = np.diff(yu); dt = np.diff(ot); dx, dy = np.diff(ox), np.diff(oy)
    c, s = np.cos(yu[:-1]), np.sin(yu[:-1]); fwd, lat = c * dx + s * dy, -s * dx + c * dy
    th = np.r_[yu[0], yu[0] + np.cumsum(dth * (1 + k_net) + np.radians(bias_dps) * dt)]
    X = np.r_[ox[0], ox[0] + np.cumsum(np.cos(th[:-1]) * fwd - np.sin(th[:-1]) * lat)]
    Y = np.r_[oy[0], oy[0] + np.cumsum(np.sin(th[:-1]) * fwd + np.cos(th[:-1]) * lat)]
    return X, Y, th
def occ(poses):
    pts = []
    for k in sel[::2]:
        t = fm[k, 0]; r = fR[k]; ok = np.isfinite(r) & (r < 3.5)
        x, y, th = (np.interp(t, ot, P) for P in poses)
        pts.append(np.c_[x + LX*np.cos(th) + r[ok]*np.cos(th + A[ok]), y + LX*np.sin(th) + r[ok]*np.sin(th + A[ok])])
    P = np.vstack(pts); return len(np.unique(np.floor(P / 0.01).astype(np.int64), axis=0))
base = occ(odo); print('odom only', base, ' slam', occ(slam))
best = (base, 0, 0)
for kn in np.arange(-0.04, 0.0401, 0.01):
    for bias in (-0.02, -0.01, 0, 0.01, 0.02):
        o = occ(reint_bias(kn, bias)); best = min(best, (o, kn, bias))
        print('k %+.3f bias %+.3f deg/s -> %d' % (kn, bias, o))
print('best', best)
