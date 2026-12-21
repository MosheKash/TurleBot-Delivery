import sys, numpy as np
exec(open(sys.argv[3]).read().split("def render")[0])   # reuse loading + pose() from rebuild.py
slam = tuple(np.array(v) for v in zip(*[pose(t, 'slam') for t in ot]))
ts_ = np.array([fm[k, 0] - t0 for k in sel])
edges = np.linspace(ts_[0], ts_[-1], 6)
res = 0.01; imgs = []
allp = []
def pts_for(ks):
    out = []
    for k in ks:
        t = fm[k, 0]; r = fR[k]; ok = np.isfinite(r) & (r < 3.5)
        x, y, th = (np.interp(t, ot, P) for P in slam)
        out.append(np.c_[x + LX*np.cos(th) + r[ok]*np.cos(th + A[ok]), y + LX*np.sin(th) + r[ok]*np.sin(th + A[ok])])
    return np.vstack(out)
P = pts_for(sel); c = np.median(P, 0); bx = np.arange(c[0]-1.4, c[0]+1.4, res); by = np.arange(c[1]-1.4, c[1]+1.4, res)
for i in range(5):
    ks = [k for k, t in zip(sel, ts_) if edges[i] <= t < edges[i+1]]
    H, _, _ = np.histogram2d(*pts_for(ks).T, bins=[bx, by])
    img = 255 - np.clip(H.T[::-1] * 25, 0, 255).astype(np.uint8)
    with open('%s/slice%d.pgm' % (sys.argv[2], i), 'wb') as f:
        f.write(b'P5 %d %d 255\n' % (img.shape[1], img.shape[0])); f.write(img.tobytes())
    i0, i1 = np.searchsorted(ot, t0 + edges[i]), np.searchsorted(ot, t0 + edges[i+1])
    print('slice %d: t %.0f-%.0f s, %d scans, robot moved %.2f m, turned %.0f deg' % (i, edges[i], edges[i+1], len(ks),
          np.hypot(np.diff(ox[i0:i1]), np.diff(oy[i0:i1])).sum(), np.degrees(abs(np.diff(yu[i0:i1])).sum())))
