import sys, json, math, numpy as np, cv2
sys.path.insert(0, 'ros2_ws/src/semantic_map')
from semantic_map import core
d = np.load(sys.argv[1], allow_pickle=True)
pgm = cv2.imread(sys.argv[2], -1)[::-1]
g = np.where(pgm == 0, 100, np.where(pgm == 254, 0, -1)).astype(np.int8)
res, org = 0.01, tuple(float(x) for x in sys.argv[3].split(','))
O, M, SM, SC = d['odom'], d['m2o'], d['scan_meta'], d['scans']
yu = np.unwrap(O[:, 3])
def op(t): return np.array([np.interp(t, O[:, 0], O[:, 1]), np.interp(t, O[:, 0], O[:, 2]), np.interp(t, O[:, 0], yu)])
def m2o(t):
    if not len(M): return (0, 0, 0)
    k = max(0, np.searchsorted(M[:, 0], t) - 1); return tuple(M[k, 1:])
cam = core.Camera(**json.loads(sys.argv[4]) if len(sys.argv) > 4 else {})
V = core.VoteGrid(8.0)
frames = {}
for t, col, x, y, w, h, c in d['dets']:
    frames.setdefault(t, [])
    if col: frames[t].append((core.COLORS.index(col), x, y, w, h))
st = SM[:, 0]; stats = dict(used=0, turning=0, noscan=0)
LX = -0.032
for t in sorted(frames):
    s = int(np.argmin(abs(st - t)))
    if abs(st[s] - t) > 0.12: stats['noscan'] += 1; continue
    a, b = op(t), op(t - 0.1)
    if abs(a[2] - b[2]) / 0.1 > 0.2: stats['turning'] += 1; continue
    r = np.asarray(SC[s], float); amin, inc, rmin, rmax = SM[s, 1:]
    ok = np.isfinite(r) & (r >= rmin) & (r <= rmax); ang = amin + np.nonzero(ok)[0] * inc
    pts = np.c_[r[ok] * np.cos(ang), r[ok] * np.sin(ang)]
    so = op(st[s]); lid = (so[0] + LX * math.cos(so[2]), so[1] + LX * math.sin(so[2]), so[2])
    odom_pts = core.transform(pts, lid)
    c_, s_ = math.cos(-a[2]), math.sin(-a[2]); dd = odom_pts - a[:2]
    base = np.c_[c_ * dd[:, 0] - s_ * dd[:, 1], s_ * dd[:, 0] + c_ * dd[:, 1]]
    V.add(core.transform(odom_pts, m2o(t)), core.vote_points(base, [(c, x, w) for c, x, y, w, h in core.drop_nested(frames[t])], cam)); stats['used'] += 1
print('frames', stats)
rob = op(O[-1, 0]); mo = m2o(O[-1, 0]); c_, s_ = math.cos(mo[2]), math.sin(mo[2])
rx, ry = mo[0] + c_ * rob[0] - s_ * rob[1], mo[1] + s_ * rob[0] + c_ * rob[1]
seed = (int((ry - org[1]) / res), int((rx - org[0]) / res))
lab = core.classify(g, res, org, V, seed)
print('houses', [(h['color'], round(h['x'], 2), round(h['y'], 2), h['cells']) for h in core.house_list(lab, res, org)])
sv = V.sample(g.shape, res, org); body = core.solid_bodies(g, res, seed)
st_ = json.loads(d['status'][-1][1])
for o in st_['objects']:
    c0, c1 = int((o['x0'] - org[0]) / res) - 3, int((o['x1'] - org[0]) / res) + 4
    r0, r1 = int((o['y0'] - org[1]) / res) - 3, int((o['y1'] - org[1]) / res) + 4
    occ = g[r0:r1, c0:c1] >= 65; v = sv[r0:r1, c0:c1][occ]; L = lab[r0:r1, c0:c1][occ]
    tot = v.sum(1); seen = tot >= 4
    print('obj (%.2f,%.2f) occ %d | cells seen %d | summed votes not/r/g/b/p %s | in closed body %d | labels %s' % (
        (o['x0'] + o['x1']) / 2, (o['y0'] + o['y1']) / 2, occ.sum(), seen.sum(), v.sum(0).round().astype(int).tolist(),
        (body[r0:r1, c0:c1][occ] > 0).sum(), dict(zip(*[x.tolist() for x in np.unique(L, return_counts=True)]))))
im = np.full(g.shape + (3,), 205, np.uint8); im[g == 0] = 255
for l, cc in ((1, (0, 0, 0)), (2, (90, 90, 90)), (3, (43, 90, 139)), (10, (0, 0, 255)), (11, (0, 160, 0)), (12, (255, 80, 0)), (13, (200, 0, 160))): im[lab == l] = cc
cv2.imwrite(sys.argv[5] if len(sys.argv) > 5 else 'rep.png', cv2.resize(im[::-1], None, fx=3, fy=3, interpolation=0))
