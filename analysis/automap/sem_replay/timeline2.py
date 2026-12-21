import sys, math, json, numpy as np
sys.path[:0] = ['ros2_ws/src/semantic_map', 'ros2_ws/src/slam_tools/test']
import rebuild_maps as rm
rm.N, rm.ORG = 500, np.array([-0.5, -0.5])
from semantic_map import core
d = np.load(sys.argv[1] if len(sys.argv) > 1 else 'data/slam/20261208_run2/run2.npz', allow_pickle=True)
O, SM, SC = d['odom'], d['scan_meta'], d['scans']; yu = np.unwrap(O[:, 3]); t0 = O[0, 0]
op = lambda t: np.array([np.interp(t, O[:, 0], O[:, 1]), np.interp(t, O[:, 0], O[:, 2]), np.interp(t, O[:, 0], yu)])
cam = core.Camera(hfov_deg=48, yaw_deg=6, x=0.12, y=0.0)
frames = {}
for t, col, x, y, w, h, c in d['dets']:
    frames.setdefault(t, [])
    if col: frames[t].append((core.COLORS.index(col), x, y, w, h))
OBJ = [('purple', (1.80, 1.62), 3), ('green', (0.87, 2.24), 1), ('blue', (0.99, 1.63), 2), ('red', (1.63, 2.35), 0)]
st = SM[:, 0]; B = rm.Builder(); V = core.VoteGrid(8.0); last = None; q = 0
events = []; seen_t = {n: [] for n, _, _ in OBJ}
T = sorted(frames); nxt = T[0] + 2
def snapshot(t):
    g = B.grid(); p = op(t); seed = (int((p[1] - rm.ORG[1]) / rm.RES), int((p[0] - rm.ORG[0]) / rm.RES))
    lab = core.classify(g, rm.RES, tuple(rm.ORG), V, seed); body = core.solid_bodies(g, rm.RES, seed)
    sv = V.sample(g.shape, rm.RES, tuple(rm.ORG))
    row = [round(t - t0)]
    for n, (cx, cy), ci in OBJ:
        r0, r1 = int((cy - .2 - rm.ORG[1]) / rm.RES), int((cy + .2 - rm.ORG[1]) / rm.RES)
        c0, c1 = int((cx - .2 - rm.ORG[0]) / rm.RES), int((cx + .2 - rm.ORG[0]) / rm.RES)
        occ = g[r0:r1, c0:c1] >= 65; s = sv[r0:r1, c0:c1]; tot = s.sum(2)
        votes_ok = occ & (tot >= 4) & (s[..., ci + 1] >= 2) & (s[..., ci + 1] > .5 * (s[..., 1:].sum(2) + .4 * s[..., 0]))
        L = lab[r0:r1, c0:c1]
        row.append((int(occ.sum()), int(votes_ok.sum()), int((body[r0:r1, c0:c1][occ] > 0).sum()), int((L == 10 + ci).sum()), int((L == 3).sum())))
    return row
for t in T:
    while q < len(st) and st[q] <= t:
        p = op(st[q])
        if last is None or np.hypot(*(p[:2] - last[:2])) >= .045 or abs(p[2] - last[2]) >= .1: B.add(p, np.asarray(SC[q], float)); last = p
        q += 1
    s = int(np.argmin(abs(st - t)))
    a, b = op(t), op(t - 0.1)
    if abs(st[s] - t) <= .12 and abs(a[2] - b[2]) / .1 <= .2:
        r = np.asarray(SC[s], float); ok = np.isfinite(r) & (r >= SM[s, 3]) & (r <= SM[s, 4]); ang = np.nonzero(ok)[0] * SM[s, 2]
        pts = np.c_[r[ok] * np.cos(ang), r[ok] * np.sin(ang)]; so = op(st[s])
        od = core.transform(pts, (so[0] - .032 * math.cos(so[2]), so[1] - .032 * math.sin(so[2]), so[2]))
        c_, s_ = math.cos(-a[2]), math.sin(-a[2]); dd = od - a[:2]
        V.add(od, core.vote_points(np.c_[c_ * dd[:, 0] - s_ * dd[:, 1], s_ * dd[:, 0] + c_ * dd[:, 1]], [(c, x, w) for c, x, y, w, h in core.drop_nested(frames[t])], cam))
    for col, x, y_, w, h in frames[t]:
        seen_t[core.COLORS[col]].append(round(t - t0))
    if t >= nxt:
        nxt = t + 2; events.append(snapshot(t))
print('object cells: (occupied, cells whose votes pass, cells in closed body, cells labeled its color, cells labeled obstacle)')
print('t   ' + '  '.join('%-22s' % n for n, _, _ in OBJ))
for e in events: print('%3d ' % e[0] + '  '.join('%-22s' % str(x) for x in e[1:]))
for n in seen_t: print(n, 'detected at seconds', sorted(set(seen_t[n]))[:40])
