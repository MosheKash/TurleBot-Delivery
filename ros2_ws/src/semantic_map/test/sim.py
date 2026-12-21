"""Offline simulation: 2 m arena, boxes, noisy lidar and camera, wrong detections."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from semantic_map import core as C
RES = 0.01
# name, x0, y0, x1, y1, truth label
OBJ = [(-1, -1, 1, 1, C.BORDER), (.35, .3, .6, .52, C.HOUSE0), (-.6, .35, -.38, .6, C.HOUSE0+2),
       (.2, -.6, .42, -.38, C.OBSTACLE), (-.65, -.6, -.4, -.38, C.HOUSE0+1),
       (-.4, -.5, -.05, -.48, C.OBSTACLE)]  # thin wall touching the green house
def segs():
    out = []
    for x0, y0, x1, y1, l in OBJ:
        p = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        out += [(*p[i], *p[(i+1) % 4], l) for i in range(4)]
    return np.array(out, float)
S = segs()
def cast(o, ang):
    d = np.c_[np.cos(ang), np.sin(ang)][:, None]
    a, e = S[None, :, :2] - o, (S[:, 2:4] - S[:, :2])[None]
    cr = lambda p, q: p[..., 0]*q[..., 1] - p[..., 1]*q[..., 0]
    den = cr(d, e); den = np.where(abs(den) < 1e-9, 1e-9, den)
    t, s = cr(a, e)/den, cr(a, d)/den
    t = np.where((t > 1e-6) & (s >= 0) & (s <= 1), t, np.inf)
    k = t.argmin(1); return t[np.arange(len(ang)), k], np.where(k >= len(S)-4, 99, S[k, 4])
def build_map():
    n = 240; g = np.full((n, n), -1, np.int8); o = (-1.2, -1.2)
    c = np.arange(n)*RES - 1.2 + RES/2; X, Y = np.meshgrid(c, c)
    g[(abs(X) < 1) & (abs(Y) < 1)] = 0; truth = np.zeros((n, n), int)
    for x0, y0, x1, y1, l in OBJ:
        d = np.maximum(np.maximum(x0-X, X-x1), np.maximum(y0-Y, Y-y1))
        if l != C.BORDER:
            g[d < -.01] = -1
            if min(x1-x0, y1-y0) < .05:
                e = d <= .005; g[e] = 100; truth[e & (truth == 0)] = l; continue
        e = abs(d) <= .01; g[e] = 100; truth[e] = l
    return g, o, truth
def run(frames=540, w=.15, lag=.03, hfov_err=1., yaw_err=.5, jit=4, bad=.05, seed=0, wall_green=True):
    rng = np.random.default_rng(seed); truecam = C.Camera(); cam = C.Camera(hfov_deg=50+hfov_err, yaw_deg=yaw_err)
    vg = C.VoteGrid(size=4)
    for i in range(frames):
        th0 = i*.21; q = [(0,0),(.8,0),(.8,.75),(0,.75),(-.8,.75),(-.8,0),(-.1,-.2),(.75,-.75),(-.2,-.8)][(i//30) % 9]; pose = (*q, th0)
        ang = np.arange(250)*2*math.pi/250
        lid = np.array(pose[:2]) + -.032*np.array([math.cos(th0), math.sin(th0)])
        r, _ = cast(lid, ang+th0); r = r + rng.normal(0, .006, len(r))
        pts = np.c_[-.032 + r*np.cos(ang), r*np.sin(ang)]
        # camera sees the world with a timing lag while turning
        thc = th0 - w*lag; R = np.array([math.cos(thc), math.sin(thc)])
        co = np.array(pose[:2]) + truecam.x*R + truecam.y*np.array([-R[1], R[0]])
        u = np.arange(0, 640, 2); _, lab = cast(co, thc - np.arctan((u-320)/truecam.focal))
        boxes = []
        for k in range(4):
            on = u[(lab == C.HOUSE0+k) | ((lab == 99) & (k == 1) & wall_green)]
            if len(on) > 8:
                a, b = on.min()+rng.normal(0, jit), on.max()+rng.normal(0, jit)
                kk = rng.integers(4) if rng.random() < bad else k
                if rng.random() > .1: boxes.append((kk, a, b-a))
        if rng.random() < bad: boxes.append((rng.integers(4), rng.uniform(0, 500), 90))
        vg.add(C.transform(pts, pose), C.vote_points(pts, boxes, cam))
    return vg
def score(vg):
    g, o, truth = build_map(); n = g.shape[0]
    lab = C.classify(g, RES, o, vg, (n//2, n//2)); out = {}
    for l in sorted(set(truth.ravel()) - {0}):
        m = truth == l; out[l] = (float((lab[m] == l).mean()), float((lab[m] == C.UNKNOWN).mean()))
    occ = truth > 0; wrong = occ & (lab != truth) & (lab != C.UNKNOWN)
    dist = np.zeros(1)
    if wrong.any():  # distance from each wrong cell to the nearest true label change
        dist = np.concatenate([np.sqrt(((np.argwhere(wrong & (truth == l))[:, None] - np.argwhere(occ & (truth != l))[None])**2).sum(2)).min(1)*RES for l in set(truth[wrong])])
    return lab, out, wrong.sum()/occ.sum(), dist, C.house_list(lab, RES, o)
if __name__ == '__main__':
    for kw in ({}, dict(hfov_err=0, yaw_err=0, lag=0), dict(hfov_err=4), dict(yaw_err=2), dict(w=.5, lag=.1), dict(bad=.2), dict(wall_green=False)):
        lab, out, wr, dist, h = score(run(**kw))
        print(kw, 'wrong %.1f%%  spill p95 %.1f max %.1f cm' % (100*wr, 100*np.percentile(dist, 95), 100*dist.max()))
        print('   ', {int(k): '%.0f%% ok %.0f%% unk' % (100*a, 100*b) for k, (a, b) in out.items()}, [(x['color'], round(x['x'], 2), round(x['y'], 2)) for x in h])
