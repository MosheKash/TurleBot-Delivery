"""Tests and evaluation. Run: python test/test_scan_localizer.py [eval]"""
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from slam_tools import scan_localizer_core as C  # noqa: E402

DATA = os.path.join(HERE, 'data')
INC = 2 * math.pi / 1440
A = np.arange(1440) * INC


def load(n):
    d = np.load('%s/drive%d.npz' % (DATA, n))
    o = d['odom']
    t0 = o[0, 0]
    yu = np.unwrap(o[:, 3])
    st = d['fix_meta'][:, 0] - t0
    P = np.c_[tuple(np.interp(st, o[:, 0] - t0, q) for q in (o[:, 1], o[:, 2], yu))]
    G = np.load(DATA + ('/gt_grow.npy' if n == 2 else '/gt_grow3.npy'))
    gl = np.c_[tuple(np.interp(st, G[:, 0], q) for q in (G[:, 1], G[:, 2], np.unwrap(G[:, 3])))]
    gt = gl.copy()                           # lidar -> base
    gt[:, 0] += .030 * np.cos(gl[:, 2])
    gt[:, 1] += .030 * np.sin(gl[:, 2])
    return st, d['fix_R'], P, gt


def build(st, R, poses, t_end, res=.01, lo=-3.0, n=600):
    """Occupancy grid like slam_toolbox's: a scan every 5 cm, hit ratio > 0.1, 2+ passes."""
    hit, vis = np.zeros((n, n)), np.zeros((n, n))
    last = None
    for k in np.nonzero(st <= t_end)[0]:
        p = poses[k]
        if last is not None and np.hypot(*(p[:2] - last[:2])) < .05:
            continue
        last = p
        ok = np.isfinite(R[k]) & (R[k] > .12) & (R[k] < 5)
        r, a = R[k][ok], A[ok] + p[2]
        sx, sy = p[0] - .032 * math.cos(p[2]), p[1] - .032 * math.sin(p[2])
        f = np.arange(0, 5, res)
        m = f[None, :] < r[:, None] - res
        X, Y = sx + f * np.cos(a)[:, None], sy + f * np.sin(a)[:, None]
        i, j = ((X[m] - lo) / res).astype(int), ((Y[m] - lo) / res).astype(int)
        u = np.unique(np.clip(j, 0, n - 1) * n + np.clip(i, 0, n - 1))
        vis.ravel()[u] += 1
        i, j = ((sx + r * np.cos(a) - lo) / res).astype(int), ((sy + r * np.sin(a) - lo) / res).astype(int)
        u = np.unique(np.clip(j, 0, n - 1) * n + np.clip(i, 0, n - 1))
        hit.ravel()[u] += 1
    tot = vis + hit
    g = np.full((n, n), -1, np.int8)
    g[tot >= 1] = 0
    g[(hit >= 1) & (hit / np.maximum(tot, 1) > .1)] = 100
    return g, res, (lo, lo)


def track(st, R, P, grid, t0, cfg=None, start=None, hook=None, t1=1e9):
    L = C.Localizer(cfg)
    assert L.set_map(*grid)
    if start is not None:
        L.c = np.array(start, float)
    out = []
    for k in np.nonzero((st > t0) & (st < t1))[0]:
        r, o = R[k], P[k]
        if hook:
            r, o = hook(k, r, o)
        a = time.perf_counter()
        L.update(o, r, 0.0, INC)
        ms = 1e3 * (time.perf_counter() - a)
        out.append((st[k], *C.compose(L.c, o), ms, L.state == 'tracking', L.info.get('inlier', 0), k))
    return np.array(out), L


def errs(out, gt):
    g = gt[out[:, 7].astype(int)]
    return (np.degrees(np.abs((out[:, 3] - g[:, 2] + math.pi) % (2 * math.pi) - math.pi)),
            np.hypot(out[:, 1] - g[:, 0], out[:, 2] - g[:, 1]) * 100)


def rep(name, out, gt):
    y, d = errs(out, gt)
    print('%-34s n %4d yaw med %.2f p95 %.2f max %.2f end %.2f deg | pos med %.1f p95 %.1f max %.1f cm | '
          'track %3.0f%% | ms med %.1f p95 %.1f max %.1f' % (
              name, len(out), np.median(y), np.percentile(y, 95), y.max(), np.median(y[-15:]), np.median(d),
              np.percentile(d, 95), d.max(), 100 * out[:, 5].mean(),
              np.median(out[:, 4]), np.percentile(out[:, 4], 95), out[:, 4].max()))


def test_distance_field():
    rng = np.random.default_rng(0)
    o = rng.random((40, 50)) < .02
    d = C.distance_field(o, .01, .2)
    r, c = np.nonzero(o)
    jj, ii = np.mgrid[:40, :50]
    e = np.sqrt(((jj[..., None] - r) ** 2 + (ii[..., None] - c) ** 2).min(-1)) * .01
    assert np.abs(d - np.minimum(e, .2)).max() < 1e-5


def test_compose_inverse():
    a = np.array([.3, -1, 2.])
    assert np.abs(C.compose(a, C.inverse(a))).max() < 1e-12


def test_identity_until_frozen():
    L = C.Localizer()
    assert np.all(L.update((1, 2, 3), np.ones(1440), 0., INC) == 0)


def test_square_room_is_ambiguous():
    n = 300
    g = np.zeros((n, n), np.int8)
    g[50, 50:251] = g[250, 50:251] = g[50:251, 50] = g[50:251, 250] = 100
    cfg = C.Config()
    f = C.Field(g, .01, (-1.5, -1.5), cfg)
    f.free_xy = f.free_xy[(np.abs(f.free_xy) < .95).all(1)]
    ca, sa = np.cos(A), np.sin(A)
    r = np.minimum(np.where(np.abs(ca) > 1e-9, 1 / np.maximum(np.abs(ca), 1e-9), 9),
                   np.where(np.abs(sa) > 1e-9, 1 / np.maximum(np.abs(sa), 1e-9), 9))
    p = C.scan_points(r, 0., INC, C.Config(lidar_x=0.))
    v, info = C.wide_search(f, p, np.zeros(3), cfg, True)
    assert v is None and info['why'] == 'ambiguous', info


def test_tracks_and_recovers():
    st, R, P, gt = load(3)
    g = build(st, R, gt, 45)
    out, _ = track(st, R, P, g, 45, start=C.compose(gt[np.searchsorted(st, 45)], C.inverse(P[np.searchsorted(st, 45)])))
    y, d = errs(out, gt)
    assert np.percentile(y, 95) < 2.0 and np.percentile(d, 95) < 5


def evaluate():
    for n, times in ((2, (112, 130, 150, 165)), (3, (12, 24, 36, 48))):
        st, R, P, gt = load(n)
        for kind in ('odom', 'truth'):
            for T in times:
                g = build(st, R, P if kind == 'odom' else gt, T)
                k = np.searchsorted(st, T)
                s = np.zeros(3) if kind == 'odom' else C.compose(gt[k], C.inverse(P[k]))
                out, L = track(st, R, P, g, T, start=s)
                rep('drive%d %s-map frozen %ds' % (n, kind, T), out, gt)
        e = P[-1, 2] - gt[-1, 2]
        print('   (odometry alone: end yaw error %.2f deg)' % math.degrees(e))


def extras():
    print('--- independent closure: scans matched to start-only still scans ---')
    for n, t_end, checks in ((2, 50, (165, 168, 171, 174, 177)), (3, 4.5, (48, 51, 54, 57))):
        st, R, P, gt = load(n)
        ks = np.nonzero((st > (2 if n == 2 else 0)) & (st < t_end))[0][::3]
        pts = np.vstack([np.c_[C.transform(C.scan_points(R[k], 0., INC, C.Config(n_points=1440)), P[k])] for k in ks])
        g = np.zeros((600, 600), np.int8)
        ij = ((pts + 3) / .01).astype(int)
        g[ij[:, 1], ij[:, 0]] = 100
        cfg = C.Config()
        f = C.Field(g, .01, (-3., -3.), cfg)
        maps = {'odom': build(st, R, P, st[-1] * (.8 if n == 2 else .5)), 'truth': build(st, R, gt, st[-1] * (.8 if n == 2 else .5))}
        t0 = st[-1] * (.8 if n == 2 else .5)
        k0 = np.searchsorted(st, t0)
        runs = {'odom': track(st, R, P, maps['odom'], t0)[0],
                'truth': track(st, R, P, maps['truth'], t0, start=C.compose(gt[k0], C.inverse(P[k0])))[0]}
        for tq in checks:
            k = int(np.argmin(np.abs(st - tq)))
            if st[k] <= t0:
                continue
            p = C.scan_points(R[k], 0., INC, cfg)
            v, info = C.wide_search(f, p, gt[k], C.Config(rec_inlier=.6, max_resid=.03))
            if v is None:
                print('drive%d t%d start-only search refused: %s' % (n, tq, info))
                continue
            row = ['drive%d t%d (inl %.2f ratio %.1f)' % (n, tq, info['inlier'], info['ratio'])]
            row.append('odometry %+.2f' % math.degrees(C.wrap(P[k, 2] - v[2])))
            for m, o in runs.items():
                q = o[o[:, 7] == k][0]
                row.append('%s-map %+.2f deg %.1f cm' % (m, math.degrees(C.wrap(q[3] - v[2])), 100 * np.hypot(q[1] - v[0], q[2] - v[1])))
            print('  '.join(row))
    print('--- stress, truth-map (map-relative error) ---')
    for n, T in ((2, 130), (3, 30)):
        st, R, P, gt = load(n)
        g = build(st, R, gt, T)
        k0 = np.searchsorted(st, T)
        s0 = C.compose(gt[k0], C.inverse(P[k0]))
        rng = np.random.default_rng(1)

        def go(name, grid=g, hook=None, cfg=None):
            rng.bit_generator.state = np.random.default_rng(1).bit_generator.state
            out, L = track(st, R, P, grid, T, start=s0, hook=hook, cfg=cfg)
            rep('drive%d %s' % (n, name), out, gt)

        go('baseline')
        g2 = g[0].copy()                          # remove interior objects from the map
        rr, cc = np.nonzero(g2 == 100)
        m = 40
        inner = np.zeros_like(g2, bool)
        inner[rr.min() + m:rr.max() - m, cc.min() + m:cc.max() - m] = True
        g2[inner & (g2 == 100)] = 0
        go('all inner objects gone from map', (g2, g[1], g[2]))
        g3 = g[0].copy()                          # phantom 25 cm box in the map
        yy, xx = (int((gt[k0, 1] + .5 + 3) / .01), int((gt[k0, 0] + 3) / .01))
        g3[yy:yy + 25, xx:xx + 25] = 100
        go('extra box in map', (g3, g[1], g[2]))

        def block(k, r, o, deg=90):               # something close in front of 90 deg of beams
            r = r.copy()
            m = np.isfinite(r[:int(deg * 4)])
            r[:int(deg * 4)][m] = np.minimum(r[:int(deg * 4)][m], .35)
            return r, o
        go('90 deg of beams blocked', hook=block)
        go('150 deg of beams blocked', hook=lambda k, r, o: block(k, r, o, 150))
        go('1 cm noise + 30% dropout', hook=lambda k, r, o: (np.where(rng.random(1440) < .3, np.inf, r + rng.normal(0, .01, 1440)), o))

        def drift(scale):
            def h(k, r, o):
                q = C.compose(C.inverse(P[k0]), o)
                th = scale * (P[k, 2] - P[k0, 2])
                return r, C.compose(P[k0], C.compose((0, 0, 0), np.array([q[0], q[1], q[2] + th])))
            return h
        go('odom yaw scaled +5%', hook=drift(.05))
        go('odom yaw scaled +15%', hook=drift(.15))

        def kick(dx, dth):
            def h(k, r, o):
                return (r, C.compose(o, np.array([dx, 0, math.radians(dth)]))) if st[k] > T + 5 else (r, o)
            return h
        go('slip 5 cm / 4 deg', hook=kick(.05, 4))
        go('slip 25 cm / 15 deg', hook=kick(.25, 15))
        go('slip 10 cm / 60 deg', hook=kick(.10, 60))
        go('kidnap 0 / 90 deg', hook=kick(0, 90))
        go('no scans for 4 s', hook=lambda k, r, o: (np.full(1440, np.inf), o) if T + 5 < st[k] < T + 9 else (r, o))
        for pts in (150, 600):
            go('%d points' % pts, cfg=C.Config(n_points=pts))
        for gn in (.1, 1.0):
            go('gain %.1f' % gn, cfg=C.Config(gain=gn))
    print('--- cross-drive: whole drive-2 map, track drive 3 (something moved) ---')
    st2, R2, P2, gt2 = load(2)
    st, R, P, gt = load(3)
    for name, g in (('truth map', build(st2, R2, gt2, 185)), ('odom map', build(st2, R2, P2, 185))):
        cfg = C.Config()
        f = C.Field(*g, cfg)
        k0 = 5
        v, info = C.wide_search(f, C.scan_points(R[k0], 0., INC, cfg), None, C.Config(rec_inlier=.6, rec_ratio=1.0), True)
        print(name, 'global init', None if v is None else np.r_[v[:2], math.degrees(v[2])].round(2), info)
        if v is None:
            continue
        out, L = track(st, R, P, g, st[k0], start=C.compose(v, C.inverse(P[k0])))
        # truth only known up to one rigid offset between the drives: remove it at the start
        a = C.compose(v, C.inverse(gt[k0]))
        g3 = np.array([C.compose(a, q) for q in gt])
        rep('drive3 in drive2 ' + name, out, g3)
        print('   mean inlier %.2f, min 5%% %.2f' % (out[:, 6].mean(), np.percentile(out[:, 6], 5)))
    t = time.perf_counter()
    C.Field(*build(st, R, gt, 60), C.Config())
    print('map build+field %.0f ms' % (1e3 * (time.perf_counter() - t)))
    g = build(st, R, gt, 60)
    t = time.perf_counter(); f = C.Field(*g, C.Config()); print('field only %.0f ms' % (1e3 * (time.perf_counter() - t)))
    p = C.scan_points(R[300], 0., INC, C.Config())
    for w in (False, True):
        t = time.perf_counter(); C.wide_search(f, p, gt[300], C.Config(), w); print('wide search whole=%s %.0f ms' % (w, 1e3 * (time.perf_counter() - t)))


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k)
    if 'eval' in sys.argv:
        evaluate()
    if 'extras' in sys.argv:
        extras()
