"""2D simulator for driver.py on the recorded arena maps (needs scipy: laptop only).

Odometry-only SLAM is imitated: scans are drawn into a 1 cm grid at the DRIFTED odometry pose every
5 cm of travel. Collisions are judged against the true arena: robot disc 0.105 m, plus the camera
tip 0.12 m ahead. Usage: sim.py [runs] [scenario ...]
Env: SIM_VIEWCAP (180; 0 = robot default), SIM_GAP (0.05 lens-to-face final approach; 0 = off).
"""
import math
import os
import sys
# One math thread per process: the runs already use every core, and more threads only fight.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, label, binary_closing, binary_fill_holes
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../arena_nav'))
import planner                                       # noqa: E402
from driver import Driver                            # noqa: E402
from explore import patches, viewpoint               # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../slam_tools/slam_tools'))
from map_complete import assess, Supervisor          # noqa: E402
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../slam_tools/test/data/')
MAPS = ['map_20261203_201854.pgm', 'map_20261203_204441.pgm']
RES, L = 0.01, -0.031
PAD = 30


def read_pgm(p):
    import re
    b = open(p, 'rb').read()
    h = re.match(rb'P5\s+(?:#.*\n)?(\d+)\s+(\d+)\s+(\d+)\s', b)
    return np.frombuffer(b[h.end():], np.uint8).reshape(int(h[2]), int(h[1]))[::-1]


def truth(i):
    a = read_pgm(D + MAPS[i])
    occ = a < 50
    lab, n = label(occ, np.ones((3, 3)))
    sz = np.bincount(lab.ravel())
    occ = occ & (sz[lab] >= 12)                       # drop speckle
    occ = binary_closing(np.pad(occ, PAD), np.ones((5, 5)))
    free, n = label(~occ)
    big = np.argmax(np.bincount(free[np.pad(a > 250, PAD)])[1:]) + 1
    room = free == big                                # everything else is solid
    return ~room


class Sim:
    def __init__(self, mi, seed, scen):
        self.rng = np.random.default_rng(seed)
        self.scen = scen
        self.occ = truth(mi)
        self.relight()
        H, W = self.occ.shape
        g = np.argwhere(self.dist > 0.17)
        r, c = g[self.rng.integers(len(g))]
        self.p = np.array([c * RES, r * RES, self.rng.uniform(-math.pi, math.pi)])
        self.p0 = self.p.copy()
        self.o = np.zeros(3)                          # odometry = map frame
        self.v = np.zeros(2)
        self.cmd = np.zeros(2)
        self.queue = [np.zeros(2)] * 2                # 0.1 s actuation delay
        d = {'drift3': 3.0, 'drift05': 0.5, 'nodrift': 0.0}.get(scen, 1.0)
        self.kyaw = self.rng.normal(0, .009) * d
        self.kdist = self.rng.normal(0, .12) * d / 10  # rad per metre, so about 3 deg over a 4 m lap
        self.kdist += self.rng.choice([-1, 1]) * .008 * d
        self.kscale = 1 + self.rng.normal(0, .01) * d
        self.size = int(max(H, W) * 2.2)
        self.hit = np.zeros((self.size, self.size), np.int32)
        self.pas = np.zeros_like(self.hit)
        self.org = (-self.size * RES / 2,) * 2
        self.last = None
        self.frozen = False
        self.corr = None
        self.coll = self.tip = False
        self.mind = 9.0
        self.t = 0.0

    def relight(self):
        self.dist = edt(~self.occ) * RES

    def at(self, x, y):
        r = np.clip((np.asarray(y) / RES).astype(int), 0, self.occ.shape[0] - 1)
        c = np.clip((np.asarray(x) / RES).astype(int), 0, self.occ.shape[1] - 1)
        return self.dist[r, c]

    def move(self, dt, stuck):
        self.queue.append(self.cmd.copy())
        want = self.queue.pop(0)
        lim = np.array([.4, 3.0]) * dt
        self.v = self.v + np.clip(want - self.v, -lim, lim)
        v, w = self.v * (1 + self.rng.normal(0, .04, 2))
        if stuck:
            v = w = 0.0
        self.odo = getattr(self, 'odo', 0) + abs(v) * dt
        n = self.p + [v * math.cos(self.p[2]) * dt, v * math.sin(self.p[2]) * dt, w * dt]
        self.p = n
        dth = w * dt * (1 + self.kyaw) + abs(v) * dt * self.kdist + self.rng.normal(0, .0004)
        ds = v * dt * self.kscale
        self.o = self.o + [ds * math.cos(self.o[2] + dth / 2), ds * math.sin(self.o[2] + dth / 2), dth]
        m = float(self.at(*self.p[:2]))
        self.mind = min(self.mind, m)
        self.coll |= m < 0.100                        # disc, less half a cell of map rounding
        x, y, h = self.p
        self.tip |= float(self.at(x + .12 * math.cos(h), y + .12 * math.sin(h))) < 0.005

    def scan(self, n=360):
        x, y, h = self.p
        lx, ly = x + L * math.cos(h), y + L * math.sin(h)
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        t = np.zeros(n)
        for _ in range(45):
            d = self.at(lx + t * np.cos(a + h), ly + t * np.sin(a + h))
            t = np.where(d > .005, t + np.maximum(d - .004, .004), t)
        r = t + self.rng.normal(0, .006, n)
        r[(r < .12) | (self.rng.random(n) < .02)] = np.inf
        return a, r

    def slam(self, a, r):
        if self.frozen:
            return
        if self.last is not None and np.hypot(*(self.o[:2] - self.last)) < .05:
            return
        self.last = self.o[:2].copy()
        x, y, h = self.o
        lx, ly = x + L * math.cos(h), y + L * math.sin(h)
        # densify to 1440 beams as the real grid has 0.25 deg bins: interpolate neighbours that agree
        k = np.isfinite(r)
        A, R = a[k] + h, r[k]
        n = np.arange(0, R.max() + RES, RES)
        X = lx + np.outer(np.cos(A), n)
        Y = ly + np.outer(np.sin(A), n)
        keep = n[None] < (R - RES * .8)[:, None]
        ci = ((X - self.org[0]) / RES).astype(int)[keep]
        ri = ((Y - self.org[1]) / RES).astype(int)[keep]
        np.add.at(self.pas, (ri, ci), 1)
        # the real 1440 beams hit more cells than 360 do: fill along the gap between neighbours
        hx, hy = lx + R * np.cos(A), ly + R * np.sin(A)
        for f in (0, .25, .5, .75):
            j = np.hypot(np.roll(hx, -1) - hx, np.roll(hy, -1) - hy) < .06
            fx = hx + f * (np.roll(hx, -1) - hx) * j
            fy = hy + f * (np.roll(hy, -1) - hy) * j
            c, rr = ((fx - self.org[0]) / RES).astype(int), ((fy - self.org[1]) / RES).astype(int)
            np.add.at(self.hit, (rr, c), 1)
            np.add.at(self.pas, (rr, c), 1)

    def grid(self):
        g = np.full(self.hit.shape, -1, np.int8)
        n = self.pas >= 2
        g[n] = 0
        g[n & (self.hit > .1 * self.pas)] = 100
        # the real /map covers only the known area: crop
        ii = np.argwhere(g >= 0)
        if len(ii) == 0:
            return g, RES, self.org
        (r0, c0), (r1, c1) = ii.min(0), ii.max(0) + 1
        return g[r0:r1, c0:c1], RES, (self.org[0] + c0 * RES, self.org[1] + r0 * RES)

    def true_coverage(self):
        """Share of truly free cells (seen from the robot's connected room) known in the map."""
        m = np.argwhere(self.dist > .03)
        x, y = m[:, 1] * RES - self.p0[0], m[:, 0] * RES - self.p0[1]
        c, s = math.cos(-self.p0[2]), math.sin(-self.p0[2])
        u, v = c * x - s * y, s * x + c * y
        ri, ci = ((v - self.org[1]) / RES).astype(int), ((u - self.org[0]) / RES).astype(int)
        k = (ri >= 0) & (ci >= 0) & (ri < self.size) & (ci < self.size)
        return float((self.pas[ri[k], ci[k]] >= 2).mean())

    def lens_gap(self):
        """True distance from the lens (FRONT ahead of the centre) to the first solid cell straight ahead."""
        x, y, h = self.p
        c, q = math.cos(h), math.sin(h)
        t = 0.0
        while t < 1.0:
            d = float(self.at(x + (.125 + t) * c, y + (.125 + t) * q))
            if d < .005:
                break
            t += max(d - .004, .002)
        return t


def standin_complete(sim, pose):
    """Independent of map_supervisor: no frontier patch that a 0.105 m robot could still look at."""
    d, res, o = sim.grid()
    g = planner.Grid(d, res, o)
    g.ok = g.free & (g.clear >= .105)
    cost, _ = planner.search(g, pose[:2])
    return not any(viewpoint(g, cost, x, y) for x, y, n in patches(d, res, o, 12))


def run(args):
    mi, seed, scen = args
    s = Sim(mi, seed, scen)
    rng = np.random.default_rng(seed + 10 ** 6)
    logs = []
    d = Driver(lambda l, a: s.cmd.__setitem__(slice(None), (l, a)), enabled=True, log=logs.append,
               view_cap=float(os.environ.get('SIM_VIEWCAP', 180)),  # 0 = no house visits (robot default)
               approach_gap=float(os.environ.get('SIM_GAP', .05)))
    d.on_manual(0.0, False)
    d.explore()
    dt, t, out = 0.05, 0.0, dict(map=mi, seed=seed, scen=scen)
    fault = rng.uniform(8, 25)
    sup, ass, sup_id = Supervisor(dict(timeout_s=float(os.environ.get("SUP_T", 400)), stale_s=45.0, edges_s=150.0)), None, 'same'
    phase, legs, res = 'explore', [], []
    coll_at = None
    tip_at = None
    used_frozen = 0
    over = 0.0
    tf_ = 1e9
    while t < 760:
        t += dt
        k = int(round(t / dt))
        in_fault = fault < t < fault + (2.5 if scen != 'deadscan' else 1e9)
        s.move(dt, scen == 'stuck' and fault < t < fault + 5)
        if s.coll and coll_at is None:
            coll_at = (round(t, 1), phase, d.mode, round(s.mind, 3), tuple(np.round(s.v, 2)))
        if s.tip and tip_at is None:
            tip_at = (round(t, 1), phase, d.mode)
        pose = s.o.copy()
        if s.frozen and s.corr is not None:           # stand-in for scan_localizer
            pose = s.corr()
        if not (scen in ('scandrop', 'deadscan') and in_fault) and k % 2 == 0:
            a, r = s.scan()
            f = np.isfinite(r)
            d.on_scan(t, np.c_[L + r[f] * np.cos(a[f]), r[f] * np.sin(a[f])])
            s.slam(a, r)
        if not (scen == 'odomdrop' and in_fault):
            d.on_odom(t, *s.o)
            d.on_pose(t, tuple(pose))
        if k % 6 == 0 and not s.frozen:
            d.on_map(*s.grid())
        if scen == 'newobst' and 'obst' not in out and t > fault and d.mode == 'follow' and d.fol:
            # drop a 14 cm box on the path 0.35-0.6 m ahead, in the true world
            gx, gy = d.fol.path[-1]
            dx, dy = gx - s.o[0], gy - s.o[1]
            L_ = math.hypot(dx, dy)
            if L_ > .45:
                rot = s.p[2] - s.o[2]
                f = .45 / L_
                bx = s.p[0] + f * (math.cos(rot) * dx - math.sin(rot) * dy)
                by = s.p[1] + f * (math.sin(rot) * dx + math.cos(rot) * dy)
                if math.hypot(bx - s.p[0], by - s.p[1]) > .3:
                    r0, c0 = int(by / RES), int(bx / RES)
                    s.occ[r0 - 7:r0 + 7, c0 - 7:c0 + 7] = True
                    s.relight()
                    out['obst'] = True
        if scen == 'reset' and 'reset' not in out and t > fault:
            out['reset'] = True
            s.hit[:] = 0
            s.pas[:] = 0
            s.last = None
            d.reset()
            d.on_frozen(True)                         # stale latched value must be ignored
            d.on_frozen(False)
            sup, ass = Supervisor(), None
        if scen == 'stopresume' and abs(t - fault) < dt / 2:
            d.cancel()
            d.cancel()
            s_before = d.home
        if scen == 'stopresume' and abs(t - fault - 3) < dt / 2:
            over = max(over, abs(s.v[0]), abs(s.v[1]))
            d.explore()
            out['home_kept'] = d.home == s_before
        if k % 20 == 0 and not (scen == 'manual' and fault < t < fault + 6):
            d.on_manual(t, False)
        if scen == 'manual' and abs(t - fault) < dt / 2:
            d.on_manual(t, True)
            out['man'] = [d.poll()]
        if scen == 'manual' and abs(t - fault - 5.5) < dt / 2:
            out['man'] += [d.poll(), float(abs(s.v).max())]
        if scen == 'manual' and abs(t - fault - 8.5) < dt / 2:
            out['man'] += [d.poll()]
            h0 = d.home
            d.explore()
            out['man'] += [d.poll(), d.home == h0]
        if k % 10 == 0 and not (scen == 'noloc' and t > tf_ + 20):
            d.on_localizer(t, dict(state='lost' if scen == 'lost' and t > tf_ + 20 else 'tracking'))
        if k % 2 == 0:
            d.step(t)
            if abs(s.cmd[0]) > .1201 or abs(s.cmd[1]) > .801:
                out['cap'] = True
        if phase == 'explore' and not s.frozen and k % 10 == 0 and s.last is not None:
            G = s.grid()
            if assess and k % 20 == 0:
                ass = assess(G[0], G[1], G[2], pose[:2])
            elif k % 20 == 0:
                ass = dict(complete=standin_complete(s, pose), reasons=[], frontiers=[])
            still = float(np.abs(s.v).max()) < .01
            acts = sup.update(t, ass, still, sup_id) if ass else []
            if ('freeze',) in acts:
                s.frozen = True
                sup.on_freeze(True)
                out['cov'] = s.true_coverage()
                if scen != 'nocorr':
                    fx, fp = s.o.copy(), s.p.copy()

                    def corr(fx=fx, fp=fp):
                        e = s.p - fp
                        rot = fx[2] - fp[2]
                        c, q = math.cos(rot), math.sin(rot)
                        n = rng.normal(0, [.008, .008, .008])
                        return np.array([fx[0] + c * e[0] - q * e[1], fx[1] + q * e[0] + c * e[1],
                                         fx[2] + e[2]]) + n
                    s.corr = corr
            if not (scen == 'nostatus' and t > fault):
                d.on_status(t, dict(state=sup.state, reason=sup.reason, stop=sup.state != 'mapping',
                                    frontiers=(ass or {}).get('frontiers', []),
                                    complete=bool((ass or {}).get('complete')),
                                    square=(ass or {}).get('square')))
        if phase == 'explore' and s.frozen and k % 10 == 0:
            acts = sup.update(t, ass, True, 'same')
            if ('save',) in acts:
                sup.on_saved(True)
            if ('frozen', True) in acts:
                out['t_frozen'], out['odo'] = t, round(s.odo, 1)
                tf_ = t
                d.on_frozen(True)
            if scen != 'nostatus':
                d.on_status(t, dict(state=sup.state, reason=sup.reason, stop=sup.state != 'frozen',
                                    objects=(ass or {}).get('objects', [])))
        if d.poll() in ('arrived', 'failed'):
            res.append((phase, d.poll(), d.why, round(t, 1)))
            if phase == 'explore':
                vs = d.view_status()
                out['view'] = [x['sides'] for x in vs['viewed']], [x['why'] for x in vs['skipped']]
                if d.poll() == 'failed':
                    break
                # deliver to up to 4 objects found in the frozen map, then home
                g = s.grid()
                G = planner.Grid(*g)
                lab, n = label(G.occ, np.ones((3, 3)))
                box = []
                for q in range(1, n + 1):
                    rr, cc = np.nonzero(lab == q)
                    w, h = (np.ptp(cc) + 1) * G.cell, (np.ptp(rr) + 1) * G.cell
                    if .10 < w < .45 and .10 < h < .45:
                        x0, y0 = G.xy(rr.min(), cc.min())
                        x1, y1 = G.xy(rr.max(), cc.max())
                        box.append(dict(color=str(q), x=(x0 + x1) / 2, y=(y0 + y1) / 2, w=w, h=h))
                legs = [('house', b) for b in box[:4]] + [('home', None)]
            elif phase == 'house' and d.poll() == 'arrived':
                b = out['b']
                e = math.hypot(max(abs(pose[0] - b['x']) - b['w'] / 2, 0), max(abs(pose[1] - b['y']) - b['h'] / 2, 0))
                y = (math.atan2(b['y'] - pose[1], b['x'] - pose[0]) - pose[2] + math.pi) % (2 * math.pi) - math.pi
                out.setdefault('hd', []).append((round(e, 3), round(abs(y), 3)))
                # true lens-to-face gap straight ahead, lens clearance to anything, and how it ended
                out.setdefault('gap', []).append((round(s.lens_gap(), 3), round(float(s.at(
                    s.p[0] + .125 * math.cos(s.p[2]), s.p[1] + .125 * math.sin(s.p[2]))), 3), d.why))
            if not legs:
                break
            phase, b = legs.pop(0)
            out['b'] = b
            d.cancel()
            d.go_to_house(b) if phase == 'house' else d.go_home()
    d.cancel()
    out.pop('b', None)
    if ass:
        out['why'] = ass['reasons']; out['fr'] = [(round(f['x'], 2), round(f['y'], 2), f['cells']) for f in ass['frontiers']]
    if os.environ.get('SIM_KEEP'):
        out['g'], out['logl'], out['views'] = s.grid(), logs, d.explorer.views; out['pose'] = pose; out['p'] = s.p; out['cov'] = out.get('cov', s.true_coverage())
    out.update(res=res, coll=coll_at, tip=tip_at, mind=round(s.mind, 3), logs=len(logs), end=round(t, 1),
               recov=sum('recover' in l for l in logs), over=over)
    return out


SCEN = ['nodrift', 'drift05', 'plain', 'drift3', 'nocorr', 'scandrop', 'odomdrop', 'stuck', 'newobst', 'reset', 'stopresume', 'manual', 'deadscan', 'nostatus', 'noloc', 'lost']
if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    sc = sys.argv[2:] or SCEN
    jobs = [(i % 2, 1000 * j + i, c) for j, c in enumerate(sc) for i in range(n)]
    with ProcessPoolExecutor(22, mp_context=__import__('multiprocessing').get_context('fork')) as ex:
        R = list(ex.map(run, jobs, chunksize=1))
    import pickle
    pickle.dump(R, open(os.environ.get('SIM_OUT', '/tmp/sim.pkl'), 'wb'))
    print('%-10s n  explored  cov med/min  t_expl  houses ok/all  home ok  body coll  tip coll  min clear  recov' % 'scenario')
    for c in sc:
        q = [r for r in R if r['scen'] == c]
        e = [r for r in q if r['res'] and r['res'][0][1] == 'arrived']
        h = [x for r in q for x in r['res'] if x[0] == 'house']
        hm = [x for r in q for x in r['res'] if x[0] == 'home']
        cov = [r['cov'] for r in q if 'cov' in r] or [0]
        print('%-10s %d  %d  %.3f/%.3f  %s  %d/%d  %d/%d  %d  %d  %.3f  %.1f %s' % (
            c, len(q), len(e), np.median(cov), min(cov),
            round(float(np.median([r['res'][0][3] for r in e])), 0) if e else '-',
            sum(x[1] == 'arrived' for x in h), len(h), sum(x[1] == 'arrived' for x in hm), len(hm),
            sum(r['coll'] is not None for r in q), sum(r['tip'] is not None for r in q),
            min(r['mind'] for r in q), np.mean([r['recov'] for r in q]),
            'CAP' if any('cap' in r for r in q) else ''))
    for c in sc:
        q = [r for r in R if r['scen'] == c and 't_frozen' in r and r['res'] and r['res'][0][1] == 'arrived']
        if q:
            sd = [x for r in q for x in r['view'][0]]
            print('travel to freeze %.1f m' % np.median([r['odo'] for r in q]), c, 'frozen at %.0f s, pass %.0f s median; objects %d, viewed %d, with 3+ sides %d, skipped %d; house face dist/yaw err max %s' % (
                np.median([r['t_frozen'] for r in q]), np.median([r['res'][0][3] - r['t_frozen'] for r in q]),
                len(sd) + sum(len(r['view'][1]) for r in q), len(sd), sum(x > 2 for x in sd), sum(len(r['view'][1]) for r in q),
                [max([abs(x[i]) for r in q for x in r.get('hd', [])] or [0]) for i in (0, 1)]))
    G = [x for r in R for x in r.get('gap', [])]
    if G:
        g = np.array([x[0] for x in G])
        ok = np.array([x[2].startswith('approached') for x in G])
        print('lens-to-face gap at %d house arrivals: median %.3f, min %.3f, max %.3f, p10/p90 %.3f/%.3f; '
              'lens clearance min %.3f' % (len(g), np.median(g), g.min(), g.max(), *np.percentile(g, [10, 90]),
                                            min(x[1] for x in G)))
        if ok.any():
            print('  approached %d: median %.3f, min %.3f, max %.3f' % (ok.sum(), np.median(g[ok]), g[ok].min(), g[ok].max()))
        from collections import Counter
        print('  ends:', dict(Counter(x[2].split(':')[0] + (': ' + x[2].split(':')[1].split('(')[0].split(',')[0].strip()
                                                             if ':' in x[2] and not x[2].startswith('approached') else '')
                                      for x in G)))
    for r in R:
        bad = [x for x in r['res'] if x[1] == 'failed']
        if r['coll'] or not r['res'] or (bad and r['scen'] not in ('deadscan', 'nostatus', 'noloc', 'lost')):
            print(r['scen'], r['seed'], 'coll', r['coll'], 'fail', bad[:3], 'cov', r.get('cov'), r['end'])
