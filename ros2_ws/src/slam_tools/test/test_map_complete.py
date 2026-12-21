import os, sys, unittest
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..')]
from slam_tools.map_complete import *
from rebuild_maps import progressive, RES, ORG


def synth(rot=0., side=1.8, thick=1, n=300, house=True, open_house=False, gap=None, stray=False, unk=None):
    """Synthetic arena, centre (0,0), robot at (0,0)."""
    res = .01; o = (-n*res/2,)*2
    y, x = np.mgrid[0:n, 0:n]; X = o[0]+(x+.5)*res; Y = o[1]+(y+.5)*res
    c, s = np.cos(rot), np.sin(rot); u, v = c*X+s*Y, -s*X+c*Y; h = side/2; t = thick*res
    g = np.full((n, n), -1, np.int8); m = np.maximum(abs(u), abs(v)); g[m < h] = 0
    g[(m >= h-t/2) & (m < h+t/2+res)] = 100
    if gap: g[(u > h-.06) & (abs(v) < gap/2)] = -1
    if house:
        q = np.maximum(abs(u-.5), abs(v-.4)); g[q < .12] = -1; g[(q < .12) & (q >= .10)] = 100
        if open_house: g[(u > .62) & (u < .85) & (abs(v-.4) < .12)] = -1; g[(u > .6) & (u < .62) & (abs(v-.4) < .1)] = -1
    if unk: g[(abs(u-unk[0]) < unk[2]) & (abs(v-unk[1]) < unk[2]) & (g == 0)] = -1
    if stray: g[:, 2:4] = np.where(np.arange(n)[:, None] % 3 == 0, 100, g[:, 2:4]); g[5, :] = 0
    return g, res, o


class Synthetic(unittest.TestCase):
    def ok(self, want, robot=(0, 0), **k):
        r = assess(*synth(**k), robot); self.assertEqual(r['complete'], want, (k, r['reasons'])); return r

    def test_complete_any_rotation(self):
        for d in range(0, 91, 9): self.ok(True, rot=np.radians(d))

    def test_thick_walls(self):
        for t in (1, 3, 6, 9): self.ok(True, rot=.1, thick=t)

    def test_sizes(self):
        self.ok(True, side=1.4); self.ok(True, side=2.6); self.ok(False, side=1.0)

    def test_wall_gap(self):
        self.ok(False, gap=.4); self.ok(False, gap=.2)

    def test_half_seen_house(self): self.ok(False, open_house=True)

    def test_unknown_pocket(self):
        self.ok(False, unk=(-.5, -.5, .15)); self.ok(True, unk=(-.5, -.5, .014))

    def test_strays_outside(self):
        g, r, o = synth(); rng = np.random.default_rng(1)      # scattered hits beyond the barrier
        i = rng.integers(0, 300, (60, 2)); i = i[(abs(i - 150) > 95).any(1)]; g[i[:, 0], i[:, 1]] = 100
        self.assertTrue(assess(g, r, o, (0, 0))['complete'])
        # KNOWN LIMIT: a full straight line outside is taken as the barrier; must fail safe
        self.ok(False, stray=True)

    def test_missing_wall(self):
        g, r, o = synth(); g[:, 236:] = -1
        self.assertFalse(assess(g, r, o, (0, 0))['complete'])

    def test_rectangle_and_empty(self):
        g, r, o = synth(house=False); g[150:, :] = -1
        self.assertFalse(assess(g, r, o, (0, -.3))['complete'])
        self.assertFalse(assess(np.full((50, 50), -1, np.int8), .01, (0, 0), (0, 0))['complete'])

    def test_robot_outside(self): self.ok(False, robot=(1.3, 1.3))

    def test_objects(self):
        b = self.ok(True)['objects']; self.assertEqual(len(b), 1)
        for k, v in dict(x0=.38, x1=.62, y0=.28, y1=.52).items(): self.assertAlmostEqual(b[0][k], v, delta=.015)


class Drives(unittest.TestCase):
    def run_drive(self, name, mode, not_before, done_by):
        first = None
        for t, g, xy in progressive(name, mode, 4.0):
            if name == 'drive2' and 10 < t < 100: continue
            c = assess(g, RES, ORG, xy)['complete']
            if c and first is None: first = t
            if first is not None: self.assertTrue(c, 'completeness flickers at %.0f' % t)
        self.assertIsNotNone(first); self.assertGreater(first, not_before); self.assertLess(first, done_by)

    def test_drive3(self): self.run_drive('drive3', 'odom', 38, 55)
    def test_drive2_odom(self): self.run_drive('drive2', 'odom', 155, 172)
    def test_drive2_slam(self): self.run_drive('drive2', 'slam', 155, 172)


DONE, NOT = dict(complete=True, reasons=[]), dict(complete=False, reasons=['x'])


class Machine(unittest.TestCase):
    def go(self, s, t0, t1, **k):
        a, t = [], t0
        while t < t1 - 1e-9: a += s.update(t, **k); t += .2
        return a

    def frozen(self):
        s = Supervisor(); a = self.go(s, 0, 8, result=DONE, still=True, map_id=1)
        self.assertEqual(a, [('freeze',)]); s.on_freeze(True)
        self.assertEqual(self.go(s, 8, 11, still=True, map_id=1), [('save',)]); s.on_saved(True)
        self.assertEqual(self.go(s, 11, 12, still=True, map_id=1), [('frozen', True)]); return s

    def test_happy(self):
        s = self.frozen(); self.assertEqual(self.go(s, 12, 600, map_id=1), []); self.assertTrue(s.status(600)['frozen'])

    def test_hold(self):
        s = Supervisor()
        for i in range(20): self.assertEqual(s.update(i*2, DONE if i % 2 else NOT, True, 1), [])
        self.assertEqual(s.state, MAPPING)

    def test_moving_never_freezes(self):
        s = Supervisor(); a = self.go(s, 0, 30, result=DONE, still=False, map_id=1)
        self.assertNotIn(('freeze',), a); self.assertEqual(s.state, FAILED)

    def test_timeout(self):
        s = Supervisor(); self.assertEqual(self.go(s, 0, 245, result=NOT), [('frozen', False)])
        self.assertEqual(s.state, FAILED); self.assertEqual(self.go(s, 245, 300, result=DONE, still=True), [])

    def test_pause_fails_once_only(self):
        for ans in (False, None):
            s = Supervisor(); a = self.go(s, 0, 6, result=DONE, still=True, map_id=1)
            if ans is False: s.on_freeze(False)
            a += self.go(s, 6, 100, result=DONE, still=True, map_id=1)
            self.assertEqual(a.count(('freeze',)), 1); self.assertEqual(s.state, FAILED)

    def test_map_keeps_changing(self):
        s = Supervisor(); self.go(s, 0, 6, result=DONE, still=True, map_id=0); s.on_freeze(True)
        for i in range(20): s.update(6+i, map_id=i)
        self.assertEqual(s.state, FAILED)

    def test_change_after_freeze(self):
        s = self.frozen(); self.assertEqual(s.update(20, map_id=2), [('frozen', False)]); self.assertEqual(s.state, FAILED)

    def test_save_fails_still_freezes(self):
        s = Supervisor(); self.go(s, 0, 8, result=DONE, still=True, map_id=1); s.on_freeze(True)
        self.go(s, 8, 11, still=True, map_id=1); s.on_saved(False)
        self.assertEqual(s.update(11, map_id=1), [('frozen', True)]); self.assertIn('save failed', s.reason)

    def test_reset_and_late_answer(self):
        s = Supervisor(); self.go(s, 0, 6, result=DONE, still=True, map_id=1); old = s.epoch
        self.assertEqual(s.state, FREEZING); self.assertEqual(s.reset(6), [('frozen', False)])
        s.on_freeze(True, old); self.go(s, 6, 8, result=DONE, still=True, map_id=2); self.assertFalse(s.freeze_ok)
        s2 = self.frozen(); self.assertEqual(s2.reset(20), [('frozen', False)]); self.assertEqual(s2.state, MAPPING)

    def test_reset_race_old_map(self):
        g = MapGate(5.0); self.assertTrue(g.accept(100., 10.))
        g.reset(11., 101.)
        self.assertFalse(g.accept(100.9, 11.1))     # queued old map
        self.assertFalse(g.accept(101.5, 11.6))     # published around the reset
        self.assertFalse(g.accept(100.9, 30.))      # very late old map
        self.assertFalse(g.accept(106.5, 12.))      # local age too small
        self.assertTrue(g.accept(106.5, 16.6)); self.assertFalse(g.accept(106.0, 17.))
        s = Supervisor(); self.go(s, 0, 3, result=DONE, still=True, map_id=1); s.reset(3)
        self.assertEqual(self.go(s, 3, 20, still=True, map_id=None), []); self.assertEqual(s.state, MAPPING)


if __name__ == '__main__': unittest.main()
