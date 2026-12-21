"""Interface rules. Run: python test_driver.py"""
import math
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "arena_nav"))
import numpy as np
from driver import Driver


def room(n=200):
    g = np.zeros((n, n), np.int8)
    g[:2] = g[-2:] = 100
    g[:, :2] = g[:, -2:] = 100
    return g


def make(**k):
    sent = []
    d = Driver(lambda l, a: sent.append((l, a)), enabled=k.pop('enabled', True), **k)
    d.on_map(room(), .01, (-1., -1.))
    return d, sent


def feed(d, t, manual=False, status=True, loc=True, pose=(0., 0., 0.)):
    a = np.linspace(0, 6.28, 200)
    d.on_scan(t, np.c_[.9 * np.cos(a), .9 * np.sin(a)])
    d.on_odom(t, *pose)
    d.on_pose(t, pose)
    if manual is not None:
        d.on_manual(t, manual)
    if status:
        d.on_status(t, dict(state='mapping', frontiers=[dict(x=.6, y=.6, cells=30)], square={}))
    if loc:
        d.on_localizer(t, dict(state='tracking'))
    d.step(t)


H = dict(color='red', x=.5, y=0., w=.2, h=.2)
moving = lambda s: any(abs(a) + abs(b) > 0 for a, b in s)

# disabled: never publishes
d, s = make(enabled=False); feed(d, 1); d.explore(); feed(d, 1.1); assert d.poll() == 'failed'; d.cancel(); assert not s
# idle publishes nothing; cancel idempotent
d, s = make(); feed(d, 1); feed(d, 1.1); assert d.poll() == 'idle' and not s
d.cancel(); d.cancel(); assert d.poll() == 'idle' and not moving(s); s.clear()
for i in range(20): feed(d, 2 + i / 10)
assert not s
# goal moves; manual interrupts with one zero then silence
d.go_to_house(H); feed(d, 4.1); feed(d, 4.2); assert d.poll() == 'active' and moving(s); s.clear()
d.on_manual(4.25, True); assert d.poll() == 'interrupted' and s == [(0., 0.)]
for i in range(10): feed(d, 4.3 + i / 10, manual=True)
assert s == [(0., 0.)] and d.poll() == 'interrupted'
for i in range(10): feed(d, 5.4 + i / 10)
assert s == [(0., 0.)] and d.poll() == 'interrupted'      # clearing manual never restarts
d.go_home(); feed(d, 6.5); assert d.poll() == 'failed'    # no home recorded yet
# calls while manual
s.clear(); feed(d, 6.6, manual=True)
for f in (d.explore, d.go_home, lambda: d.go_to_house(H)):
    f(); assert d.poll() == 'interrupted'
    d.cancel(); assert d.poll() == 'idle'
assert not s
# manual missing at start, and stale mid-goal
d, s = make(); feed(d, 1, manual=None); d.explore(); assert d.poll() == 'interrupted' and not s
d, s = make(); feed(d, 1); d.go_to_house(H); feed(d, 1.1)
for i in range(35): feed(d, 1.2 + i / 10, manual=None)
assert d.poll() == 'interrupted' and s[-1] == (0., 0.)
# arrived -> interrupted when manual turns on; failed stays failed
d, s = make(); feed(d, 1); d.result = 'arrived'; feed(d, 1.1, manual=True); assert d.poll() == 'interrupted'
d, s = make(); feed(d, 1); d.result = 'failed'; feed(d, 1.1, manual=True); assert d.poll() == 'failed'
# reset: home, frozen dropped; stale frozen=true ignored until a false
d, s = make(); feed(d, 1); d.on_frozen(True); assert d.frozen
d.reset(); d.on_frozen(True); assert not d.frozen
d.on_frozen(False); d.on_frozen(True); assert d.frozen
# explore() called just before the reset callback survives it
d, s = make(); feed(d, 1); d.explore(); feed(d, 1.1); h = d.home; assert h; d.reset(); assert d.poll() == "active" and d.home is None  # N = fresh run: home cleared
d.on_map(room(), .01, (-1., -1.)); d.on_frozen(False); feed(d, 1.2, pose=(.5, .3, 1.0)); assert d.home == (.5, .3, 1.0), d.home  # set again at the new start
# home kept across stop/resume
d, s = make(); feed(d, 1); d.explore(); feed(d, 1.1); h = d.home; d.cancel(); d.explore(); feed(d, 1.2, pose=(.1, 0, 0)); assert d.home == h
# failed supervisor; missing status
d.on_status(1.3, dict(state='failed', reason='x')); d.step(1.3); assert d.poll() == 'failed'
d, s = make(); t = 1.; feed(d, t); d.explore()
for i in range(200):
    t += .1; feed(d, t, status=False)
    if t < 13: assert d.poll() == 'active'
assert d.poll() == 'failed' and not moving(s[-3:]), d.poll()
# stop flag: zeros then silence, still active
d, s = make(); feed(d, 1); d.explore(); feed(d, 1.1); s.clear()
for i in range(20):
    t = 1.2 + i / 10; feed(d, t, status=False); d.on_status(t, dict(state='stopping', stop=True))
assert d.poll() == 'active' and len(s) <= 6
# frozen goals: lost > 1 s, stale localizer
for mode in ('lost', 'gone'):
    d, s = make(); d.on_frozen(True); feed(d, 1); d.go_to_house(H); t = 1.
    for i in range(45):
        t += .1; feed(d, t, loc=False)
        if mode == 'lost': d.on_localizer(t, dict(state='lost'))
        if mode == 'lost' and t < 1.9: assert d.poll() == 'active'
    assert d.poll() == 'failed' and s[-1] == (0., 0.), (mode, d.poll(), d.why)
# frozen with no objects: viewing pass ends arrived at once
d, s = make(); feed(d, 1); d.explore(); feed(d, 1.1); d.on_frozen(True); feed(d, 1.2); feed(d, 1.3); assert d.poll() == 'arrived', d.why
# view_cap 0 (no house visits): frozen ends explore 'arrived' even with objects, and the robot is stopped
d, s = make(view_cap=0.0); feed(d, 1); d.explore(); feed(d, 1.1)
d.on_status(1.15, dict(state='frozen', objects=[dict(x0=.3, x1=.5, y0=.3, y1=.5, cells=200)]))
d.on_frozen(True); feed(d, 1.2); assert d.poll() == 'arrived' and d.why == 'map frozen' and s[-1] == (0., 0.), (d.poll(), d.why)
# before the freeze it keeps exploring
d, s = make(view_cap=0.0); feed(d, 1); d.explore(); feed(d, 1.1); feed(d, 1.2); assert d.poll() == 'active'
# exception inside -> failed + zero
d, s = make(); feed(d, 1); d.go_to_house(H); d._plan = lambda n: 1 / 0; feed(d, 1.1); assert d.poll() == 'failed' and s[-1] == (0., 0.)
# unreachable
d, s = make(); feed(d, 1); d.go_to_house(dict(H, x=5.)); t = 1.
for i in range(60): t += .1; feed(d, t)
assert d.poll() == 'failed'
# a stale scan stops a moving robot
d, s = make(); feed(d, 1); d.go_to_house(H); feed(d, 1.1); feed(d, 1.2); d.on_odom(2., 0, 0, 0); d.on_pose(2., (0, 0, 0)); d.on_manual(2., False); d.step(2.); assert s[-1] == (0., 0.)
# tilt
d, s = make(); feed(d, 1); d.go_to_house(H); feed(d, 1.1); d.on_tilt(.5); feed(d, 1.2); assert s[-1] == (0., 0.)

# ---- final approach (approach_gap): a kinematic robot in front of a 0.2 m house, face at x = 0.4 ----
from follow import FRONT


def box_pts(x0, x1, y0, y1, n=40):
    t = np.linspace(0, 1, n)
    return np.r_[np.c_[x0 + 0 * t, y0 + t * (y1 - y0)], np.c_[x1 + 0 * t, y0 + t * (y1 - y0)],
                 np.c_[x0 + t * (x1 - x0), y0 + 0 * t], np.c_[x0 + t * (x1 - x0), y1 + 0 * t]]


def drive(d, s, pose, t, until, world, n=400, manual=False):
    """Step at 10 Hz, moving the true pose by the last command; world: points in the map frame."""
    for _ in range(n):
        lin, ang = s[-1] if s else (0., 0.)
        x, y, h = pose
        pose = (x + .1 * lin * math.cos(h), y + .1 * lin * math.sin(h), h + .1 * ang)
        t += .1
        c, q = math.cos(pose[2]), math.sin(pose[2])
        w = world - pose[:2]
        b = np.c_[c * w[:, 0] + q * w[:, 1], -q * w[:, 0] + c * w[:, 1]]
        d.on_scan(t, b[np.hypot(b[:, 0] + .032, b[:, 1]) > .12])       # LDS-02 minimum range
        d.on_odom(t, *pose); d.on_pose(t, pose); d.on_manual(t, manual)
        d.on_localizer(t, dict(state='tracking')); d.step(t)
        if until(d):
            break
    return pose, t


def approach(gap=.05, face=True, shift=0., extra=None):
    d, s = make(approach_gap=gap)
    g = room(); g[90:110, 140:160] = 100; d.on_map(g, .01, (-1., -1.)); d.on_frozen(True)
    a = np.linspace(0, 6.28, 400)
    world = np.c_[.95 * np.cos(a), .95 * np.sin(a)]
    if face:
        world = np.r_[world, box_pts(.4 + shift, .6 + shift, -.1, .1)]
    if extra is not None:
        world = np.r_[world, extra]
    feed(d, 1); d.go_to_house(H)
    pose, t = drive(d, s, (0., 0., 0.), 1., lambda d: d.mode == 'creep' or d.poll() != 'active', world)
    return d, s, pose, t, world


gap_of = lambda pose: .4 - pose[0] - FRONT
# reaches the gap (lens 5 cm from the face), straight, then stops with a zero
d, s, pose, t, w = approach()
assert d.mode == 'creep' and d.poll() == 'active', (d.mode, d.poll(), d.why)
assert gap_of(pose) > .06            # the map-based stop is further out
pose, t = drive(d, s, pose, t, lambda d: d.poll() != 'active', w)
assert d.poll() == 'arrived' and d.why.startswith('approached') and s[-1] == (0., 0.), (d.poll(), d.why)
assert abs(gap_of(pose) - .05) < .006 and abs(pose[1]) < .03, pose
assert all(a == 0 for _, a in s[-30:])
# leaving the house: first straight back LEAVE_M, then the usual planning
n0 = len(s); d.go_to_house(dict(H, y=.5, x=-.5))
p2, t = drive(d, s, pose, t, lambda d: d.mode != 'leave', w)
back = [c for c in s[n0:] if c != (0., 0.)]
assert back and all(l < 0 and a == 0 for l, a in back), back[:5]
assert .09 < pose[0] - p2[0] < .13 and d.parked is None and d.poll() == 'active', (pose, p2)
# disabled (None or 0): no creep, arrives at the map-based spot as before
for g0 in (None, 0):
    d, s, pose, t, w = approach(gap=g0)
    assert d.poll() == 'arrived' and d.why == '' and d.parked is None and gap_of(pose) > .06
# face missing from the scan / not where the map says: arrived at the map spot, reason given
d, s, pose, t, w = approach(face=False)
assert d.poll() == 'arrived' and d.why.startswith('approach skipped') and d.parked is None, d.why
d, s, pose, t, w = approach(shift=.25)
assert d.poll() == 'arrived' and 'map says' in d.why and gap_of(pose) > .06, d.why
# the map stop was too close (face 5 cm nearer than mapped): the creep backs out to the gap
d, s_, pose, t, w = approach(shift=-.05)
pose, t = drive(d, s_, pose, t, lambda d: d.poll() != 'active', w)
assert d.why.startswith('approached') and abs(.35 - pose[0] - FRONT - .05) < .006, (pose, d.why)
# a post inside the swept width but off the centre line stops the creep at gap - CREEP_TOL
d, s, pose, t, w = approach(extra=np.c_[np.full(5, .37), np.linspace(.08, .09, 5)])
pose, t = drive(d, s, pose, t, lambda d: d.poll() != 'active', w)
assert d.poll() == 'arrived' and .37 - pose[0] - FRONT >= .05 - .012, (pose, d.why)
# manual driving during the creep: one zero, then silence; the next goal still backs off first
d, s, pose, t, w = approach()
d.on_manual(t, True); assert d.poll() == 'interrupted' and s[-1] == (0., 0.); n0 = len(s)
pose, t = drive(d, s, pose, t, lambda d: False, w, n=10, manual=True); assert len(s) == n0
pose, t = drive(d, s, pose, t, lambda d: False, w, n=2); d.go_to_house(H); assert d.mode == 'leave' and d.poll() == 'active'
# cancel during the creep: idle + zero, silence after
d, s, pose, t, w = approach()
d.cancel(); assert d.poll() == 'idle' and s[-1] == (0., 0.); n0 = len(s)
pose, t = drive(d, s, pose, t, lambda d: False, w, n=10); assert len(s) == n0
# a stale scan during the creep stops the robot
d, s, pose, t, w = approach()
t += .7; d.on_odom(t, *pose); d.on_pose(t, pose); d.on_manual(t, False); d.on_localizer(t, {}); d.step(t)
assert s[-1] == (0., 0.) and d.mode == 'creep'
# tilt during the creep stops it too
d, s, pose, t, w = approach(); d.on_tilt(.5)
pose, t = drive(d, s, pose, t, lambda d: False, w, n=3); assert s[-1] == (0., 0.)
print('all driver rules pass')
