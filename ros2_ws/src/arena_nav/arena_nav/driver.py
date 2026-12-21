"""Robot driver with the interface of delivery_nav FakeDriver: explore, go_to_house, go_home,
cancel, poll ('idle', 'active', 'arrived', 'failed', 'interrupted' = a person is driving). Pure Python: the owner feeds sensors in with
the on_* methods and calls step(now) at 10 Hz; `send(lin, ang)` is called with each command.

OFF BY DEFAULT: unless enabled=True every goal fails at once and send() is never called.
Manual driving always wins: one zero, then silence; only a new goal call restarts motion.
With no goal nothing is published beyond that final zero. Commands are zero whenever there is no goal, planning happens (the robot is stopped first), any
hazard holds, or step() raises.
approach_gap > 0 (m, lens to face): go_to_house ends with a slow straight creep on the live scan to
that gap ('creep'; 'arrived' with why 'approached: ...' or, at the map-based spot, 'approach skipped:
...'), and the next goal first backs straight off LEAVE_M ('leave'). None/0: stop at stop_distance.
"""
import math
import numpy as np
import planner
from explore import Explorer, patches
from follow import Follower, ahead, guard, hazards, wrap, MAX_ANG, STUCK_S, STUCK_M, STUCK_RAD, FRONT, HALF_WIDTH

EXPLORE_TIMEOUT, DRIVE_TIMEOUT = 420.0, 120.0
SPIN_V, SPIN_MAX_S = 0.5, 25.0   # first turn in place, rad/s and limit
FREEZE_WAIT = 45.0       # nothing left to explore, still not frozen -> failed
HAZARD_FAIL = 10.0       # continuous hazard
MAX_RECOVER = 6          # consecutive recoveries without reaching a goal
BLOCK_S = 1.0            # guard blocked this long -> back up and replan
BACK_M, BACK_V = 0.08, 0.05
HOLD_STATES = ('stopping', 'freezing', 'verifying', 'saving')
# viewing pass after the freeze: look at interior objects for the camera labeler
VIEW_DIST, VIEW_MIN_D, VIEW_HOLD, VIEW_YAW_RATE = 0.45, 0.20, 5.0, 0.18
VIEW_SIDES, VIEW_TRIES, VIEW_CAP = 4, 2, 180.0
OBJ_MIN, OBJ_MAX = 0.06, 0.80    # plausible object box side, m
STATUS_STALE, STATUS_FAIL = 3.0, 10.0
LOST_S = 1.0
MANUAL_STALE = 3.0       # no /drive/manual for this long counts as manual driving
BLOCK_TTL = 30.0         # s that a seen-but-unmapped obstacle stays in the planning grid
# final approach to a house (approach_gap > 0): after the map-based stop, creep straight on the live
# scan until the lens is approach_gap from the face. The map is odometry-only (cm off), the scan is not.
CREEP_V, CREEP_VMIN = 0.03, 0.008   # m/s; slows with the remaining distance (backs up if too close)
CREEP_W = 0.04           # half width of the corridor straight ahead whose returns measure the face
CREEP_N = 4              # fewer face returns than this: face not seen
CREEP_OFF = 0.15         # measured face further than this from the map's prediction: wrong face
CREEP_TOL = 0.01         # no return in the body's swept width may come closer than gap - this
CREEP_K = 3              # ... counting from the CREEP_K-th nearest return (one noisy beam is no corner)
CREEP_S = 5.0            # give up after this long (plus the time the expected distance needs)
CREEP_DONE = 0.003       # stop this short of the gap (actuation + scan latency at CREEP_VMIN)
LEAVE_M, LEAVE_S = 0.10, 4.0        # back straight off a house before the next goal (camera tip turns)


class Driver:
    def __init__(self, send, stop_distance=0.20, enabled=False, log=lambda s: None,
                 is_seen=lambda box: False, view_cap=VIEW_CAP, approach_gap=None):
        # view_cap <= 0: explore ends 'arrived' as soon as the map is frozen (no house visits)
        self.is_seen, self.view_cap = is_seen, view_cap
        # approach_gap (m, lens to face): None/0 = stop at stop_distance from the rotation centre
        self.gap, self.parked = float(approach_gap or 0.0), None   # parked: crept close to a house
        self._send, self.stop_distance, self.enabled, self.log = send, stop_distance, enabled, log
        self.now, self.goal, self.result, self.why = 0.0, None, 'idle', ''
        self.objs = None
        self.need_false = False      # after a reset: ignore frozen=true until a false is seen
        self.map = self.pose = self.t_pose = self.home = None
        self.frozen, self.obst, self.explorer = False, [], Explorer()
        self._clear()

    # ---- sensors ----
    def reset(self):
        """Map cleared: a fresh run. Drop map, pose and home (2026-12-09: N in the window is a
        fresh run, so home is where the robot is at the next Start; the robot may have been
        carried, which odometry cannot see). An active explore goal restarts in the new map and
        sets home again from its first pose."""
        self.map = self.pose = self.t_pose = self.home = None
        self.frozen, self.need_false, self.grid = False, True, None
        self.objs = None
        self.status, self.t_status, self.t_loc, self.t_lost = {}, None, None, None
        self.obst, self.explorer = [], Explorer()
        if self.goal and self.goal[0] != 'explore':
            self._end('failed', 'map reset')
        elif self.goal:
            self._begin(('explore',))
        else:
            self._clear()

    def on_map(self, data, res, origin):
        self.map, self.grid = (np.asarray(data), res, origin), None

    def on_pose(self, t, pose):
        self.t_pose, self.pose = t, pose

    def on_odom(self, t, x, y, yaw):
        self.t_odom, self.odom = t, (x, y, yaw)

    def on_scan(self, t, pts):
        """pts: N x 2 valid returns in the base frame."""
        self.t_scan, self.pts = t, np.asarray(pts).reshape(-1, 2)

    def on_frozen(self, v):
        if not v:
            self.need_false = False
        self.frozen = bool(v) and not self.need_false

    def on_localizer(self, t, st):
        """/slam/localizer_status dict (from scan_localizer)."""
        bad = isinstance(st, dict) and st.get('state') == 'lost'
        self.t_lost = (self.t_lost if self.t_lost is not None else t) if bad else None
        self.t_loc = t

    def on_status(self, t, st):
        """/slam/map_status dict (from map_supervisor): hold still while it freezes; it may know extra edges."""
        self.status, self.t_status = (st if isinstance(st, dict) else {}), t

    def on_tilt(self, rad):
        self.tilt = rad

    def on_manual(self, t, v):
        self.manual, self.t_manual = bool(v), t
        if v:
            self._manual_check()

    def manual_on(self):
        return (self.manual or self.t_manual is None or self.now - self.t_manual > MANUAL_STALE)

    def _manual_check(self):
        if self.manual_on() and self.result in ('active', 'arrived'):
            if self.result == 'active':
                self._zero(force=True)       # one zero, then silence
            self.goal, self.result, self.why = None, 'interrupted', 'manual driving'
            self._clear()

    status, t_status, t_loc, t_lost = {}, None, None, None
    manual, t_manual = True, None
    t_odom = t_scan = None
    odom = None
    pts = np.zeros((0, 2))
    tilt = 0.0
    grid = None

    # ---- FakeDriver interface ----
    def explore(self):
        # continues after stop/resume; a failed exploration starts with fresh visit counts
        if self.result == 'failed':
            self.explorer = Explorer()
        self._begin(('explore',))

    def go_to_house(self, house):
        self._begin(('house', dict(house)))

    def go_home(self):
        self._begin(('home',))

    def cancel(self):
        self.goal, self.result = None, 'idle'
        self._clear()
        self._zero()

    def poll(self):
        return self.result

    # ---- internals ----
    def _clear(self):
        self.mode, self.fol, self.front = 'plan', None, None
        self.t_block = self.t_haz = self.t_empty = self.back0 = None
        self.ref = None
        self.recover = self.noplan = self.held = 0
        self.t_pass = self.view = None

    def _zero(self, force=False):
        if self.enabled and (force or not self.manual_on()):
            self._send(0.0, 0.0)

    def _begin(self, goal):
        self._clear()
        self._zero()
        if not self.enabled:
            self.goal, self.result, self.why = None, 'failed', 'driver not enabled'
            return
        if self.manual_on():
            self.goal, self.result, self.why = None, 'interrupted', 'manual driving'
            return
        self.goal, self.result, self.why, self.t0 = goal, 'active', '', None
        if self.parked is not None:      # close to a house: back off before any turn
            self.mode, self.back0 = 'leave', None

    def _end(self, result, why=''):
        self.goal, self.result, self.why = None, result, why
        self._clear()
        self._zero()
        self.log('%s %s' % (result, why))

    def step(self, now):
        self.now = now
        self._manual_check()
        if self.goal is None:
            return
        if self.t0 is None:
            self.t0 = now
        try:
            self._step(now)
        except Exception as e:           # never leave the last command running
            self._end('failed', 'exception %r' % e)

    def _step(self, now):
        kind = self.goal[0]
        if self.t_pass is None and now - self.t0 > (
                EXPLORE_TIMEOUT if kind == 'explore' else DRIVE_TIMEOUT):
            return self._end('failed', 'timeout')
        if kind == 'explore' and self.frozen:
            if self.view_cap <= 0:                      # no viewing pass: frozen map = mapping done
                return self._end('arrived', 'map frozen')
            if self._pass_begin(now):
                return
        elif kind == 'explore':
            if self.status.get('state') == 'failed':        # final until a map reset
                return self._end('failed', 'map supervisor: %s' % self.status.get('reason', ''))
            since = self.t0 if self.t_status is None else max(self.t0, self.t_status)
            stale = self.t_status is None or now - self.t_status > STATUS_STALE
            if stale and now - since > STATUS_STALE + STATUS_FAIL:
                return self._end('failed', 'no /slam/map_status')
            if stale or self.status.get('stop') or self.status.get('complete') or self.status.get('state') in HOLD_STATES:
                if self.held < 3:                           # zeros, then silence
                    self._zero()
                self.held += 1
                self.ref, self.t_haz, self.t_empty = None, None, None
                self.mode = 'leave' if self.mode == 'leave' else 'plan'     # still backs off later
                return
            self.held = 0
        if self.frozen:
            if self.t_lost is not None and now - self.t_lost > LOST_S:
                return self._end('failed', 'localizer lost')
            s0 = self.t0 if self.t_pass is None else self.t_pass
            since = s0 if self.t_loc is None else max(s0, self.t_loc)
            if now - since > STATUS_STALE:
                return self._end('failed', 'no /slam/localizer_status')
        hz = hazards(now, self.t_scan, len(self.pts), self.t_odom, self.t_pose, self.tilt)
        if hz is None and self.map is None:
            hz = 'no map'
        if hz:
            self._zero()
            self.ref = None
            self.t_haz = now if self.t_haz is None else self.t_haz
            if now - self.t_haz > HAZARD_FAIL:
                self._end('failed', hz)
            return
        self.t_haz = None
        if self.home is None and kind == 'home':
            return self._end('failed', 'home unknown')
        if self.home is None and kind == 'explore':
            self.home = tuple(self.pose)
        self.obst = [o for o in self.obst if now - o[2] < BLOCK_TTL]
        getattr(self, '_' + self.mode)(now)

    def _cmd(self, lin, ang, now):
        lin, ang, blocked = guard(lin, ang, self.pts)
        self._send(lin, ang)
        if blocked and not lin and abs(ang) < 0.05:
            self.t_block = now if self.t_block is None else self.t_block
        else:
            self.t_block = None
        # stuck: commanded but odometry does not move
        if lin or ang:
            if self.ref is None:
                self.ref = (now,) + self.odom
            t, x, y, h = self.ref
            if (math.hypot(self.odom[0] - x, self.odom[1] - y) > STUCK_M
                    or abs(wrap(self.odom[2] - h)) > STUCK_RAD):
                self.ref = (now,) + self.odom
            elif now - t > STUCK_S:
                return 'stuck'
        else:
            self.ref = None
        if self.t_block is not None and now - self.t_block > BLOCK_S:
            return 'blocked'
        return None

    def _recover(self, why, now):
        self._zero()
        self.recover += 1
        self.log('recover %d: %s' % (self.recover, why))
        if self.t_pass is not None:
            self._view_done(False, why)
        elif self.recover > MAX_RECOVER:
            return self._end('failed', why)
        # remember what the scan sees nearby so the next plan goes around it
        x, y, h = self.pose
        c, s = math.cos(h), math.sin(h)
        near = self.pts[np.hypot(self.pts[:, 0], self.pts[:, 1]) < 0.45]
        for px, py in near[::2]:
            self.obst.append((x + c * px - s * py, y + s * px + c * py, now))
        self.grid = None
        self.mode, self.back0, self.t_block, self.ref = 'back', self.odom + (now,), None, None

    def _back(self, now):
        x, y, _, t = self.back0
        d = math.hypot(self.odom[0] - x, self.odom[1] - y)
        if d >= BACK_M or now - t > 3.0 or ahead(self.pts, -1) < 0.04:
            self._zero()
            self.mode = 'plan'
            return
        lin, ang, _ = guard(-BACK_V, 0.0, self.pts)
        self._send(lin, ang)

    def _planning_grid(self, hard=planner.HARD):
        if hard != planner.HARD:
            self._planning_grid()
            return planner.Grid(*self.gdata, hard=hard)
        if self.grid is None:
            data, res, o = self.map
            if self.obst:
                data = data.copy()
                a = np.array([(p[0], p[1]) for p in self.obst])
                c = np.floor((a[:, 0] - o[0]) / res).astype(int)
                r = np.floor((a[:, 1] - o[1]) / res).astype(int)
                k = (r >= 0) & (c >= 0) & (r < data.shape[0]) & (c < data.shape[1])
                data[r[k], c[k]] = 100
            self.gdata = (data, res, o)
            self.grid = planner.Grid(data, res, o)
        return self.grid

    def _plan(self, now):
        self._zero()
        g = self._planning_grid()
        xy = self.pose[:2]
        kind = self.goal[0]
        s = g.rc(*xy)
        if not g.inside(*s) or (kind == 'explore' and g.unk[s]):
            self.mode, self.back0 = 'boot', self.odom + (now,)
            return
        cost, par = planner.search(g, xy)
        path = yaw = None
        if kind == 'explore' and self.t_pass is not None:
            return self._plan_view(g, cost, par, now)
        if kind == 'explore':
            ex = [(f['x'], f['y'], f.get('cells', 10)) for f in self.status.get('frontiers') or []
                  if isinstance(f, dict) and 'x' in f and 'y' in f]
            # map_supervisor's list is the one that decides completion; before it finds the square use ours
            self.patrolling = False
            ch = self.explorer.choose(g, cost, par, *self.map, start_xy=xy, extra=ex, big_only=True,
                                      only_extra=bool(self.status.get('square')))
            if ch is None and not self.explorer.spun:
                # a parked robot's map is one sparse scan: turn once to fill it in
                self.explorer.spun = True
                self.log('nothing reachable yet: turning once in place')
                self.mode, self.spin, self.ref, self.t_block = 'spin', (now, self.odom[2], 0.0), None, None
                return
            if ch is None and not self.explorer.nudged:
                # still nothing: creep up to 12 cm toward the most open side for a second viewpoint
                self.explorer.nudged = True
                self.log('nothing reachable after the turn: creeping to a second viewpoint')
                self.mode, self.back0, self.ref, self.t_block = 'boot', self.odom + (now,), None, None
                return
            if ch is None:              # squeeze past drift-thickened walls, then look around more
                tight = self._planning_grid(planner.TIGHT)
                tc, tp = planner.search(tight, xy)
                ch = self.explorer.choose(tight, tc, tp, *self.map, start_xy=xy, extra=ex, only_extra=bool(ex))
                if ch is None:
                    ch = self.explorer.patrol(tight, tc, tp, xy)
                    self.patrolling = True
            if ch is None and self.explorer.rounds < 2 and self.explorer.views:
                self.explorer.rounds += 1            # look at everything once more
                self.explorer.views = []
                return
            if ch is None:
                self.t_empty = now if self.t_empty is None else self.t_empty
                if now - self.t_empty > FREEZE_WAIT:
                    self._end('failed', 'nothing left to explore but map not frozen')
                return
            self.t_empty = None
            path, self.front = ch
        else:
            for hard in (planner.HARD, planner.TIGHT):
                if hard != planner.HARD:
                    g = self._planning_grid(hard)
                    cost, par = planner.search(g, xy)
                if kind == 'home':
                    path, yaw = self._near(g, cost, par, self.home[:2], 0.12), self.home[2]
                else:
                    path, yaw = self._house(g, cost, par, self.goal[1])
                if path is not None:
                    break
        if path is None:
            self.noplan += 1
            if self.noplan > 40:         # 4 s: obstacles seen by the scan may clear
                self._end('failed', 'no path')
            return
        self.noplan = 0
        tol = 0.08 if kind == 'explore' else 0.04
        self.fol, self.mode, self.ref, self.t_block = Follower(path, yaw, tol), 'follow', None, None
        self.t_fol, self.t_check = now, now

    def _near(self, g, cost, par, xy, tol):
        best = None
        for rc in cost:
            if g.ok[rc]:
                x, y = g.xy(*rc)
                d = math.hypot(x - xy[0], y - xy[1])
                if d <= tol and (best is None or d < best[0]):
                    best = (d, rc)
        return planner.smooth(g, planner.backtrace(par, best[1]), self.pose[:2]) if best else None

    def _house(self, g, cost, par, h):
        hx, hy, hw, hh = h['x'], h['y'], h['w'] / 2, h['h'] / 2
        for extra in (0.03, 0.08, 0.15):
            best = None
            for rc, k in cost.items():
                if not g.ok[rc]:
                    continue
                x, y = g.xy(*rc)
                d = math.hypot(max(abs(x - hx) - hw, 0), max(abs(y - hy) - hh, 0))
                if self.stop_distance <= d <= self.stop_distance + extra:
                    # centred on a face, seeing the house's edge
                    off = min(abs(x - hx) / max(hw, .05), abs(y - hy) / max(hh, .05))
                    sc = k + 0.4 * off
                    if best is None or sc < best[0]:
                        ex = min(max(x, hx - hw), hx + hw)
                        ey = min(max(y, hy - hh), hy + hh)
                        t = max(0.0, 1 - 0.08 / max(d, .08))
                        if g.line((x, y), (x + t * (ex - x), y + t * (ey - y)), ~g.occ):
                            best = (sc, rc, (x, y))
            if best:
                x, y = best[2]
                return (planner.smooth(g, planner.backtrace(par, best[1]), self.pose[:2]),
                        math.atan2(hy - y, hx - x))
        return None, None

    def _spin(self, now):
        """One turn in place, stopped by anything too close to turn past (guard)."""
        t, last, done = self.spin
        done += abs(wrap(self.odom[2] - last))
        self.spin = (t, self.odom[2], done)
        if done >= 2 * math.pi or now - t > SPIN_MAX_S:
            self._zero()
            self.mode, self.ref = 'plan', None
            return
        why = self._cmd(0.0, SPIN_V, now)
        if why:
            self._recover(why, now)

    def _boot(self, now):
        """No usable map cell under the robot yet: creep 0.12 m toward the most open direction."""
        x, y, _, t = self.back0
        if math.hypot(self.odom[0] - x, self.odom[1] - y) > 0.12 or now - t > 12:
            self._zero()
            self.mode = 'plan'
            if now - t > 12:
                self._recover('boot', now)
            return
        a = np.arctan2(self.pts[:, 1], self.pts[:, 0])
        r = np.hypot(self.pts[:, 0], self.pts[:, 1])
        secs = [(r[np.abs((a - b + math.pi) % (2 * math.pi) - math.pi) < 0.35].min(initial=9.), b)
                for b in np.arange(-3.0, 3.1, 0.25)]
        e = max(secs, key=lambda q: (round(min(q[0], 1.0), 1), -abs(q[1])))[1]
        why = self._cmd(0.0 if abs(e) > 0.4 else 0.05,
                        math.copysign(min(0.5, abs(e)), e) if abs(e) > 0.15 else 0.0, now)
        if why:
            self._recover(why, now)

    def _revealed(self):
        if self.goal[0] != 'explore' or self.t_pass is not None or self.patrolling:
            return False
        fx, fy = self.front
        near = [(f['x'], f['y']) for f in self.status.get('frontiers') or [] if 'x' in f]
        near += [p[:2] for p in patches(*self.map)]
        return not any(math.hypot(a - fx, b - fy) < 0.15 for a, b in near)

    def _follow(self, now):
        if now - self.t_fol > 60:
            return self._recover('path too slow', now)
        if self.grid is None and now - self.t_check > 1.0:      # newer map: is the path still free?
            self.t_check = now
            if self._revealed():             # already seen on the way: pick the next one
                self._zero()
                self.mode = 'plan'
                return
            g = self._planning_grid()
            p = [tuple(self.pose[:2])] + self.fol.path[self.fol.i + 1:]
            bad = g.occ | (g.clear < planner.TIGHT - 0.03)
            a = p[0]
            for b in p[1:]:
                # ignore cells right at the robot: it may be leaving a tight spot
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 0 and not g.line(a, b, ~bad) \
                        and not (a == p[0] and bad[g.rc(*a)]):
                    self._zero()
                    self.mode = 'plan'
                    return
                a = b
        lin, ang, done = self.fol.step(self.pose)
        if done:
            self._zero()
            self.recover = 0
            if self.view is not None:
                self.mode, self.t_look = 'hold', now
                return
            if self.goal[0] == 'explore':
                self.explorer.visit(*self.front, self.pose)
                self.mode, self.t_look = 'look', now
                return
            if self.goal[0] == 'house' and self.gap > 0:
                return self._creep_begin(now)
            return self._end('arrived')
        why = self._cmd(lin, ang, now)
        if why:
            if self.goal[0] == 'explore' and self.front and self.t_pass is None:
                self.explorer.visit(*self.front, self.pose)
            self._recover(why, now)

    # ---- viewing pass ----
    def view_status(self):
        """{'viewed': [...], 'skipped': [...], 'active': bool} for the mission / GUI."""
        out = dict(viewed=[], skipped=[], active=self.t_pass is not None)
        for o in self.objs or []:
            d = dict(x=o['x'], y=o['y'], w=o['w'], h=o['h'], sides=len(o['done']), why=o['why'])
            out['viewed' if o['done'] or o['seen'] else 'skipped'].append(d)
        return out

    def _pass_begin(self, now):
        """True when the goal ended."""
        if self.t_pass is None:
            self._zero()
            self.t_pass, self.mode, self.ref, self.recover = now, 'plan', None, 0
            self.t_block = self.t_haz = self.t_empty = None
        if self.objs is None:
            self.objs = []
            for b in self.status.get('objects') or []:
                w, h = b['x1'] - b['x0'], b['y1'] - b['y0']
                if OBJ_MIN <= max(w, h) and max(w, h) <= OBJ_MAX:
                    self.objs.append(dict(x=(b['x0'] + b['x1']) / 2, y=(b['y0'] + b['y1']) / 2, w=w, h=h,
                                          done=[], left=list(range(VIEW_SIDES)), fails=0, seen=False,
                                          why=''))
        for o in self.objs:
            if not o['seen'] and o['left'] and self.is_seen(o):
                o['seen'], o['left'] = True, []
                if self.view and self.view[0] is o and self.mode in ('follow', 'hold', 'plan'):
                    self._zero()
                    self.view, self.mode = None, 'plan'
        if now - self.t_pass > self.view_cap:
            for o in self.objs:
                if o['left']:
                    o['why'] = 'time cap'
            self._end('arrived', 'viewing pass time cap')
            return True
        return False

    def _view_done(self, ok, why=''):
        if self.view is None:
            return
        o, side = self.view
        self.view = None
        if side in o['left']:
            o['left'].remove(side)
        if ok:
            o['done'].append(side)
            self.recover = 0
        else:
            o['fails'] += 1
            o['why'] = why
            if o['fails'] >= VIEW_TRIES:
                o['left'] = []

    def _plan_view(self, g, cost, par, now):
        best = None
        for o in self.objs:
            hw, hh = o['w'] / 2, o['h'] / 2
            opts = {}
            if not o['left']:
                continue
            for rc, k in cost.items():
                if not g.ok[rc]:
                    continue
                x, y = g.xy(*rc)
                dx, dy = x - o['x'], y - o['y']
                d = math.hypot(max(abs(dx) - hw, 0), max(abs(dy) - hh, 0))
                if not VIEW_MIN_D <= d <= VIEW_DIST + 0.30:
                    continue
                side = int(round(math.atan2(dy, dx) / (math.pi / 2))) % 4
                off = abs(wrap(math.atan2(dy, dx) - side * math.pi / 2))
                if side in o['left'] and off < 0.6:
                    opts.setdefault(side, []).append(
                        (k * 0.3 + 2.5 * abs(d - VIEW_DIST) + 0.3 * off, rc, x, y, k))
            for side in list(o['left']):
                hit = None
                for sc, rc, x, y, k in sorted(opts.get(side, []))[:60]:
                    ex, ey = min(max(x, o['x'] - hw), o['x'] + hw), min(max(y, o['y'] - hh), o['y'] + hh)
                    t = max(0.0, 1 - 0.10 / max(math.hypot(x - ex, y - ey), .1))
                    if g.line((x, y), (x + t * (ex - x), y + t * (ey - y)), ~g.occ):
                        hit = (k + 0.6 * len(o['done']), o, side, rc, x, y)
                        break
                if hit is None:
                    o['why'] = o['why'] or 'some sides unreachable'
                elif best is None or hit[0] < best[0]:
                    best = hit
        if best is None and g.hard == planner.HARD:
            g = self._planning_grid(planner.TIGHT)
            return self._plan_view(g, *planner.search(g, self.pose[:2]), now)
        if best is None:
            return self._end('arrived', 'viewing pass done')
        _, o, side, rc, x, y = best
        self.view = (o, side)
        self.fol = Follower(planner.smooth(g, planner.backtrace(par, rc), self.pose[:2]),
                            math.atan2(o['y'] - y, o['x'] - x), slow_yaw=VIEW_YAW_RATE)
        self.mode, self.ref, self.t_block, self.t_fol, self.t_check = 'follow', None, None, now, now

    def _hold(self, now):
        self._zero()
        if now - self.t_look > VIEW_HOLD:
            self._view_done(True)
            self.mode = 'plan'

    def _look(self, now):
        """Give SLAM a moment (map every 0.3 s) before choosing the next frontier."""
        self._zero()
        if now - self.t_look > 0.4:
            self.mode = 'plan'

    # ---- final approach to a house ----
    def _face(self):
        """(centre-to-face distance straight ahead, n returns, nearest return in the swept width):
        low quartile of the narrow corridor's x; CREEP_K-th smallest x across the body's width."""
        p = self.pts
        x = p[(np.abs(p[:, 1]) < CREEP_W) & (p[:, 0] > 0) & (p[:, 0] < 0.8), 0]
        b = np.sort(p[(np.abs(p[:, 1]) < HALF_WIDTH) & (p[:, 0] > 0), 0])
        return ((float(np.percentile(x, 25)) if x.size else math.inf), int(x.size),
                float(b[min(CREEP_K, b.size) - 1]) if b.size else math.inf)

    def _creep_begin(self, now):
        h = self.goal[1]
        x, y, th = self.pose
        # where the map says the face is: ray from the centre along the heading into the house box
        c, s = math.cos(th), math.sin(th)
        lo, hi = 0.0, math.inf
        for p, v, m, w in ((x, c, h['x'], h['w'] / 2), (y, s, h['y'], h['h'] / 2)):
            if abs(v) < 1e-9:
                lo, hi = (lo, hi) if abs(p - m) <= w else (math.inf, -math.inf)
            else:
                a, b = sorted(((m - w - p) / v, (m + w - p) / v))
                lo, hi = max(lo, a), min(hi, b)
        pred = lo if lo <= hi else math.hypot(max(abs(x - h['x']) - h['w'] / 2, 0),
                                              max(abs(y - h['y']) - h['h'] / 2, 0))
        d, n, _ = self._face()
        if n < CREEP_N:
            return self._creep_end('approach skipped: face not seen (%d returns)' % n)
        if abs(d - pred) > CREEP_OFF:
            return self._creep_end('approach skipped: face at %.3f m, map says %.3f' % (d, pred))
        self.parked = tuple(self.odom)
        self.mode, self.ref, self.t_creep = 'creep', None, now
        self.creep_s = CREEP_S + abs(d - FRONT - self.gap) / CREEP_V
        self.log('approach: face %.3f m ahead (map %.3f), creeping to gap %.3f' % (d, pred, self.gap))

    def _creep_end(self, why):
        self.log(why)
        self._end('arrived', why)

    def _creep(self, now):
        d, n, near = self._face()
        if n < CREEP_N:
            return self._creep_end('approach stopped: face lost (%d returns)' % n)
        # forward: the face's robust gap, but nothing in the swept width may pass gap - CREEP_TOL;
        # backward only when the face itself is too close (a point beside the body must not push it back)
        left = d - FRONT - self.gap
        if left > -CREEP_DONE:
            left = max(0.0, min(left, near + CREEP_TOL - FRONT - self.gap))
        if abs(left) <= CREEP_DONE:
            return self._creep_end('approached: gap %.3f m' % (d - FRONT))
        if now - self.t_creep > self.creep_s:
            return self._creep_end('approach stopped: timeout, gap %.3f m' % (d - FRONT))
        if self.ref is None:
            self.ref = (now,) + self.odom
        t, x0, y0, _ = self.ref
        if math.hypot(self.odom[0] - x0, self.odom[1] - y0) > 0.005:
            self.ref = (now,) + self.odom
        elif now - t > 1.5:              # pushing on something the scan does not show
            return self._creep_end('approach stopped: not moving, gap %.3f m' % (d - FRONT))
        v = math.copysign(max(CREEP_VMIN, min(CREEP_V, 0.6 * abs(left))), left)
        if v < 0:                        # the map stop was already too close: back up, rear guarded
            v = guard(v, 0.0, self.pts)[0]
        self._send(v, 0.0)

    def _leave(self, now):
        """Back straight up from a house so the camera tip clears it when turning."""
        if self.back0 is None:           # from where it is now (it may have backed or been driven)
            self.back0 = self.odom[:2] + (now,)
        x, y, t = self.back0
        if (math.hypot(self.odom[0] - x, self.odom[1] - y) >= LEAVE_M or now - t > LEAVE_S
                or ahead(self.pts, -1) < 0.04):
            self._zero()
            self.parked, self.mode, self.back0 = None, 'plan', None
            return
        lin, ang, _ = guard(-BACK_V, 0.0, self.pts)
        self._send(lin, ang)
