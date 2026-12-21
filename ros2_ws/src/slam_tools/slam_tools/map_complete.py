"""Is the square arena fully mapped? Plus the freeze state machine. Pure numpy/stdlib, no ROS.

assess(grid, res, origin, robot_xy, cfg) -> dict        (grid: int8 HxW, -1/0/100, row 0 = min y)
Supervisor(cfg).update(now, result, still, map_id) -> list of actions, see class.
"""
import math
from collections import deque

import numpy as np

DEFAULTS = dict(
    robot_radius=0.105,
    side_min=1.2, side_max=4.0,     # plausible arena side, m
    aspect_max=1.15,                # the barrier is a square
    wall_tol=0.07,                  # half width of the band counted as wall (drift-thickened), m
    wall_bin=0.02,                  # coverage bin along a side, m
    wall_line_min=0.35,             # a line must cover this much of the extent to be a side
    side_cov_min=0.90,              # each side must be covered this much...
    side_gap_max=0.15,              # ...with no gap longer than this, m
    inset=0.06,                     # frontiers closer than this to the barrier are ignored, m
    seal=0.02,                      # occupied cells are grown this much to close outline leaks, m
    speck_cells=12,                 # unknown islands up to this size are noise
    patch_cells=20,                 # smallest frontier patch that matters
    reach_extra=0.30,               # a patch counts if within this of where the robot can stand, m
    obj_inset=0.10, obj_cells=15,   # interior objects: informational only
    max_seen_unknown=0.12,          # sanity: unknown share of the square's inside
)


def dilate(m, r):
    """Binary dilation by a disk of r cells."""
    r = int(r)
    if r <= 0:
        return m.copy()
    h, w = m.shape
    out = np.zeros_like(m)
    cs = np.zeros((h, w + 1), np.int32)
    np.cumsum(m, axis=1, out=cs[:, 1:])
    x = np.arange(w)
    for dy in range(-r, r + 1):
        k = int(math.sqrt(r * r - dy * dy))
        hit = cs[:, np.minimum(x + k + 1, w)] - cs[:, np.maximum(x - k, 0)] > 0
        if dy >= 0:
            out[dy:] |= hit[:h - dy]
        else:
            out[:dy] |= hit[-dy:]
    return out


def grow4(m):
    o = m.copy()
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    return o


def flood(seed, allowed, steps=None):
    cur = seed & allowed
    n = cur.sum()
    while steps is None or steps > 0:
        cur = grow4(cur) & allowed
        k = cur.sum()
        if k == n:
            break
        n = k
        if steps is not None:
            steps -= 1
    return cur


def components(m):
    """8-connected components as lists of (row, col)."""
    left = set(map(tuple, np.argwhere(m).tolist()))
    out = []
    while left:
        s = left.pop()
        q, comp = deque([s]), [s]
        while q:
            y, x = q.popleft()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    c = (y + dy, x + dx)
                    if c in left:
                        left.remove(c)
                        q.append(c)
                        comp.append(c)
        out.append(comp)
    return out


def _lines(u, v, cfg):
    """Lowest and highest u where occupied points form a long line along v, or None."""
    b = cfg['wall_bin']
    lo = u.min()
    ui = ((u - lo) / b).astype(int)
    vi = ((v - v.min()) / b).astype(int)
    occ = np.zeros((ui.max() + 1, vi.max() + 1), bool)
    occ[ui, vi] = True
    # coverage along v inside a +-wall_tol band around each u
    k = max(1, int(cfg['wall_tol'] / b + 1e-6))
    cs = np.vstack([np.zeros((1, occ.shape[1]), int), np.cumsum(occ, axis=0)])
    n = occ.shape[0]
    i = np.arange(n)
    cov = ((cs[np.minimum(i + k + 1, n)] - cs[np.maximum(i - k, 0)]) > 0).sum(1)
    need = max(cfg['wall_line_min'] * np.ptp(v), 0.35 * cfg['side_min']) / b
    good = np.nonzero(cov >= need)[0]
    if not len(good):
        return None

    def refine(g):
        sel = np.abs(u - (lo + (g + .5) * b)) <= (k + .5) * b
        c = np.median(u[sel])
        return float(np.median(u[np.abs(u - c) <= cfg['wall_tol']]))
    # outermost band reaching near the best local coverage, not just its leading edge
    def edge(idx):
        first = idx[0]
        near = [j for j in idx if abs(j - first) <= 2 * k]
        top = max(cov[j] for j in near)         # the plateau's middle is the wall's centre
        flat = [j for j in near if cov[j] >= 0.98 * top]
        return flat[len(flat) // 2]
    return refine(edge(list(good))), refine(edge(list(good[::-1])))


def find_square(P, cfg):
    """Fit the barrier to occupied points P (N x 2, m). Returns dict or None."""
    if len(P) < 100:
        return None

    def sharp(a):
        c, s = math.cos(a), math.sin(a)
        tot = 0.
        for q in (c * P[:, 0] + s * P[:, 1], -s * P[:, 0] + c * P[:, 1]):
            h = np.bincount(((q - q.min()) / 0.02).astype(int)).astype(float)
            h = np.convolve(h, [.25, .5, .25], 'same')
            tot += (h * h).sum()
        return tot
    coarse = np.radians(np.arange(-45, 45, 1.))
    a0 = max(coarse, key=sharp)
    a = max(a0 + np.radians(np.arange(-1, 1.01, .2)), key=sharp)
    c, s = math.cos(a), math.sin(a)
    u, v = c * P[:, 0] + s * P[:, 1], -s * P[:, 0] + c * P[:, 1]
    lu, lv = _lines(u, v, cfg), _lines(v, u, cfg)
    if lu is None or lv is None:
        return None
    u0, u1 = lu
    v0, v1 = lv
    if min(u1 - u0, v1 - v0) < 0.3:
        return None
    sides = {}
    for name, d, t, t0, t1 in (('u_min', u - u0, v, v0, v1), ('u_max', u - u1, v, v0, v1),
                               ('v_min', v - v0, u, u0, u1), ('v_max', v - v1, u, u0, u1)):
        n = max(1, int(round((t1 - t0) / cfg['wall_bin'])))
        sel = (np.abs(d) <= cfg['wall_tol']) & (t >= t0) & (t < t1)
        hit = np.zeros(n, bool)
        hit[np.minimum(((t[sel] - t0) / (t1 - t0) * n).astype(int), n - 1)] = True
        gap = run = 0
        for x in hit:
            run = 0 if x else run + 1
            gap = max(gap, run)
        sides[name] = dict(coverage=float(hit.mean()), gap=gap * (t1 - t0) / n)
    cor = [(c * p - s * q, s * p + c * q) for p, q in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
    return dict(angle=math.degrees(a), u=(u0, u1), v=(v0, v1), corners=cor, sides=sides)


def assess(grid, res, origin, robot_xy, cfg=None):
    cfg = dict(DEFAULTS, **(cfg or {}))
    out = dict(complete=False, reasons=[], square=None, frontiers=[], objects=[],
               unknown_share=None)
    why = out['reasons']
    grid = np.asarray(grid)
    rc = np.argwhere(grid >= 50)
    P = np.c_[rc[:, 1] + .5, rc[:, 0] + .5] * res + np.asarray(origin, float)[:2]
    sq = find_square(P, cfg)
    if sq is None:
        why.append('no closed square found')
        return out
    out['square'] = dict(angle=sq['angle'], corners=sq['corners'], sides=sq['sides'])
    du, dv = sq['u'][1] - sq['u'][0], sq['v'][1] - sq['v'][0]
    out['square']['size'] = (du, dv)
    if not all(cfg['side_min'] <= x <= cfg['side_max'] for x in (du, dv)):
        why.append('side length %.2f x %.2f m not plausible' % (du, dv))
    if max(du, dv) / min(du, dv) > cfg['aspect_max']:
        why.append('not square: %.2f x %.2f m' % (du, dv))
    for n, d in sq['sides'].items():
        if d['coverage'] < cfg['side_cov_min'] or d['gap'] > cfg['side_gap_max']:
            why.append('side %s: %.0f%% seen, gap %.2f m' % (n, 100 * d['coverage'], d['gap']))

    # work on the square only (strays outside can make /map much larger)
    cor = np.array(sq['corners'])
    lo = np.floor((cor.min(0) - np.asarray(origin)[:2]) / res).astype(int) - 5
    hi = np.ceil((cor.max(0) - np.asarray(origin)[:2]) / res).astype(int) + 5
    H, W = hi[1] - lo[1], hi[0] - lo[0]
    g = np.full((H, W), -1, np.int8)
    sy, sx = max(lo[1], 0), max(lo[0], 0)
    ey, ex = min(hi[1], grid.shape[0]), min(hi[0], grid.shape[1])
    g[sy - lo[1]:ey - lo[1], sx - lo[0]:ex - lo[0]] = grid[sy:ey, sx:ex]
    org = np.asarray(origin, float)[:2] + lo * res
    X = org[0] + (np.arange(W) + .5) * res
    Y = org[1] + (np.arange(H) + .5) * res
    a = math.radians(sq['angle'])
    U = math.cos(a) * X[None] + math.sin(a) * Y[:, None]
    V = -math.sin(a) * X[None] + math.cos(a) * Y[:, None]

    def inside(m):
        return ((U > sq['u'][0] + m) & (U < sq['u'][1] - m) &
                (V > sq['v'][0] + m) & (V < sq['v'][1] - m))
    ins = inside(cfg['inset'])
    occ = g >= 50
    unk = (g < 0)
    for comp in components(unk & ins):
        if len(comp) <= cfg['speck_cells']:
            ys, xs = zip(*comp)
            # only true islands: not part of a larger unknown area outside the inset
            unk[list(ys), list(xs)] = False
    free = ~occ & ~unk
    for comp in components(dilate(occ & inside(cfg['obj_inset']), 2)):
        ys, xs = np.array(comp).T
        n = int(occ[ys, xs].sum())
        if n >= cfg['obj_cells']:       # axis-aligned box in the map frame; undo the 2-cell growth
            out['objects'].append(dict(
                x0=float(org[0] + (xs.min() + 2) * res), x1=float(org[0] + (xs.max() - 1) * res),
                y0=float(org[1] + (ys.min() + 2) * res), y1=float(org[1] + (ys.max() - 1) * res),
                cells=n))
    out['objects'].sort(key=lambda b: -b['cells'])
    sealed = dilate(occ, round(cfg['seal'] / res))

    stand = free & ~dilate(occ, math.ceil(cfg['robot_radius'] / res)) & inside(0)
    ry, rx = int((robot_xy[1] - org[1]) // res), int((robot_xy[0] - org[0]) // res)
    seed = np.zeros_like(occ)
    if 0 <= ry < H and 0 <= rx < W:
        seed[ry, rx] = True
        seed = dilate(seed, round(0.20 / res)) & stand      # robot may be close to a wall
    if not seed.any():
        why.append('robot is not in mapped free space inside the square')
        return out
    reach = flood(seed, stand)
    near = flood(reach, free & ~sealed, round((cfg['robot_radius'] + cfg['reach_extra']) / res))
    fr = near & ins & grow4(unk & ~sealed)
    for comp in components(fr):
        if len(comp) >= cfg['patch_cells']:
            m = np.mean(comp, 0)
            out['frontiers'].append(dict(cells=len(comp), x=float(org[0] + (m[1] + .5) * res),
                                         y=float(org[1] + (m[0] + .5) * res)))
    out['frontiers'].sort(key=lambda f: -f['cells'])
    if out['frontiers']:
        why.append('%d unexplored edges (largest %d cells)' % (
            len(out['frontiers']), out['frontiers'][0]['cells']))
    share = float((unk & ins).sum() / max(1, ins.sum()))
    out['unknown_share'] = share
    if share > cfg['max_seen_unknown']:
        why.append('%.0f%% of the inside is unknown' % (100 * share))
    out['complete'] = not why
    return out


MAPPING, STOPPING, FREEZING, VERIFYING, SAVING, FROZEN, FAILED = (
    'mapping', 'stopping', 'freezing', 'verifying', 'saving', 'frozen', 'failed')


class MapGate:
    """Drops /map messages from before the last reset. A map is accepted only if its header stamp is
    newer than the reset by min_age_s AND min_age_s has passed locally, so a queued or latched old map
    can't trigger a freeze. Stamps are the ROS clock of the Pi (same machine as slam_toolbox)."""

    def __init__(self, min_age_s=5.0):
        self.min_age, self.t_reset, self.ros_reset, self.last = min_age_s, None, None, None

    def reset(self, now, ros_now):
        self.t_reset, self.ros_reset, self.last = now, ros_now, None

    def accept(self, stamp, now):
        if self.last is not None and stamp < self.last:
            return False
        if self.t_reset is not None and (now - self.t_reset < self.min_age or
                                         stamp <= self.ros_reset + self.min_age):
            return False
        self.last = stamp
        return True


class Supervisor:
    """complete for hold_s -> robot still for still_s -> freeze ONCE -> map unchanged for verify_s
    -> save -> frozen. Actions: ('freeze',) ('save',) ('frozen', bool). Never freezes twice per map.

    The caller answers 'freeze' with on_freeze(ok) and 'save' with on_saved(ok).
    """

    def __init__(self, cfg=None):
        self.cfg = dict(hold_s=3.0, still_s=1.0, stop_timeout_s=15.0, freeze_timeout_s=5.0,
                        verify_s=2.0, save_timeout_s=25.0, timeout_s=240.0,
                        # edges that don't shrink for stale_s, or any left after edges_s with
                        # all four sides closed, are given up (0 = never)
                        stale_s=0.0, edges_s=0.0)
        self.cfg.update(cfg or {})
        self.reset(None)

    def reset(self, now):
        self.epoch = getattr(self, 'epoch', 0) + 1      # late answers from before a reset are dropped
        self.state, self.reason, self.result = MAPPING, '', None
        self.t0 = now
        self.t_complete = self.t_still = self.t_state = None
        self.freeze_sent, self.freeze_ok, self.save_ok = False, None, None
        self.ref, self.changes = None, 0
        self.edges, self.t_edges = [], None             # [x, y, cells, t of last shrink]
        return [('frozen', False)]

    def _go(self, state, now, reason=''):
        self.state, self.t_state, self.reason = state, now, reason

    def on_freeze(self, ok, epoch=None):
        if self.state == FREEZING and epoch in (None, self.epoch):
            self.freeze_ok = bool(ok)

    def on_saved(self, ok, epoch=None):
        if self.state == SAVING and epoch in (None, self.epoch):
            self.save_ok = bool(ok)

    def _give_up(self, now, result):
        """result with hopeless frontiers removed once only frontiers stand in the way."""
        c = self.cfg
        if not (c['stale_s'] or c['edges_s']) or result['complete']:
            return result
        if not result['frontiers'] or len(result['reasons']) != 1 or 'unexplored' not in result['reasons'][0]:
            self.edges, self.t_edges = [], None
            return result
        self.t_edges = now if self.t_edges is None else self.t_edges
        new, left = [], []
        for f in result['frontiers']:
            e = next((q for q in self.edges if math.hypot(q[0] - f['x'], q[1] - f['y']) < 0.15), None)
            e = [f['x'], f['y'], f['cells'], now] if e is None else \
                [f['x'], f['y'], f['cells'], now] if f['cells'] < 0.8 * e[2] else [f['x'], f['y'], e[2], e[3]]
            new.append(e)
            if not (c['stale_s'] and now - e[3] >= c['stale_s']):
                left.append(f)
        self.edges = new
        if c['edges_s'] and now - self.t_edges >= c['edges_s']:
            left = []
        if len(left) == len(result['frontiers']):
            return result
        out = dict(result, frontiers=left, complete=not left)
        out['reasons'] = [] if not left else ['%d unexplored edges (largest %d cells), %d given up' % (
            len(left), left[0]['cells'], len(result['frontiers']) - len(left))]
        return out

    def update(self, now, result=None, still=False, map_id=None):
        c = self.cfg
        if self.t0 is None:
            self.t0 = now
        if result is not None:
            self.result = self._give_up(now, result) if self.state in (MAPPING, STOPPING) else result
        done = bool(self.result and self.result['complete'])
        if self.state in (MAPPING, STOPPING):
            if not done:
                self.t_complete = self.t_still = None
                if self.state == STOPPING:
                    self._go(MAPPING, now)
            elif self.t_complete is None:
                self.t_complete = now
            if now - self.t0 > c['timeout_s'] and self.state == MAPPING:
                why = '; '.join(self.result['reasons']) if self.result else 'no map'
                self._go(FAILED, now, 'timeout: ' + (why or 'completeness not held'))
                return [('frozen', False)]
        if self.state == MAPPING and done and now - self.t_complete >= c['hold_s']:
            self._go(STOPPING, now)
            self.t_still = None
        if self.state == STOPPING:
            if not still:
                self.t_still = None
                if now - self.t_state > c['stop_timeout_s']:
                    self._go(FAILED, now, 'robot did not stop')
                    return [('frozen', False)]
            elif self.t_still is None:
                self.t_still = now
            elif now - self.t_still >= c['still_s'] and not self.freeze_sent:
                self.freeze_sent, self.freeze_ok = True, None
                self._go(FREEZING, now)
                return [('freeze',)]
        elif self.state == FREEZING:
            if self.freeze_ok:
                self.ref = map_id
                self._go(VERIFYING, now)
            elif self.freeze_ok is False or now - self.t_state > c['freeze_timeout_s']:
                # no retry: the service toggles, a second call could unfreeze
                self._go(FAILED, now, 'pause call failed or unanswered; pause state unknown')
                return [('frozen', False)]
        elif self.state == VERIFYING:
            if map_id != self.ref:
                self.ref, self.t_state = map_id, now        # one update may be in flight
                self.changes = self.changes + 1
                if self.changes > 3:
                    self._go(FAILED, now, 'map still changes after the pause call')
                    return [('frozen', False)]
            elif now - self.t_state >= c['verify_s']:
                self.save_ok = None
                self._go(SAVING, now)
                return [('save',)]
        elif self.state == SAVING:
            if self.save_ok is not None or now - self.t_state > c['save_timeout_s']:
                self._go(FROZEN, now, '' if self.save_ok else 'map save failed')
                return [('frozen', True)]
        elif self.state == FROZEN and map_id != self.ref:
            # the real proof of the pause: the robot moves later and /map must not change
            self._go(FAILED, now, 'map changed after freeze')
            return [('frozen', False)]
        return []

    def status(self, now):
        r = self.result or {}
        return dict(state=self.state, reason=self.reason, frozen=self.state == FROZEN,
                    stop=self.state in (STOPPING, FREEZING, VERIFYING, SAVING),
                    elapsed=None if self.t0 is None else round(now - self.t0, 1),
                    complete=bool(r.get('complete')), reasons=r.get('reasons', []),
                    frontiers=r.get('frontiers', []), square=r.get('square'), objects=r.get('objects', []),
                    unknown_share=r.get('unknown_share'), save_ok=self.save_ok)
