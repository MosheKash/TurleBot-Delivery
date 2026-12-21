"""Grid planning on an OccupancyGrid (numpy + stdlib). Cells are pooled to CELL metres.

A single Dijkstra from the robot gives the cost to every cell, so choosing among many goals and
extracting a path are both cheap; astar() is the single-goal form with a heuristic.
"""
import heapq
import math
import numpy as np

CELL = 0.02
TIGHT = 0.122        # fallback when nothing is reachable at HARD (drift-thickened walls)
HARD = 0.125          # min distance of the robot centre from a wall: camera lens is ~0.12 m ahead
SOFT = 0.20          # prefer to stay this far away
ESCAPE_R = 0.25      # near the start, cells closer than HARD are allowed at high cost ...
ESCAPE_CLEAR = 0.07  # ... down to this clearance, so a robot starting beside a wall can leave
UNKNOWN_CLEAR = 0.05 # unknown cells are blocked, with only this inflation (live scan guards them)
BIG = 9.9


def clearance(mask, cell, reach=SOFT + 0.04):
    """Distance (m) to the nearest True cell, capped at `reach`."""
    k = int(math.ceil(reach / cell))
    H, W = mask.shape
    p = np.zeros((H + 2 * k, W + 2 * k), bool)
    p[k:k + H, k:k + W] = mask
    out = np.full(mask.shape, BIG)
    off = sorted(((dy, dx) for dy in range(-k, k + 1) for dx in range(-k, k + 1)
                  if dx * dx + dy * dy <= k * k), key=lambda o: -(o[0] ** 2 + o[1] ** 2))
    for dy, dx in off:
        out[p[k + dy:k + dy + H, k + dx:k + dx + W]] = cell * math.hypot(dx, dy)
    return out


def box(m, k):
    """Share of True cells in the (2k+1)^2 window (outside counts as True)."""
    a = np.pad(m.astype(np.float32), k + 1, constant_values=1.0).cumsum(0).cumsum(1)
    n = 2 * k + 1
    return (a[n:, n:] - a[:-n, n:] - a[n:, :-n] + a[:-n, :-n])[:m.shape[0], :m.shape[1]] / n ** 2


class Grid:
    def __init__(self, data, res, origin, hard=HARD):
        g = np.asarray(data)
        q = max(1, int(round(CELL / res)))
        H, W = -(-g.shape[0] // q), -(-g.shape[1] // q)
        p = np.full((H * q, W * q), -1, np.int8)
        p[:g.shape[0], :g.shape[1]] = g
        b = p.reshape(H, q, W, q)
        self.occ = (b >= 50).any((1, 3))
        # lone unknown cells are gaps between sparse beams, not unexplored space
        unk = (b < 0).sum((1, 3)) * 2 > q * q
        self.unk = ~self.occ & unk & (box(unk, 1) > 0.45)
        self.free = ~self.occ & ~self.unk
        self.cell, self.origin, self.shape = res * q, (float(origin[0]), float(origin[1])), (H, W)
        self.clear = clearance(self.occ, self.cell)
        self.uclear = clearance(self.unk, self.cell, UNKNOWN_CLEAR + self.cell)
        self.ok = self.free & (self.clear >= hard) & (self.uclear >= UNKNOWN_CLEAR)
        self.hard = hard
        self.cost = 1.0 + 4.0 * np.clip((SOFT - self.clear) / (SOFT - HARD), 0, 1) ** 2

    def rc(self, x, y):
        return (int(math.floor((y - self.origin[1]) / self.cell)),
                int(math.floor((x - self.origin[0]) / self.cell)))

    def xy(self, r, c):
        return (self.origin[0] + (c + .5) * self.cell, self.origin[1] + (r + .5) * self.cell)

    def inside(self, r, c):
        return 0 <= r < self.shape[0] and 0 <= c < self.shape[1]

    def line(self, a, b, mask):
        """True if every cell sampled on the segment a-b (xy) satisfies mask."""
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.cell * .5)) + 1)
        t = np.linspace(0, 1, n)
        c = np.floor((a[0] + t * (b[0] - a[0]) - self.origin[0]) / self.cell).astype(int)
        r = np.floor((a[1] + t * (b[1] - a[1]) - self.origin[1]) / self.cell).astype(int)
        if r.min() < 0 or c.min() < 0 or r.max() >= self.shape[0] or c.max() >= self.shape[1]:
            return False
        return bool(mask[r, c].all())


NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
      (-1, -1, 2 ** .5), (-1, 1, 2 ** .5), (1, -1, 2 ** .5), (1, 1, 2 ** .5)]


def search(grid, start_xy, goal_rc=None):
    """Dijkstra (A* when goal_rc is given). Returns (cost dict rc->m, parent dict)."""
    s = grid.rc(*start_xy)
    if not grid.inside(*s):
        return {}, {}
    H, W = grid.shape
    ok, cost, cl, occ, cell = grid.ok, grid.cost, grid.clear, grid.occ, grid.cell
    esc2 = (ESCAPE_R / cell) ** 2

    def h(n):
        return 0.0 if goal_rc is None else math.hypot(n[0] - goal_rc[0], n[1] - goal_rc[1]) * cell
    g, par, done, pq = {s: 0.0}, {s: None}, set(), [(h(s), s)]
    while pq:
        _, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        if u == goal_rc:
            break
        for dr, dc, w in NB:
            r, c = u[0] + dr, u[1] + dc
            if not (0 <= r < H and 0 <= c < W) or (r, c) in done:
                continue
            if ok[r, c]:
                if not ok[u] and cl[u] < grid.hard and cl[r, c] < cl[u]:
                    continue
                k = cost[r, c]
            elif ((r - s[0]) ** 2 + (c - s[1]) ** 2 <= esc2 and not occ[r, c] and not ok[u]
                  and cl[r, c] >= min(ESCAPE_CLEAR, cl[s]) and cl[r, c] >= cl[u] - 1e-9):
                k = 15.0             # escape: only ever away from obstacles
            else:
                continue
            ng = g[u] + w * k * cell
            if ng < g.get((r, c), 1e18):
                g[(r, c)], par[(r, c)] = ng, u
                heapq.heappush(pq, (ng + h((r, c)), (r, c)))
    return {n: g[n] for n in done}, par


def backtrace(par, rc):
    out = []
    while rc is not None:
        out.append(rc)
        rc = par[rc]
    return out[::-1]


def smooth(grid, cells, start_xy):
    """Shortcut while the straight line stays in ok cells; returns xy waypoints."""
    pts = [tuple(start_xy)] + [grid.xy(*c) for c in cells[1:]]
    # shortcuts may not cut closer to obstacles than the original path does
    good = grid.ok & (grid.clear >= min(SOFT, grid.hard + 0.02))
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = i + 1
        for k in range(min(len(pts) - 1, i + 60), i + 1, -1):
            if grid.line(pts[i], pts[k], good):
                j = k
                break
        out.append(pts[j])
        i = j
    return out


def astar(grid, start_xy, goal_xy):
    rc = grid.rc(*goal_xy)
    if not grid.inside(*rc) or not grid.ok[rc]:
        return None
    g, par = search(grid, start_xy, rc)
    return smooth(grid, backtrace(par, rc), start_xy) if rc in g else None
