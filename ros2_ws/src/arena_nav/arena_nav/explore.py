"""Frontier patches on the full-resolution grid and the viewpoint to look at each from."""
import math
import numpy as np
from planner import backtrace, box, smooth

MIN_CELLS = 10       # 1 cm cells; smaller patches are speckle
VIEW_MIN, VIEW_MAX = 0.16, 1.40
MAX_VISITS = 8
TILE = 25
BIG = 25             # first sweep ignores smaller patches
MOVE_MIN = 0.12      # a viewpoint must be this far from the robot and earlier views of the patch:
                     # slam_toolbox adds a scan only after 5 cm of travel
SAME = 0.12          # patches closer than this are the same one for the visit counter


def patches(data, res, origin, min_cells=MIN_CELLS):
    g = np.asarray(data)
    u = g < 0
    u &= box(u, 2) > 0.45                # gaps between sparse beams are not frontiers
    free, unk = g == 0, np.pad(u, 1, constant_values=True)
    near = unk[:-2, 1:-1] | unk[2:, 1:-1] | unk[1:-1, :-2] | unk[1:-1, 2:]
    cells = set(zip(*(a.tolist() for a in np.nonzero(free & near))))
    out = []
    while cells:
        st = [cells.pop()]
        comp = list(st)
        while st:
            r, c = st.pop()
            for dr in (-2, -1, 0, 1, 2):     # bridge 1-cell gaps
                for dc in (-2, -1, 0, 1, 2):
                    n = (r + dr, c + dc)
                    if n in cells:
                        cells.remove(n)
                        st.append(n)
                        comp.append(n)
        if len(comp) >= min_cells:
            tiles = {}
            for r, c in comp:            # long frontiers are split so each piece gets a goal
                tiles.setdefault((r // TILE, c // TILE), []).append((r, c))
            big = [t for t in tiles.values() if len(t) >= min_cells] or [comp]
            for t in big:
                a = np.array(t, float)
                m = a[np.argmin(((a - a.mean(0)) ** 2).sum(1))]   # a real cell
                out.append((origin[0] + (m[1] + .5) * res, origin[1] + (m[0] + .5) * res, len(t)))
    return out


def viewpoint(grid, cost, fx, fy, avoid=()):
    """Cheapest reachable cell that sees (fx, fy). cost: {rc: m} from planner.search."""
    best = None
    R = int(VIEW_MAX / grid.cell)
    r0, c0 = grid.rc(fx, fy)
    cand = []
    for (r, c), k in cost.items():
        if abs(r - r0) > R or abs(c - c0) > R or not grid.ok[r, c]:
            continue
        x, y = grid.xy(r, c)
        d = math.hypot(x - fx, y - fy)
        if VIEW_MIN <= d <= VIEW_MAX and all(math.hypot(x - a, y - b) >= MOVE_MIN for a, b in avoid):
            cand.append((k + 0.6 * abs(d - 0.45), r, c, x, y))
    cand.sort()
    for s, r, c, x, y in cand[:300] + cand[300::25]:
        e = (fx + (x - fx) * .06 / max(.06, math.hypot(x - fx, y - fy)),
             fy + (y - fy) * .06 / max(.06, math.hypot(x - fx, y - fy)))
        if grid.line((x, y), e, ~grid.occ):
            best = (s, (r, c))
            break
    return best


class Explorer:
    def __init__(self):
        self.rounds = 0
        self.spun = False
        self.nudged = False
        self.views = []          # (patch x, y, robot x, y)

    def seen_from(self, x, y):
        return [(v[2], v[3]) for v in self.views if math.hypot(v[0] - x, v[1] - y) < SAME]

    def visit(self, x, y, pose):
        self.views.append((x, y, pose[0], pose[1]))

    def choose(self, grid, cost, par, data, res, origin, start_xy, extra=(), only_extra=False,
               big_only=False):
        """(path, (fx, fy)) or None when nothing reachable is left. extra: more (x, y, n) targets."""
        opts = []
        mine = [p for p in patches(data, res, origin) if p[2] >= (BIG if big_only else MIN_CELLS)]
        for x, y, n in ([] if only_extra else mine) + list(extra):
            v = self.seen_from(x, y)
            if len(v) >= MAX_VISITS:
                continue
            p = viewpoint(grid, cost, x, y, v + [tuple(start_xy[:2])])
            if p:
                opts.append((p[0] - 0.008 * min(n, 100) + 0.6 * len(v), p[1], (x, y)))
        if not opts:
            return None
        _, rc, f = min(opts)
        return smooth(grid, backtrace(par, rc), start_xy), f

    def patrol(self, grid, cost, par, start_xy, gap=0.35):
        """Frontiers exhausted but the map isn't accepted: go where no view was taken yet (more hits
        restore walls that drift erased). None when every reachable cell is near an old viewpoint."""
        seen = np.array([(v[2], v[3]) for v in self.views] + [tuple(start_xy[:2])])
        best = None
        for i, (rc, k) in enumerate(cost.items()):
            if i % 3 or not grid.ok[rc]:
                continue
            x, y = grid.xy(*rc)
            d = float(np.hypot(seen[:, 0] - x, seen[:, 1] - y).min())
            if d >= gap and (best is None or d - 0.1 * k > best[0]):
                best = (d - 0.1 * k, rc, (x, y))
        return (smooth(grid, backtrace(par, best[1]), start_xy), best[2]) if best else None
