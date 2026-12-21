"""Semantic labels for a lidar map: the ROS-free core (numpy + OpenCV).

The camera only names things; the lidar map supplies their shape. For each camera
frame, lidar points are projected into image columns and vote for the house color of
the box they fall in, or "not a house". Votes accumulate in map-fixed cells, and
classify() labels the map's occupied cells.

Frames: base_link x forward, y left. Image columns grow to the right.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

COLORS = ('red', 'green', 'blue', 'purple')
# Labels in the output grid
NONE, UNKNOWN, BORDER, OBSTACLE, HOUSE0 = 0, 1, 2, 3, 10   # HOUSE0 + color index
SKIP, NOT_HOUSE = -1, 0                                    # votes; color i votes i + 1


@dataclass
class Camera:
    """Pinhole camera in base_link. x/y/yaw/hfov are to be calibrated on the robot."""
    width: int = 640
    hfov_deg: float = 50.0
    x: float = 0.12
    y: float = -0.04
    yaw_deg: float = 0.0

    @property
    def focal(self):
        return self.width / 2 / math.tan(math.radians(self.hfov_deg) / 2)

    def project(self, pts):
        """(column, depth along the optical axis) of Nx2 base_link points."""
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        dx, dy = pts[:, 0] - self.x, pts[:, 1] - self.y
        fwd, left = c * dx + s * dy, -s * dx + c * dy
        u = np.full(len(pts), -1.0)
        ok = fwd > 0.05
        u[ok] = self.width / 2 - self.focal * left[ok] / fwd[ok]
        return u, np.where(ok, fwd, np.inf)


def vote_points(pts, boxes, cam, edge_px=8, house_depth=0.30, occlusion_gap=0.06,
                max_range=2.5):
    """Votes for Nx2 base_link points. boxes: (color index, x, width) in pixels.

    Points near a box edge, hidden behind nearer points, or out of view get SKIP.
    """
    votes = np.full(len(pts), SKIP, dtype=np.int8)
    if not len(pts):
        return votes
    u, d = cam.project(pts)
    vis = (u >= edge_px) & (u < cam.width - edge_px) & (d < max_range)
    # hidden from the camera: deeper than the nearest point within +-1 column bin
    n = cam.width // 8 + 2
    near = np.full(n, np.inf)
    b = np.clip(u / 8, 0, n - 1).astype(int)
    np.minimum.at(near, b[vis], d[vis])
    nn = np.minimum(near, np.minimum(np.r_[near[1:], np.inf], np.r_[np.inf, near[:-1]]))
    # a slanted surface changes depth across neighboring bins, so allow for that
    vis &= d <= nn[b] + occlusion_gap + 0.06 * np.where(np.isfinite(d), d, 0)
    votes[vis] = NOT_HOUSE
    claimed = np.zeros(len(pts), dtype=int)
    for color, x, w in boxes:
        inside = vis & (u > x + edge_px) & (u < x + w - edge_px)
        edge = vis & ~inside & (u > x - edge_px) & (u < x + w + edge_px)
        claimed += inside
        votes[edge & (claimed == 0)] = SKIP
        if inside.any():
            front = np.percentile(d[inside], 10)
            votes[inside] = np.where(d[inside] <= front + house_depth, color + 1, SKIP)
    votes[claimed > 1] = SKIP          # overlapping boxes: ambiguous
    return votes


def drop_nested(boxes, inside=0.7):
    """boxes: (color index, x, y, width, height). Drops a box that lies mostly (>= `inside` of its
    area) within a bigger box of another color: a darker patch of one house read as another color
    (2026-12-08: purple patches on the red face, blue on the shaded part of green)."""
    keep = []
    for a in boxes:
        ca, xa, ya, wa, ha = a
        nested = False
        for cb, xb, yb, wb, hb in boxes:
            if cb == ca or wb * hb <= wa * ha:
                continue
            ix = max(0, min(xa + wa, xb + wb) - max(xa, xb))
            iy = max(0, min(ya + ha, yb + hb) - max(ya, yb))
            if ix * iy >= inside * wa * ha:
                nested = True
                break
        if not nested:
            keep.append(a)
    return keep


def transform(pts, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return pts @ np.array([[c, s], [-s, c]]) + np.asarray(pose[:2])


class VoteGrid:
    """Votes in map-fixed cells. Old votes lose weight only when a cell is seen again."""

    def __init__(self, size=8.0, res=0.01, n_colors=len(COLORS), keep=0.97):
        self.res, self.n, self.keep = res, int(round(size / res)), keep
        self.o = -size / 2
        self.v = np.zeros((self.n, self.n, n_colors + 1), np.float32)

    def clear(self):
        self.v[:] = 0

    def add(self, pts_map, votes):
        ij = np.floor((pts_map - self.o) / self.res).astype(int)
        ok = (votes >= 0) & (ij >= 0).all(1) & (ij < self.n).all(1)
        if not ok.any():
            return
        # one vote per cell and class per frame
        rows = np.unique(np.c_[ij[ok][:, ::-1], votes[ok]], axis=0)
        cells = np.unique(rows[:, :2], axis=0)
        self.v[cells[:, 0], cells[:, 1]] *= self.keep
        self.v[rows[:, 0], rows[:, 1], rows[:, 2]] += 1

    def sample(self, shape, res, origin, radius=0.02):
        """Votes summed within `radius`, at each cell of a map grid."""
        k = 2 * int(round(radius / self.res)) + 1
        out = np.zeros(shape + (self.v.shape[2],), np.float32)
        r = np.floor((origin[1] + (np.arange(shape[0]) + .5) * res - self.o) / self.res).astype(int)
        c = np.floor((origin[0] + (np.arange(shape[1]) + .5) * res - self.o) / self.res).astype(int)
        ro, co = (r >= 0) & (r < self.n), (c >= 0) & (c < self.n)
        if ro.any() and co.any():
            for i in range(self.v.shape[2]):
                s = cv2.boxFilter(self.v[:, :, i], -1, (k, k), normalize=False)
                out[np.ix_(ro, co, [i])] = s[np.ix_(r[ro], c[co])][:, :, None]
        return out


def border_mask(grid, res, seed_cell, leak=0.08, near=0.12, occ_min=65):
    """(border, outside, off_hull) cells. Inside = free space connected to the robot's cell after
    closing leaks in the walls; border components hug the hull of that region."""
    occ = (grid >= occ_min).astype(np.uint8)
    k = max(1, int(round(leak / res / 2)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    blocked = cv2.dilate(occ, ker)
    free = ((grid >= 0) & (grid < 25) & (blocked == 0)).astype(np.uint8)
    _, lab = cv2.connectedComponents(free, connectivity=4)
    ys, xs = np.nonzero(free)
    if not len(ys):
        return tuple(np.zeros_like(occ, bool) for _ in range(3))
    i = np.argmin((ys - seed_cell[0]) ** 2 + (xs - seed_cell[1]) ** 2)
    region = (lab == lab[ys[i], xs[i]]).astype(np.uint8)
    rim = cv2.dilate(region, np.ones((2 * k + 3,) * 2, np.uint8))
    hull = cv2.convexHull(np.argwhere(rim)[:, ::-1].astype(np.int32))
    inside = np.zeros_like(occ)
    cv2.fillConvexPoly(inside, hull, 1)
    din = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * res
    dout = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5) * res if (inside == 0).any() \
        else np.zeros_like(din)
    close = (din <= near) & (dout <= near)
    ext = 0.6 * min(np.ptp(hull[:, 0, 0]), np.ptp(hull[:, 0, 1]))
    joined = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    nc, cl, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    n_occ = np.bincount(cl[occ > 0], minlength=nc)
    n_close = np.bincount(cl[(occ > 0) & close], minlength=nc)
    is_b = (n_close > 0.6 * n_occ) | (np.maximum(st[:, 2], st[:, 3]) > ext)
    is_b[0] = False
    return is_b[cl] & (occ > 0), (dout > near) & (occ > 0), ~close & (occ > 0)


def solid_bodies(grid, res, seed_cell, occ_min=65, min_radius=0.03, area=(0.004, 0.10),
                 skin=0.03):
    """Integer mask: occupied cells of closed solid shapes (a house), numbered from 1.

    A solid shape has an interior the lidar never reaches; a thin wall does not. A shape
    not yet seen from all sides has an open shadow instead and is not reported.
    """
    occ = grid >= occ_min
    blocked = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8))
    open_ = ((grid >= 0) & (grid < 25) & (blocked == 0)).astype(np.uint8)
    _, lab = cv2.connectedComponents(open_, connectivity=4)
    ys, xs = np.nonzero(open_)
    body = np.zeros(grid.shape, np.int32)
    if not len(ys):
        return body
    i = np.argmin((ys - seed_cell[0]) ** 2 + (xs - seed_cell[1]) ** 2)
    floor = cv2.dilate((lab == lab[ys[i], xs[i]]).astype(np.uint8), np.ones((3, 3), np.uint8))
    hollow = ((floor == 0) & ~occ).astype(np.uint8)
    # drifted scans speckle the interior; bridge 1-2 cell specks (real walls are thicker)
    hollow = cv2.morphologyEx(hollow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, pl, st, _ = cv2.connectedComponentsWithStats(hollow, connectivity=4)
    best = np.full(grid.shape, np.inf, np.float32)
    k = 0
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if not area[0] <= a * res * res <= area[1] or x == 0 or y == 0 \
                or x + w == grid.shape[1] or y + h == grid.shape[0]:
            continue
        pocket = pl == j
        if cv2.distanceTransform(pocket.astype(np.uint8), cv2.DIST_L2, 5).max() * res < min_radius:
            continue
        d = cv2.distanceTransform((~pocket).astype(np.uint8), cv2.DIST_L2, 5) * res
        k += 1
        m = occ & (d <= skin + res / 2) & (d < best)
        body[m], best[m] = k, d[m]
    return body


def classify(grid, res, origin, votes, seed_cell, min_votes=4.0, share=0.5, fill=0.05,
             occ_min=65, not_weight=0.4, max_size=0.40):
    """Label array for an OccupancyGrid-style int8 array (row 0 = origin y)."""
    occ = grid >= occ_min
    out = np.where(occ, UNKNOWN, NONE).astype(np.int8)
    s = votes.sample(grid.shape, res, origin)
    total = s.sum(2)
    best = s[:, :, 1:].argmax(2)
    seen = occ & (total >= min_votes)
    # a missed detection votes "not a house" too, so those votes count less
    house = seen & (s[:, :, 1:].max(2) >= min_votes / 2) & (
        s[:, :, 1:].max(2) > share * (s[:, :, 1:].sum(2) + not_weight * s[:, :, 0]))
    border, outside, off_hull = border_mask(grid, res, seed_cell, occ_min=occ_min)
    # border cells off the hull that the camera has not confirmed may be an attached object
    out[border & ~(off_hull & (s[:, :, 0] < min_votes))] = BORDER
    out[seen & ~border & ~outside & ~house] = OBSTACLE
    # Camera votes alone decide the color of interior objects (2026-12-08: nothing colored
    # in the arena is anything but a house). Until then a color needed a closed lidar outline
    # (or a compact 2-D blob), so a house seen from one face stayed an obstacle for up to ~65 s,
    # until the robot drove around it. The arena walls (border) and outside cells never get color.
    out[house & ~outside & ~border] = HOUSE0 + best[house & ~outside & ~border]
    # A closed outline still fills in: the majority color spreads over the whole solid shape.
    body = solid_bodies(grid, res, seed_cell, occ_min)
    for j in range(1, body.max() + 1):
        m = (body == j) & ~border & ~outside
        hit = out[m & (out >= OBSTACLE)]
        if len(hit) < 6:
            continue
        vals, cnt = np.unique(hit, return_counts=True)
        if cnt.max() >= 0.6 * len(hit):
            out[m] = vals[cnt.argmax()]
    # unseen cells of an interior object take the label of its nearest seen cell; map
    # doubling and wall thickness leave such cells right beside seen ones
    todo = (out == UNKNOWN) & ~outside
    # corners of a house that touches the border: part of the border blob, but off the hull
    todo |= off_hull & border & (out < OBSTACLE)
    known = (out >= HOUSE0) | ((out == OBSTACLE) & ~border)
    if todo.any() and known.any():
        dist, idx = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(idx.max() + 1, np.int8)
        lut[idx[known]] = out[known]
        sel = todo & (dist * res <= fill)
        new = lut[idx]
        sel &= (~border | (new >= HOUSE0)) & ((new < HOUSE0) | (body > 0))
        out[sel] = new[sel]
    return out


def house_list(labels, res, origin, min_cells=8, join=0.06):
    """One dict per house blob: color, center (bbox middle, m), size, cells."""
    res_list = []
    k = 2 * int(round(join / res / 2)) + 1
    for i, color in enumerate(COLORS):
        m = (labels == HOUSE0 + i).astype(np.uint8)
        n, cl = cv2.connectedComponents(cv2.dilate(m, np.ones((k, k), np.uint8)))
        for j in range(1, n):
            yx = np.argwhere((cl == j) & (m > 0))
            if len(yx) < min_cells:
                continue
            lo, hi = yx.min(0), yx.max(0) + 1
            ctr = (lo + hi) / 2 * res
            res_list.append(dict(color=color, x=origin[0] + ctr[1], y=origin[1] + ctr[0],
                                 w=(hi[1] - lo[1]) * res, h=(hi[0] - lo[0]) * res, cells=len(yx)))
    return sorted(res_list, key=lambda h: -h['cells'])
