"""Arena v2 model (2026-11-17 layout): geometry, random scenes, camera render, LDS-02 scan.

World frame: x, y on the floor (m), z up; the arena is the square [0, 1.83] x [0, 1.83].
Robot pose (x, y, yaw): base_link (wheel axle center), yaw CCW from +x.

  * Border: cardboard walls 30 cm tall around the square (thin boxes just outside it).
  * Houses: 4 triangular prisms (equilateral, 15 cm faces, 30 cm tall): red, green, blue,
    purple. Each scene picks one of a few shade variants per color (real paper unknown).
  * Obstacles: 2-4 straight cardboard wall pieces (30-60 cm long, 30 cm tall); about half
    are put between a house and the middle of the arena so they hide it from some poses.
  * Room outside: benches with boxes on them, chairs, standing people, bags on the floor,
    often in house colors (red bag, blue jeans, ...). The 30 cm wall hides the low ones.
  * Camera (Logitech C210 model): 640x480, mounted 12 cm ahead of the axle, 4 cm right,
    about 10.5 cm up; height, tilt, yaw error and field of view vary per scene.
  * LiDAR (LDS-02, raw /scan convention): 270 points, 0.02327 rad steps, angle 0 points
    BACKWARD, plane 25 cm up, mounted 3.2 cm behind the axle; NaN = no return.

All shapes are convex prisms with a z range, so one ray-prism routine renders everything.
Pure numpy + OpenCV.
"""
import math

import cv2
import numpy as np

W, H = 640, 480
ARENA = 1.83
WALL_H, WALL_T = 0.30, 0.008
HOUSE_SIDE, HOUSE_H = 0.15, 0.30
CAM_X, CAM_Y = 0.12, -0.04          # camera lens in base_link (nominal)
CAM_Z_NOM, HFOV_NOM = 0.105, 50.0
LIDAR_X, LIDAR_Z = -0.032, 0.25
LIDAR_N, LIDAR_INC = 270, 2 * math.pi / 270
LIDAR_MIN, LIDAR_MAX = 0.16, 8.0
ROBOT_R = 0.105                     # TurtleBot3 Burger footprint radius (about)
ROOM = (-2.6, 4.4, -2.2, 4.6, 2.7)  # room walls x0 x1 y0 y1, ceiling height
HOME = (0.25, 0.25)
COLORS = ('red', 'green', 'blue', 'purple')

# Reflectance (sRGB-ish 0-255) variants: paint/paper colors are not known yet
HOUSE_RGB = {
    'red': [(190, 38, 40), (168, 28, 46), (206, 58, 44)],
    'green': [(40, 140, 70), (62, 152, 58), (30, 118, 86)],
    'blue': [(35, 72, 170), (24, 58, 140), (52, 96, 192)],
    'purple': [(104, 50, 146), (88, 56, 162), (132, 44, 128)],
}
CARDBOARD = [(190, 150, 105), (174, 134, 92), (202, 166, 122)]
NEUTRAL = {'black': (34, 34, 37), 'gray': (140, 140, 138), 'white': (222, 222, 216),
           'wood': (150, 110, 72), 'denim': (52, 70, 110), 'skin': (196, 150, 122)}
FLOORS = {'gray_tile': (128, 128, 124), 'beige': (176, 166, 146), 'dark': (74, 76, 78)}


# ---- geometry helpers ---------------------------------------------------------------

def rect(cx, cy, length, width, yaw):
    """CCW corners of a length x width rectangle centered at (cx, cy), long side along yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2, width / 2
    pts = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    return np.array([(cx + c * x - s * y, cy + s * x + c * y) for x, y in pts])


def triangle(cx, cy, side, yaw):
    r = side / math.sqrt(3)
    return np.array([(cx + r * math.cos(yaw + k * 2 * math.pi / 3),
                      cy + r * math.sin(yaw + k * 2 * math.pi / 3)) for k in range(3)])


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab))), a + t * ab


def inside(p, poly):
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0:
            return False
    return True


def poly_dist(p, poly):
    """Distance from p to the polygon (0 inside) and the nearest boundary point."""
    p = np.asarray(p, float)
    best, q = 1e9, None
    for i in range(len(poly)):
        d, pt = seg_dist(p, poly[i], poly[(i + 1) % len(poly)])
        if d < best:
            best, q = d, pt
    return (0.0 if inside(p, poly) else best), q


def edge_normals(poly):
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        nrm = np.array([e[1], -e[0]]) / max(np.linalg.norm(e), 1e-12)   # outward (CCW poly)
        out.append(nrm)
    return np.array(out)


def ray_prism(o, d, poly, z0, z1):
    """Ray o + t d vs convex prism. Returns (t, face) arrays; t = inf on a miss.
    face = edge index, -1 top, -2 bottom."""
    n_rays = d.shape[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        if d.shape[1] == 3:
            ta = (z0 - o[2]) / d[:, 2]
            tb = (z1 - o[2]) / d[:, 2]
            tin = np.minimum(ta, tb)
            tout = np.maximum(ta, tb)
            face = np.where(ta < tb, -2, -1).astype(np.int8)
            flat = d[:, 2] == 0
            if np.any(flat):
                ok = z0 <= o[2] <= z1
                tin[flat] = -np.inf if ok else np.inf
                tout[flat] = np.inf if ok else -np.inf
        else:
            tin = np.full(n_rays, -np.inf, np.float32)
            tout = np.full(n_rays, np.inf, np.float32)
            face = np.full(n_rays, -1, np.int8)
        for i, nrm in enumerate(edge_normals(poly)):
            a = poly[i]
            num = nrm[0] * (a[0] - o[0]) + nrm[1] * (a[1] - o[1])
            den = nrm[0] * d[:, 0] + nrm[1] * d[:, 1]
            t = num / den
            upd = (den < 0) & (t > tin)
            tin = np.where(upd, t, tin)
            face = np.where(upd, np.int8(i), face)
            tout = np.where(den > 0, np.minimum(tout, t), tout)
            if num < 0:
                tout = np.where(den == 0, -np.inf, tout)
    hit = (tin <= tout) & (tin > 1e-4)
    return np.where(hit, tin, np.inf), face


# ---- scenes -------------------------------------------------------------------------

def _obj(objs, kind, color, rgb, poly, z0, z1, tex='plain', **kw):
    objs.append(dict(id=len(objs) + 1, kind=kind, color=color, rgb=tuple(float(v) for v in rgb),
                     poly=np.asarray(poly, float), z0=float(z0), z1=float(z1), tex=tex, **kw))


def make_scene(rng, n_obstacles=None):
    """Random arena layout + room. Returns (objects, scene-level conditions)."""
    objs = []
    card = CARDBOARD[rng.integers(len(CARDBOARD))]
    A, T = ARENA, WALL_T
    for cx, cy, ln, yaw in ((A / 2, -T / 2, A + 2 * T, 0), (A / 2, A + T / 2, A + 2 * T, 0),
                            (-T / 2, A / 2, A, math.pi / 2), (A + T / 2, A / 2, A, math.pi / 2)):
        _obj(objs, 'wall', 'cardboard', card, rect(cx, cy, ln, T, yaw), 0, WALL_H, 'cardboard')

    variants = {c: int(rng.integers(len(HOUSE_RGB[c]))) for c in COLORS}
    houses = []
    for c in COLORS:
        for _ in range(500):
            x, y = rng.uniform(0.22, A - 0.22, 2)
            if math.hypot(x - HOME[0], y - HOME[1]) < 0.5:
                continue
            if all(math.hypot(x - hx, y - hy) > 0.45 for hx, hy in houses):
                break
        houses.append((x, y))
        _obj(objs, 'house', c, HOUSE_RGB[c][variants[c]],
             triangle(x, y, HOUSE_SIDE, rng.uniform(0, 2 * math.pi)), 0, HOUSE_H, 'paper',
             variant=variants[c])

    n_obs = int(rng.integers(2, 5)) if n_obstacles is None else n_obstacles
    for k in range(n_obs):
        for _ in range(500):
            ln = rng.uniform(0.3, 0.6)
            if k % 2 == 0:            # hide a house: across the line house -> arena middle
                hx, hy = houses[rng.integers(len(houses))]
                mx, my = rng.uniform(0.5, A - 0.5, 2)
                f = rng.uniform(0.25, 0.45)
                cx, cy = hx + f * (mx - hx), hy + f * (my - hy)
                yaw = math.atan2(my - hy, mx - hx) + math.pi / 2 + rng.normal(0, 0.3)
            else:
                cx, cy = rng.uniform(0.25, A - 0.25, 2)
                yaw = rng.uniform(0, math.pi)
            poly = rect(cx, cy, ln, 0.01, yaw)
            if not all(0.05 < v < A - 0.05 for v in poly.ravel()):
                continue
            if math.hypot(cx - HOME[0], cy - HOME[1]) < 0.45:
                continue
            ok = all(min(poly_dist(p, o['poly'])[0] for p in poly) > 0.18 and
                     poly_dist(o['poly'].mean(0), poly)[0] > 0.18
                     for o in objs if o['kind'] in ('house', 'obstacle'))
            if ok:
                _obj(objs, 'obstacle', 'cardboard', card, poly, 0, WALL_H, 'cardboard')
                break

    # the room outside the arena
    house_cols = list(COLORS) + ['yellow', 'orange']
    rgb_any = dict({c: HOUSE_RGB[c][0] for c in COLORS}, yellow=(225, 190, 50), orange=(225, 120, 40))

    def outside_xy(d0, d1):
        for _ in range(100):
            x, y = rng.uniform(ROOM[0] + 0.4, ROOM[1] - 0.4), rng.uniform(ROOM[2] + 0.4, ROOM[3] - 0.4)
            dx = max(-x, x - A, 0)
            dy = max(-y, y - A, 0)
            if d0 <= math.hypot(dx, dy) <= d1:
                return x, y
        return A + d0 + 0.2, A / 2

    for _ in range(rng.integers(1, 3)):          # lab bench with things on it
        x, y = outside_xy(0.8, 2.2)
        yaw = rng.choice([0, math.pi / 2])
        top = rng.uniform(0.72, 0.9)
        _obj(objs, 'clutter', 'wood', NEUTRAL['wood'], rect(x, y, 1.6, 0.7, yaw), top - 0.04, top)
        for lx in (-0.7, 0.7):
            lp = rect(x + lx * math.cos(yaw), y + lx * math.sin(yaw), 0.05, 0.6, yaw)
            _obj(objs, 'clutter', 'gray', NEUTRAL['gray'], lp, 0, top - 0.04)
        for _ in range(rng.integers(1, 4)):
            c = house_cols[rng.integers(len(house_cols))] if rng.random() < 0.7 else 'white'
            bx = x + rng.uniform(-0.6, 0.6) * math.cos(yaw)
            by = y + rng.uniform(-0.6, 0.6) * math.sin(yaw)
            _obj(objs, 'clutter', c, rgb_any.get(c, NEUTRAL.get(c, (200, 200, 200))),
                 rect(bx, by, rng.uniform(0.1, 0.3), rng.uniform(0.1, 0.25), rng.uniform(0, 3)),
                 top, top + rng.uniform(0.08, 0.3))
    for _ in range(rng.integers(0, 3)):          # standing person: jeans + shirt
        x, y = outside_xy(0.3, 1.8)
        yaw = rng.uniform(0, math.pi)
        pants = 'denim' if rng.random() < 0.6 else 'black'
        _obj(objs, 'clutter', pants, NEUTRAL[pants], rect(x, y, 0.34, 0.2, yaw), 0, 0.85)
        shirt = house_cols[rng.integers(len(house_cols))] if rng.random() < 0.6 else 'gray'
        _obj(objs, 'clutter', shirt, rgb_any.get(shirt, NEUTRAL.get(shirt)),
             rect(x, y, 0.42, 0.24, yaw), 0.85, 1.5)
        _obj(objs, 'clutter', 'skin', NEUTRAL['skin'], rect(x, y, 0.16, 0.18, yaw), 1.5, 1.72)
    for _ in range(rng.integers(0, 3)):          # chair
        x, y = outside_xy(0.3, 2.0)
        c = 'black' if rng.random() < 0.6 else house_cols[rng.integers(len(house_cols))]
        rgb = NEUTRAL.get(c) or rgb_any[c]
        yaw = rng.uniform(0, math.pi)
        _obj(objs, 'clutter', c, rgb, rect(x, y, 0.45, 0.45, yaw), 0.42, 0.48)
        _obj(objs, 'clutter', c, rgb, rect(x + 0.2 * math.cos(yaw), y + 0.2 * math.sin(yaw), 0.05, 0.45, yaw), 0.48, 0.9)
        _obj(objs, 'clutter', 'gray', NEUTRAL['gray'], rect(x, y, 0.06, 0.06, 0), 0, 0.42)
    for _ in range(rng.integers(1, 4)):          # bags and boxes on the floor
        x, y = outside_xy(0.05, 1.5)
        c = house_cols[rng.integers(len(house_cols))]
        _obj(objs, 'clutter', c, rgb_any[c], rect(x, y, rng.uniform(0.2, 0.45), rng.uniform(0.15, 0.35),
                                                    rng.uniform(0, 3)), 0, rng.uniform(0.2, 0.55))

    tilt = float(rng.uniform(-1, 1) if rng.random() < 0.6 else rng.uniform(-3, 8))
    cond = dict(
        light_az=float(rng.uniform(0, 2 * math.pi)), light_el=float(rng.uniform(math.radians(45), math.radians(80))),
        ambient=float(rng.uniform(0.45, 0.65)), diffuse=float(rng.uniform(0.35, 0.55)),
        illum_K=float(rng.uniform(2800, 7000)), wb_k=float(rng.uniform(0.4, 1.0)),
        exposure=float(math.exp(rng.uniform(math.log(0.75), math.log(1.6)))),
        blue_resp=float(rng.uniform(0.5, 0.95)), sat=float(rng.uniform(0.8, 1.25)),
        noise=float(rng.uniform(2, 7)), blur=float(rng.uniform(0.5, 1.3)),
        cam_z=float(rng.uniform(0.095, 0.12)), tilt_deg=tilt,
        cam_yaw_deg=float(rng.uniform(-2, 2)),
        hfov_deg=float(HFOV_NOM if rng.random() < 0.6 else rng.uniform(45, 58)),
        floor=list(FLOORS)[rng.integers(len(FLOORS))],
        variants=variants, cardboard=[float(v) for v in card])
    return objs, cond


# ---- robot poses ----------------------------------------------------------------------

def pose_ok(objs, x, y, margin=0.01, yaw=None):
    """Robot body (and, with yaw, the camera that sticks out in front) clear of everything."""
    if not (ROBOT_R + margin < x < ARENA - ROBOT_R - margin and
            ROBOT_R + margin < y < ARENA - ROBOT_R - margin):
        return False
    pts = [((x, y), ROBOT_R + margin)]
    if yaw is not None:
        c, s = math.cos(yaw), math.sin(yaw)
        cam = (x + c * CAM_X - s * CAM_Y, y + s * CAM_X + c * CAM_Y)
        pts.append((cam, 0.025))
        pts.append(((x + c * CAM_X / 2, y + s * CAM_X / 2), 0.03))
        if not (0.02 < cam[0] < ARENA - 0.02 and 0.02 < cam[1] < ARENA - 0.02):
            return False
    return all(poly_dist(p, o['poly'])[0] > r for p, r in pts
               for o in objs if o['kind'] in ('house', 'obstacle'))


def segment_clear(objs, a, b, skip_id):
    """No house or obstacle (other than skip_id) crosses the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a)[None]
    ln = float(np.linalg.norm(b - a))
    for o in objs:
        if o['kind'] not in ('house', 'obstacle') or o['id'] == skip_id:
            continue
        t, _ = ray_prism(a, d / ln, o['poly'], -1, 1)
        if t[0] < ln:
            return False
    return True


def cam_world(pose, cond):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * CAM_X - s * CAM_Y, y + s * CAM_X + c * CAM_Y, cond['cam_z']])


APPROACH_D = (2.0, 1.6, 1.3, 1.0, 0.8, 0.6, 0.45, 0.35, 0.25, 0.18, 0.12, 0.10)


def approach_poses(objs, rng, house):
    """Poses driving at one house face (or corner) from about 2 m down to a 10 cm stop.
    Distance = camera lens to the house surface along the approach line."""
    poly = house['poly']
    best = []
    want_corner = rng.random() < 0.3
    for _ in range(12):               # try several lines, keep the one with most valid poses
        i = int(rng.integers(3))
        if not want_corner:           # face-on: aim at a face midpoint along its normal
            tgt = (poly[i] + poly[(i + 1) % 3]) / 2
            nrm = edge_normals(poly)[i]
            kind = 'face'
        else:                         # corner first
            tgt = poly[i]
            nrm = (poly[i] - poly.mean(0)) / np.linalg.norm(poly[i] - poly.mean(0))
            kind = 'corner'
        ang = math.atan2(nrm[1], nrm[0]) + rng.normal(0, 0.15)
        u = np.array([math.cos(ang), math.sin(ang)])
        # the last metre of the drive must be free (the robot has driven around obstacles)
        if not segment_clear(objs, tgt + u * 0.02, tgt + u * min(1.0, 0.9), house['id']):
            continue
        out = []
        lat = rng.normal(0, 0.03)
        for dist in APPROACH_D:
            # camera lens at tgt + u * dist (+ small sideways error); robot faces -u
            yaw = math.atan2(-u[1], -u[0]) + rng.normal(0, math.radians(4))
            cam = tgt + u * dist + np.array([-u[1], u[0]]) * lat
            c, s = math.cos(yaw), math.sin(yaw)
            x = cam[0] - (c * CAM_X - s * CAM_Y)
            y = cam[1] - (s * CAM_X + c * CAM_Y)
            if pose_ok(objs, x, y, margin=0.0, yaw=yaw if dist > 0.3 else None):
                out.append(((x, y, yaw), dict(seq='approach', approach=kind, target=house['id'],
                                              target_dist=dist)))
        if len(out) > len(best):
            best = out
    return best


def random_poses(objs, rng, n, look_at_house=0.5):
    houses = [o for o in objs if o['kind'] == 'house']
    out = []
    for _ in range(n * 50):
        if len(out) >= n:
            break
        x, y = rng.uniform(ROBOT_R + 0.02, ARENA - ROBOT_R - 0.02, 2)
        if rng.random() < look_at_house:
            h = houses[rng.integers(len(houses))]
            cx, cy = h['poly'].mean(0)
            yaw = math.atan2(cy - y, cx - x) + rng.normal(0, math.radians(12))
            pose, info = (x, y, yaw), dict(seq='look', target=h['id'])
        else:
            pose, info = (x, y, rng.uniform(-math.pi, math.pi)), dict(seq='patrol')
        if pose_ok(objs, x, y, yaw=pose[2]):
            out.append((pose, info))
    return out


# ---- camera render --------------------------------------------------------------------

def camera_rays(pose, cond):
    """World ray directions (H*W, 3) for the camera at this robot pose."""
    hfov = math.radians(cond['hfov_deg'])
    f = (W / 2) / math.tan(hfov / 2)
    u, v = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
    yaw = pose[2] + math.radians(cond['cam_yaw_deg'])
    tilt = math.radians(cond['tilt_deg'])
    fwd = np.array([math.cos(yaw) * math.cos(tilt), math.sin(yaw) * math.cos(tilt), -math.sin(tilt)])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    up = np.cross(right, fwd)
    d = (fwd[None, None] + ((u - W / 2) / f)[..., None] * right[None, None]
         - ((v - H / 2) / f)[..., None] * up[None, None]).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d.astype(np.float32)


def _floor_rgb(px, py, cond, rng):
    base = np.array(FLOORS[cond['floor']], np.float32)
    tex = 1 + 0.03 * np.sin(px * 41.0) * np.sin(py * 37.0) + rng.normal(0, 0.015, px.shape).astype(np.float32)
    rgb = base[None] * tex[:, None]
    if cond['floor'] == 'gray_tile':
        grout = (np.abs(((px + 10) % 0.3) - 0.15) > 0.146) | (np.abs(((py + 10) % 0.3) - 0.15) > 0.146)
        rgb[grout] *= 0.8
    return rgb


def render(objs, pose, cond, rng):
    """Radiance image (H, W, 3 float32, 0-255 under white light) and label image (uint8)."""
    o = cam_world(pose, cond)
    d = camera_rays(pose, cond)
    n = d.shape[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t_floor = np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)
        t_ceil = np.where(d[:, 2] > 0, (ROOM[4] - o[2]) / d[:, 2], np.inf)
        t_wall = np.minimum.reduce([
            np.where(d[:, 0] < 0, (ROOM[0] - o[0]) / d[:, 0], np.inf),
            np.where(d[:, 0] > 0, (ROOM[1] - o[0]) / d[:, 0], np.inf),
            np.where(d[:, 1] < 0, (ROOM[2] - o[1]) / d[:, 1], np.inf),
            np.where(d[:, 1] > 0, (ROOM[3] - o[1]) / d[:, 1], np.inf)])
    best = np.minimum.reduce([t_floor, t_ceil, t_wall]).astype(np.float32)
    surf = np.where(best == t_floor, 0, np.where(best == t_wall, 1, 2))
    label = np.zeros(n, np.uint8)
    normal = np.zeros((n, 3), np.float32)
    alone = {}
    for ob in objs:
        t, face = ray_prism(o, d, ob['poly'], ob['z0'], ob['z1'])
        hit = t < np.inf
        if ob['kind'] == 'house':
            alone[ob['id']] = int(hit.sum())
        m = t < best
        if not m.any():
            continue
        best = np.where(m, t, best)
        label[m] = ob['id']
        table = np.concatenate([np.c_[edge_normals(ob['poly']), np.zeros(len(ob['poly']))],
                                [[0, 0, -1], [0, 0, 1]]]).astype(np.float32)
        normal[m] = table[face[m].astype(np.int64)]
    hitp = o[None] + best[:, None] * d
    L = np.array([math.cos(cond['light_az']) * math.cos(cond['light_el']),
                  math.sin(cond['light_az']) * math.cos(cond['light_el']), math.sin(cond['light_el'])],
                 np.float32)
    img = np.zeros((n, 3), np.float32)
    # room
    fl = surf == 0
    img[fl] = _floor_rgb(hitp[fl, 0], hitp[fl, 1], cond, rng) * (cond['ambient'] + cond['diffuse'] * L[2])
    wl = surf == 1
    img[wl] = np.array([206, 202, 190], np.float32) * (0.75 + 0.1 * np.clip(hitp[wl, 2] / 2.7, 0, 1))[:, None]
    img[wl & (hitp[:, 2] < 0.1)] = (70, 66, 60)
    cl = surf == 2
    panel = (np.abs(((hitp[cl, 0] + 10) % 1.2) - 0.6) < 0.3) & (np.abs(((hitp[cl, 1] + 10) % 2.4) - 1.2) < 0.3)
    img[cl] = np.where(panel[:, None], 255.0, 200.0)
    # soft contact shadows on the floor near arena objects
    if fl.any():
        sh = np.ones(int(fl.sum()), np.float32)
        fx, fy = hitp[fl, 0], hitp[fl, 1]
        for ob in objs:
            if ob['z0'] > 0.01:
                continue
            c = ob['poly'].mean(0)
            r = np.max(np.linalg.norm(ob['poly'] - c, axis=1))
            dist = np.hypot(fx - c[0], fy - c[1]) - r * 0.8
            sh *= 1 - 0.35 * np.exp(-np.clip(dist, 0, None) / 0.04)
        img[fl] *= sh[:, None]
    # objects
    obj_m = label > 0
    if obj_m.any():
        ids = label[obj_m]
        rgb_tab = np.zeros((256, 3), np.float32)
        card = np.zeros(256, bool)
        for ob in objs:
            rgb_tab[ob['id']] = ob['rgb']
            card[ob['id']] = ob['tex'] == 'cardboard'
        nrm = normal[obj_m]
        shade = cond['ambient'] + cond['diffuse'] * np.clip(nrm @ L, 0, 1)
        # vertical faces also get light bounced off the floor and walls
        shade += 0.08 * (1 - np.abs(nrm[:, 2]))
        col = rgb_tab[ids] * shade[:, None]
        p = hitp[obj_m]
        s_coord = p[:, 0] * 0.7 + p[:, 1] * 0.7
        is_card = card[ids]
        tex = 1 + rng.normal(0, 0.02, len(ids)).astype(np.float32)
        tex[is_card] += 0.035 * np.sin(s_coord[is_card] * 60) * np.sin(p[is_card, 2] * 23)
        tape = is_card & (np.abs(p[:, 2] - 0.27) < 0.022) & (np.sin(s_coord * 3.1) > 0.3)
        col[tape] *= np.array([0.85, 0.75, 0.6], np.float32)
        col *= tex[:, None]
        img[obj_m] = col
    return img.reshape(H, W, 3), label.reshape(H, W), alone


def kelvin_rgb(k):
    """Approximate color of a light source (RGB multipliers, green = 1)."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.1 if t <= 66 else 288.1 * (t - 60) ** -0.0755
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5 * math.log(t - 10) - 305.0)
    v = np.array([r, g, b]) / max(g, 1e-6)
    return v / v[1]


def camera(img, cond, rng, jpeg_quality=70):
    """Light color, imperfect auto white balance, exposure, the C210's dark blue, noise, JPEG."""
    tint = kelvin_rgb(cond['illum_K']) / kelvin_rgb(5500)
    wb = tint ** (-cond['wb_k'])
    x = img * (tint * wb)[None, None].astype(np.float32)
    x *= cond['exposure'] * rng.uniform(0.95, 1.05)
    x[..., 2] *= cond['blue_resp']
    lum = x.mean(-1, keepdims=True)
    x = lum + cond['sat'] * (x - lum)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x *= (1 - 0.35 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2))[..., None]
    x = cv2.GaussianBlur(x, (0, 0), cond['blur'] * rng.uniform(0.9, 1.1))
    x += rng.normal(0, 1, x.shape).astype(np.float32) * (cond['noise'] * np.sqrt(np.clip(x, 1, 255) / 128))
    bgr = np.clip(x[..., ::-1], 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    return jpg


# ---- LiDAR ----------------------------------------------------------------------------

def lidar_scan(objs, pose, rng):
    """Raw LDS-02 /scan at this pose: (angle_min, ranges[270] float32, NaN = no return)."""
    x, y, yaw = pose
    angle_min = float(rng.uniform(0.002, 0.019))
    a = angle_min + np.arange(LIDAR_N) * LIDAR_INC
    world = yaw + a + math.pi                       # angle 0 points backward
    d = np.stack([np.cos(world), np.sin(world)], 1).astype(np.float32)
    o = np.array([x + math.cos(yaw) * LIDAR_X, y + math.sin(yaw) * LIDAR_X])
    best = np.full(LIDAR_N, np.inf, np.float32)
    owner = np.zeros(LIDAR_N, np.int32)
    cosinc = np.ones(LIDAR_N, np.float32)
    dark = np.zeros(LIDAR_N, bool)
    for ob in objs:
        if not (ob['z0'] <= LIDAR_Z <= ob['z1']):
            continue
        t, face = ray_prism(o, d, ob['poly'], -1, 1)
        m = t < best
        if m.any():
            best[m] = t[m]
            owner[m] = ob['id']
            nr = edge_normals(ob['poly'])[np.clip(face[m], 0, None)]
            cosinc[m] = np.abs((nr * d[m]).sum(1))
            dark[m] = np.mean(ob['rgb']) < 90
    with np.errstate(divide='ignore', invalid='ignore'):
        room = np.minimum.reduce([np.where(d[:, 0] < 0, (ROOM[0] - o[0]) / d[:, 0], np.inf),
                                  np.where(d[:, 0] > 0, (ROOM[1] - o[0]) / d[:, 0], np.inf),
                                  np.where(d[:, 1] < 0, (ROOM[2] - o[1]) / d[:, 1], np.inf),
                                  np.where(d[:, 1] > 0, (ROOM[3] - o[1]) / d[:, 1], np.inf)])
    room_hit = room < best
    best = np.where(room_hit, room, best)
    owner[room_hit] = 0
    sigma = np.maximum(0.008, 0.012 * best)
    r = best + rng.normal(0, 1, LIDAR_N).astype(np.float32) * sigma
    drop = rng.random(LIDAR_N) < 0.02
    drop |= (cosinc < 0.17) & (rng.random(LIDAR_N) < 0.7)      # grazing hits
    drop |= dark & (rng.random(LIDAR_N) < 0.1)                   # dark surfaces
    drop |= (r < LIDAR_MIN) | (r > LIDAR_MAX) | ~np.isfinite(r)
    r = np.where(drop, np.nan, r).astype(np.float32)
    return angle_min, r, owner


# ---- per-frame ground truth -------------------------------------------------------------

def to_base(pose, p):
    x, y, yaw = pose
    dx, dy = p[0] - x, p[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def object_truth(objs, pose, cond, label, alone):
    """Per arena object: pixels seen, share hidden, nearest point (base_link) and camera dist."""
    out = []
    counts = np.bincount(label.ravel(), minlength=256)
    cam = cam_world(pose, cond)[:2]
    for ob in objs:
        if ob['kind'] == 'clutter' and counts[ob['id']] == 0:
            continue
        rec = dict(id=ob['id'], kind=ob['kind'], color=ob['color'], px=int(counts[ob['id']]))
        if ob['kind'] in ('house', 'obstacle'):
            dist, q = poly_dist(pose[:2], ob['poly'])
            bx, by = to_base(pose, q)
            rec.update(range_m=round(math.hypot(bx, by), 4), bearing_rad=round(math.atan2(by, bx), 4),
                       cam_dist=round(poly_dist(cam, ob['poly'])[0], 4))
        if ob['kind'] == 'house':
            a = alone.get(ob['id'], 0)
            rec['px_alone'] = a
            rec['hidden'] = round(1 - counts[ob['id']] / a, 3) if a else 1.0
        out.append(rec)
    return out


def scene_json(objs):
    return [dict(id=o['id'], kind=o['kind'], color=o['color'], z0=o['z0'], z1=o['z1'],
                 poly=[[round(float(v), 4) for v in p] for p in o['poly']],
                 **({'variant': o['variant']} if 'variant' in o else {})) for o in objs]


def objs_from_json(items):
    return [dict(it, poly=np.array(it['poly'], float), rgb=(0, 0, 0), tex='plain') for it in items]
