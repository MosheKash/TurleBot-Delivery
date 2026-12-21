"""Path follower and safety checks. Everything in the robot base frame (x forward, metres)."""
import math
import numpy as np

MAX_LIN, MAX_ANG = 0.12, 0.8
LOOKAHEAD, GOAL_TOL, YAW_TOL = 0.14, 0.04, 0.06
TURN_IN_PLACE = 0.5
SLOW_RAD = 0.4
HALF_WIDTH = 0.115       # swept half width
FRONT = 0.125            # foremost point (camera lens) from the rotation centre
REAR = 0.11
STOP_GAP = 0.035          # kept ahead of FRONT, plus braking at speed
ROT_R = 0.125            # do not turn when a point is this close (radius of the camera tip)
STALE_S = 0.5
MIN_RETURNS = 40         # fewer valid beams than this counts as no scan
TILT_MAX = 0.20
STUCK_S, STUCK_M, STUCK_RAD = 3.0, 0.015, 0.06


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def hazards(now, t_scan, n_returns, t_odom, t_pose, tilt=0.0):
    """Reason to hold still, or None."""
    for name, t in (('scan', t_scan), ('odom', t_odom), ('pose', t_pose)):
        if t is None or now - t > STALE_S or t - now > 0.2:
            return 'stale ' + name
    if n_returns < MIN_RETURNS:
        return 'empty scan'
    if abs(tilt) > TILT_MAX:
        return 'tilted'
    return None


def ahead(pts, lin):
    """Free distance in the direction of travel before touching a point (m, inf if clear)."""
    if len(pts) == 0:
        return math.inf
    m = np.abs(pts[:, 1]) < HALF_WIDTH
    x = pts[m, 0] if lin >= 0 else -pts[m, 0]
    ext = FRONT if lin >= 0 else REAR
    x = x[x > 0.0]
    return float(x.min() - ext) if x.size else math.inf


def guard(lin, ang, pts):
    """Limit a command by the live scan. Returns (lin, ang, blocked)."""
    lin = max(-MAX_LIN, min(MAX_LIN, lin))
    ang = max(-MAX_ANG, min(MAX_ANG, ang))
    blocked = False
    if lin:
        d = ahead(pts, lin) - STOP_GAP
        if d <= 0:
            lin, blocked = 0.0, True
        else:
            lin = math.copysign(min(abs(lin), max(0.02, 0.8 * d)), lin)
    if ang and len(pts) and float(np.hypot(pts[:, 0], pts[:, 1]).min()) < ROT_R:
        ang, blocked = 0.0, True
    return lin, ang, blocked


class Follower:
    def __init__(self, path, final_yaw=None, goal_tol=GOAL_TOL, slow_yaw=None):
        self.path, self.yaw, self.tol, self.i = path, final_yaw, goal_tol, 0
        self.slow = slow_yaw             # max rate for the last SLOW_RAD of the final turn
        self.turning = False

    def step(self, pose):
        """(lin, ang, done)"""
        x, y, th = pose
        gx, gy = self.path[-1]
        if self.turning or math.hypot(gx - x, gy - y) < self.tol:
            if self.yaw is None:
                return 0.0, 0.0, True
            self.turning = True
            e = wrap(self.yaw - th)
            if abs(e) < YAW_TOL:
                return 0.0, 0.0, True
            w = max(0.15, min(MAX_ANG, 1.5 * abs(e)))
            if self.slow and abs(e) < SLOW_RAD:
                w = min(w, self.slow)
            return 0.0, math.copysign(w, e), False
        tx, ty = self._target(x, y)
        e = wrap(math.atan2(ty - y, tx - x) - th)
        if abs(e) > TURN_IN_PLACE:
            return 0.0, math.copysign(max(0.25, min(MAX_ANG, 1.6 * abs(e))), e), False
        d = math.hypot(gx - x, gy - y)
        lin = min(MAX_LIN, max(0.03 if self.tol <= GOAL_TOL else 0.08, 0.9 * d)) * max(0.25, 1 - abs(e) / TURN_IN_PLACE)
        return max(0.025, lin), max(-MAX_ANG, min(MAX_ANG, 1.8 * e)), False

    def _target(self, x, y):
        best = (1e9, self.i, 0.0)
        for i in range(self.i, min(self.i + 3, len(self.path) - 1)):
            ax, ay = self.path[i]
            bx, by = self.path[i + 1]
            L = (bx - ax) ** 2 + (by - ay) ** 2
            t = 0.0 if L == 0 else max(0, min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L))
            d = math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y)
            if d < best[0] - 1e-6:
                best = (d, i, t)
        _, i, t = best
        self.i, left = i, LOOKAHEAD
        while i < len(self.path) - 1:
            ax, ay = self.path[i]
            bx, by = self.path[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L * (1 - t) >= left:
                f = t + left / L
                return ax + f * (bx - ax), ay + f * (by - ay)
            left -= L * (1 - t)
            i, t = i + 1, 0.0
        return self.path[-1]
