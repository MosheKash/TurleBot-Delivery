"""Resample LDS-02 (ld08_driver) scans onto a fixed beam grid for slam_toolbox.

The LDS-02 driver publishes a different number of beams every revolution
(~247-249) with a jittering angle_min/angle_max. slam_toolbox (Karto) locks
the sensor geometry to the first scan and then rejects every later scan whose
size differs ("LaserRangeScan contains 248 range readings, expected 249"), so
no map is ever built. This node bins every beam into a fixed grid (keeping the
closest return per bin) and republishes on /scan_fixed.

Bin size matters for precision: snapping a beam to the nearest bin moves its
point sideways by up to half a bin. With 360 x 1 deg bins that is up to 1.7 cm
at 2 m / 3.5 cm at 4 m; with 1440 x 0.25 deg it is <= 0.45 cm at 2 m. Bins with
no beam are inf, which Karto ignores (>= range_max), so mostly-empty bins are fine.

Motion deskew (2026-12-01): ld08_driver stamps each scan when the revolution
ENDS (~1.5 ms before it is published) although its beams span the previous
scan_time (~0.11 s), and nothing compensated for the robot moving meanwhile.
While turning, every scan was therefore rotated by ~2.8 deg per rad/s (an
effective ~48 ms stamp error), in opposite directions for left and right turns
-> double walls in the map. Measured from a spin-in-place recording (fast
turns: -3.5 deg left vs +3.0 deg right uncorrected). The LDS-02 measures the
LAST array index first (clockwise sweep; the opposite order made things worse),
so beam i was measured at  stamp - i/(n-1) * scan_time.  Each beam
is moved into the sensor frame at the header stamp using /odom poses
(interpolated; extrapolated <= 0.1 s from the last two samples). With this,
left/right fast-turn scans agree within ~0.5 deg.

Params: in_topic (/scan), out_topic (/scan_fixed), beams (1440),
        range_min (0.12), range_max (8.0),
        deskew (true), odom_topic (/odom), lidar_x (-0.032: base_scan offset
        from base_footprint on the burger), reverse_order (true: last index
        measured first)
"""

import collections
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class ScanNormalizer(Node):
    def __init__(self):
        super().__init__('scan_normalizer')
        self.n = int(self.declare_parameter('beams', 1440).value)
        self.rmin = float(self.declare_parameter('range_min', 0.12).value)
        self.rmax = float(self.declare_parameter('range_max', 8.0).value)
        in_t = self.declare_parameter('in_topic', '/scan').value
        out_t = self.declare_parameter('out_topic', '/scan_fixed').value
        self.inc = 2.0 * math.pi / self.n
        self.deskew = bool(self.declare_parameter('deskew', True).value)
        self.lx = float(self.declare_parameter('lidar_x', -0.032).value)
        self.reverse = bool(self.declare_parameter('reverse_order', True).value)
        odom_t = self.declare_parameter('odom_topic', '/odom').value
        self.odom = collections.deque(maxlen=60)     # (t, x, y, unwrapped yaw), ~3 s
        self.last_raw_yaw = None
        self.warned = 0.0
        if self.deskew:
            self.create_subscription(Odometry, odom_t, self.on_odom, 50)
        self.pub = self.create_publisher(LaserScan, out_t, qos_profile_sensor_data)
        self.create_subscription(LaserScan, in_t, self.cb, qos_profile_sensor_data)

    def on_odom(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        q = m.pose.pose.orientation
        raw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.odom and t <= self.odom[-1][0]:
            return
        if self.last_raw_yaw is None:
            yaw = raw
        else:
            d = (raw - self.last_raw_yaw + math.pi) % (2 * math.pi) - math.pi
            yaw = self.odom[-1][3] + d
        self.last_raw_yaw = raw
        self.odom.append((t, m.pose.pose.position.x, m.pose.pose.position.y, yaw))

    def poses(self, t):
        """Odom (x, y, yaw) at times t, or None if /odom does not cover them."""
        if len(self.odom) < 2:
            return None
        o = np.asarray(self.odom)
        ot = o[:, 0]
        if t.min() < ot[0] or t.max() > ot[-1] + 0.1:
            return None
        out = [np.interp(t, ot, o[:, j]) for j in (1, 2, 3)]
        late = t > ot[-1]
        if late.any():                      # extrapolate from the last two samples
            dt = ot[-1] - ot[-2]
            for j, col in enumerate((1, 2, 3)):
                rate = (o[-1, col] - o[-2, col]) / dt if dt > 0 else 0.0
                out[j][late] = o[-1, col] + rate * (t[late] - ot[-1])
        return out

    def deskew_scan(self, m, r, ang):
        """Move every beam into the sensor frame at the header stamp."""
        n = r.size
        T = m.scan_time if m.scan_time > 0 else m.time_increment * n
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if T <= 0 or n < 2:
            return r, ang
        frac = np.arange(n) / (n - 1)
        age = frac * T if self.reverse else (1.0 - frac) * T
        P = self.poses(np.append(stamp - age, stamp))
        if P is None:
            now = self.get_clock().now().nanoseconds * 1e-9
            if now - self.warned > 5.0:
                self.warned = now
                self.get_logger().warn('no /odom covering the scan; publishing it without deskew')
            return r, ang
        x, y, th = P
        sx, sy = x + self.lx * np.cos(th), y + self.lx * np.sin(th)
        px = sx[:-1] + r * np.cos(th[:-1] + ang)
        py = sy[:-1] + r * np.sin(th[:-1] + ang)
        dx, dy = px - sx[-1], py - sy[-1]
        c, s = math.cos(th[-1]), math.sin(th[-1])
        u, v = c * dx + s * dy, -s * dx + c * dy
        return np.hypot(u, v).astype(np.float32), np.arctan2(v, u)

    def cb(self, m):
        r = np.asarray(m.ranges, dtype=np.float32)
        ang = m.angle_min + np.arange(r.size, dtype=np.float64) * m.angle_increment
        valid = np.isfinite(r) & (r >= self.rmin) & (r <= self.rmax)
        if self.deskew:
            rr = np.where(valid, r, 1.0).astype(np.float64)
            r2, ang2 = self.deskew_scan(m, rr, ang)
            r = np.where(valid, r2, r).astype(np.float32)
            ang = np.where(valid, ang2, ang)
        idx = np.rint(np.mod(ang, 2.0 * math.pi) / self.inc).astype(np.int64) % self.n
        out = np.full(self.n, np.inf, dtype=np.float32)
        np.minimum.at(out, idx[valid], r[valid])
        inten = np.zeros(self.n, dtype=np.float32)
        if len(m.intensities) == r.size:
            inten[idx[valid]] = np.asarray(m.intensities, dtype=np.float32)[valid]

        o = LaserScan()
        o.header = m.header
        o.angle_min = 0.0
        o.angle_max = (self.n - 1) * self.inc
        o.angle_increment = self.inc
        o.scan_time = m.scan_time
        # deskewed beams are all expressed at the header stamp
        o.time_increment = 0.0 if self.deskew else (m.scan_time / self.n if m.scan_time > 0 else 0.0)
        o.range_min = self.rmin
        o.range_max = self.rmax
        o.ranges = out.tolist()
        o.intensities = inten.tolist()
        self.pub.publish(o)


def main():
    rclpy.init()
    node = ScanNormalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
