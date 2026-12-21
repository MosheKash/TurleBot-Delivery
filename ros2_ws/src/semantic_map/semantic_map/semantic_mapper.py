"""Label the SLAM map from camera house boxes. Read-only: it never commands the robot.

In:  /map, TF, /scan_fixed, /vision/houses (pixel boxes only), /slam/map_reset (optional)
Out: /semantic_map (OccupancyGrid whose data are core.py labels, not occupancy),
     /semantic_map/houses (String, JSON), TCP `port` for operator/semantic_viewer.py
"""
import base64
import collections
import json
import math
import zlib

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from delivery_interfaces.msg import HouseDetectionArray
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

from semantic_map import core
from semantic_map.server import Server

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def secs(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return -c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]


class SemanticMapper(Node):
    def __init__(self):
        super().__init__('semantic_mapper')

        def p(name, default):
            return self.declare_parameter(name, default).value
        self.cam = core.Camera(p('image_width', 640), p('hfov_deg', 50.0), p('camera_x', 0.12),
                               p('camera_y', -0.04), p('camera_yaw_deg', 0.0))
        self.lag = p('camera_lag_s', 0.0)        # true capture time = stamp - lag
        self.max_turn = p('max_turn_rate', 0.2)
        self.max_dt = p('max_scan_dt', 0.12)
        self.min_votes = p('min_votes', 4.0)
        self.votes = core.VoteGrid(size=p('size_m', 8.0))
        self.scans, self.pending = collections.deque(maxlen=30), collections.deque(maxlen=10)
        self.map, self.known, self.dirty = None, 0, False
        self.stats = collections.Counter()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, LATCHED)
        self.create_subscription(LaserScan, '/scan_fixed', self.scans.append,
                                 qos_profile_sensor_data)
        self.create_subscription(HouseDetectionArray, '/vision/houses', self.on_houses, 10)
        self.create_subscription(Empty, '/slam/map_reset', lambda m: self.reset('signal'), 1)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/semantic_map', LATCHED)
        self.house_pub = self.create_publisher(String, '/semantic_map/houses', LATCHED)
        self.server = Server(p('port', 8766))
        self.create_timer(0.1, self.process)
        self.create_timer(p('publish_period', 1.0), self.publish)

    def reset(self, why):
        self.get_logger().info(f'labels cleared ({why})')
        self.votes.clear()
        self.pending.clear()
        self.map = None
        self.known = 0

    def on_map(self, m):
        known = int((np.asarray(m.data, np.int8) >= 0).sum())
        if known < 0.5 * self.known and self.known > 2000:
            self.reset('map shrank')             # fallback when no reset signal exists
        self.map, self.known, self.dirty = m, known, True

    def on_houses(self, m):
        self.pending.append((self.get_clock().now().nanoseconds * 1e-9, m))

    def pose(self, parent, child, t=None):
        when = Time() if t is None else Time(
            nanoseconds=int(t * 1e9), clock_type=self.get_clock().clock_type)
        tr = self.tf.lookup_transform(parent, child, when).transform
        q = tr.rotation
        return (tr.translation.x, tr.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def process(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        while self.pending:
            arrived, m = self.pending[0]
            t = secs(m.header.stamp) - self.lag
            # wait until odometry and scans reach past the frame time
            newest = secs(self.scans[-1].header.stamp) if self.scans else 0
            try:
                if newest < t and now - arrived < 0.5:
                    return
                self.use_frame(m, t)
            except TransformException:
                if now - arrived < 0.5:
                    return
                self.stats['no_tf'] += 1
            self.pending.popleft()

    def use_frame(self, m, t):
        if not self.scans or self.map is None:
            self.stats['no_scan_or_map'] += 1
            return
        scan = min(list(self.scans), key=lambda s: abs(secs(s.header.stamp) - t))
        ts = secs(scan.header.stamp)
        if abs(ts - t) > self.max_dt:
            self.stats['no_scan_or_map'] += 1
            return
        # odom supplies the motion at exact times; map->odom changes slowly, so use the latest
        cam_odom = self.pose('odom', 'base_link', t)
        before = self.pose('odom', 'base_link', t - 0.1)
        turn = math.remainder(cam_odom[2] - before[2], 2 * math.pi) / 0.1
        if abs(turn) > self.max_turn:
            self.stats['turning'] += 1
            return
        scan_odom = self.pose('odom', 'base_link', ts)
        lidar = self.pose('base_link', scan.header.frame_id)
        m2o = self.pose('map', 'odom')
        r = np.asarray(scan.ranges, np.float64)
        ok = np.isfinite(r) & (r >= scan.range_min) & (r <= scan.range_max)
        a = scan.angle_min + np.nonzero(ok)[0] * scan.angle_increment
        pts = np.c_[r[ok] * np.cos(a), r[ok] * np.sin(a)]
        odom_pts = core.transform(pts, compose(scan_odom, lidar))
        base = core.transform(odom_pts, inverse(cam_odom))
        boxes = core.drop_nested([(core.COLORS.index(h.color), h.x, h.y, h.width, h.height)
                                  for h in m.houses if h.color in core.COLORS])
        boxes = [(c, x, w) for c, x, y, w, h in boxes]
        self.votes.add(core.transform(odom_pts, m2o), core.vote_points(base, boxes, self.cam))
        self.stats['used'] += 1
        self.dirty = True

    def publish(self):
        if self.map is None or not self.dirty:
            return
        m, info = self.map, self.map.info
        try:
            robot = self.pose('map', 'base_link')
        except TransformException:
            return
        self.dirty = False
        g = np.asarray(m.data, np.int8).reshape(info.height, info.width)
        o = (info.origin.position.x, info.origin.position.y)
        seed = (int((robot[1] - o[1]) / info.resolution), int((robot[0] - o[0]) / info.resolution))
        lab = core.classify(g, info.resolution, o, self.votes, seed, min_votes=self.min_votes)
        houses = [{k: v if isinstance(v, str) else round(float(v), 3) for k, v in h.items()}
                  for h in core.house_list(lab, info.resolution, o)]
        out = OccupancyGrid(header=m.header, info=info)
        out.data = lab.ravel().tolist()
        self.grid_pub.publish(out)
        self.house_pub.publish(String(data=json.dumps(houses)))
        view = np.where((lab == 0) & (g < 0), -1, lab).astype(np.int8)
        self.server.send(dict(w=info.width, h=info.height, res=info.resolution, origin=o,
                              robot=robot, houses=houses, stats=dict(self.stats),
                              data=base64.b64encode(zlib.compress(view.tobytes(), 1)).decode()))


def main():
    rclpy.init()
    node = SemanticMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
