"""ROS wrapper for scan_localizer_core. The desk tests cover the core only.

Publishes map->odom (identity until /slam/frozen is true). slam_toolbox must not publish it too:
set transform_publish_period 0 there. Status: /slam/localizer_status (String JSON, 2 Hz).
"""
import collections
import json
import math
import threading

import numpy as np

from slam_tools.scan_localizer_core import Config, Localizer


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class OdomBuffer:
    """Odometry poses with interpolation; unwraps yaw."""

    def __init__(self, n=200):
        self.b = collections.deque(maxlen=n)

    def add(self, t, x, y, yaw):
        if self.b and t <= self.b[-1][0]:
            return
        if self.b:
            last = self.b[-1][3]
            yaw = last + (yaw - last + math.pi) % (2 * math.pi) - math.pi
        self.b.append((t, x, y, yaw))

    def at(self, t, extrap=0.1):
        if len(self.b) < 2 or t < self.b[0][0] or t > self.b[-1][0] + extrap:
            return None
        o = np.asarray(self.b)
        if t > o[-1, 0]:
            f = (t - o[-2, 0]) / (o[-1, 0] - o[-2, 0])
            return o[-2, 1:] + f * (o[-1, 1:] - o[-2, 1:])
        return np.array([np.interp(t, o[:, 0], o[:, j]) for j in (1, 2, 3)])


def main():
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Bool, Empty, String
    from tf2_ros import TransformBroadcaster

    rclpy.init()
    n = Node('scan_localizer')
    cfg = Config(lidar_x=float(n.declare_parameter('lidar_x', -0.032).value))
    loc, odom, lock = Localizer(cfg), OdomBuffer(), threading.Lock()
    st = {'map': None, 'frozen': False, 'need_false': False}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
    rel = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    br = TransformBroadcaster(n)
    status = n.create_publisher(String, '/slam/localizer_status', latched)

    def try_freeze():
        m = st['map']
        if st['frozen'] and loc.field is None and m is not None:
            g = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
            o = m.info.origin.position
            ok = loc.set_map(g, m.info.resolution, (o.x, o.y))
            n.get_logger().info('map frozen, localizing: %s' % ok)

    def on_map(m):
        st['map'] = m
        try_freeze()

    def on_frozen(m):
        with lock:
            if not m.data:
                st['need_false'] = False
            elif st['need_false']:
                return              # stale true from before a reset
            if st['frozen'] and not m.data:
                loc.reset()
            st['frozen'] = m.data
            try_freeze()

    def on_reset(_):
        with lock:
            loc.reset()
            st['map'], st['frozen'], st['need_false'] = None, False, True

    def on_odom(m):
        p = m.pose.pose
        odom.add(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                 p.position.x, p.position.y, yaw_of(p.orientation))

    def on_scan(m):
        with lock:
            if loc.field is None:
                return
            o = odom.at(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            if o is not None:
                loc.update(o, m.ranges, m.angle_min, m.angle_increment)

    def send():
        t = TransformStamped()
        t.header.stamp = n.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = 'map', 'odom'
        x, y, a = (float(q) for q in loc.c)
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(a / 2), math.cos(a / 2)
        br.sendTransform(t)

    def send_status():
        status.publish(String(data=json.dumps(
            {'state': loc.state, 'map_odom': [float(q) for q in loc.c], 'rejects': loc.rejects,
             **{k: v for k, v in loc.info.items() if v == v and v not in (float('inf'),)}})))

    n.create_subscription(OccupancyGrid, '/map', on_map, latched)
    n.create_subscription(Bool, '/slam/frozen', on_frozen, latched)
    n.create_subscription(Empty, '/slam/map_reset', on_reset, rel)
    n.create_subscription(Odometry, '/odom', on_odom, 50)
    n.create_subscription(LaserScan, '/scan_fixed', on_scan, qos_profile_sensor_data)
    n.create_timer(0.05, send)
    n.create_timer(0.5, send_status)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
