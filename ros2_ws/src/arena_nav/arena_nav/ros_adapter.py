"""Thin ROS 2 adapter (not covered by the desk tests, which run without ROS).

    self.driver = make_driver(node, stop_distance, enabled=<explicit parameter, default False>, **Driver kwargs)
    e.g. make_driver(node, 0.20, enabled=en, view_cap=0.0, approach_gap=0.05) for deliveries

returns a Driver (explore/go_to_house/go_home/cancel/poll) fed by subscriptions on `node`, stepped by
a 10 Hz timer. It publishes /cmd_vel only while a goal is active plus the final zero(s). Use a
MultiThreadedExecutor or accept that planning (one Dijkstra) delays other callbacks of the node.
Call driver.cancel() in the node's shutdown path.
"""
import json
import math


def make_driver(node, stop_distance=0.20, enabled=False, **kw):
    import numpy as np
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Bool, Empty, String
    import tf2_ros
    try:
        from arena_nav.driver import Driver
    except ImportError:
        from driver import Driver

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(Twist, '/cmd_vel', 10)

    def send(lin, ang):
        m = Twist()
        m.linear.x, m.angular.z = float(lin), float(ang)
        pub.publish(m)

    log = node.get_logger()
    d = Driver(send, stop_distance, enabled, log=lambda s: log.info('driver: ' + s), **kw)

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    def stamp(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9
    buf = tf2_ros.Buffer()
    d._tf = (buf, tf2_ros.TransformListener(buf, node))
    LX = -0.032                          # base_footprint -> base_scan

    def yaw(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def on_map(m):
        d.on_map(np.array(m.data, np.int8).reshape(m.info.height, m.info.width), m.info.resolution,
                 (m.info.origin.position.x, m.info.origin.position.y))

    def on_scan(m):
        r = np.asarray(m.ranges, float)
        a = m.angle_min + np.arange(r.size) * m.angle_increment
        k = np.isfinite(r) & (r >= max(m.range_min, .05)) & (r <= m.range_max)
        d.on_scan(stamp(m.header), np.c_[LX + r[k] * np.cos(a[k]), r[k] * np.sin(a[k])])

    def on_odom(m):
        q = m.pose.pose.orientation
        d.on_odom(stamp(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yaw(q))
        d.on_tilt(math.hypot(2 * (q.w * q.x + q.y * q.z), 2 * (q.w * q.y - q.z * q.x)))

    def js(f):
        def cb(m):
            try:
                f(now(), json.loads(m.data))
            except ValueError as e:
                log.error('bad JSON: %r' % e)
        return cb

    def tick():
        try:
            t = buf.lookup_transform('map', 'base_footprint', Time())
            q = t.transform
            d.on_pose(stamp(t.header), (q.translation.x, q.translation.y, yaw(q.rotation)))
        except Exception:
            pass                         # the pose goes stale and the driver stops
        d.step(now())
    sub = node.create_subscription
    sub(OccupancyGrid, '/map', on_map, latched)
    sub(LaserScan, '/scan_fixed', on_scan, qos_profile_sensor_data)
    sub(Odometry, '/odom', on_odom, 10)
    sub(Bool, '/slam/frozen', lambda m: d.on_frozen(m.data), latched)
    sub(Bool, '/drive/manual', lambda m: d.on_manual(now(), m.data), latched)
    sub(String, '/slam/map_status', js(d.on_status), latched)
    sub(String, '/slam/localizer_status', js(d.on_localizer), 10)
    sub(Empty, '/slam/map_reset', lambda _: d.reset(), QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE))
    node.create_timer(0.1, tick)
    return d
