"""Freeze SLAM when the arena is fully mapped. Thin ROS wrapper around map_complete (which has the tests).

    ros2 run slam_tools map_supervisor

Publishes /slam/frozen and /slam/map_status (latched, 1 Hz). Never publishes /cmd_vel; the explorer
must stop when map_status has "stop": true. Maps are saved to ~/ros2_ws/maps/auto_<time>.
"""
import hashlib
import json
import os
import subprocess
import time


def main():
    import numpy as np
    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rcl_interfaces.srv import GetParameters
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from slam_toolbox.srv import Pause
    from std_msgs.msg import Bool, Empty, String
    import tf2_ros
    from slam_tools.map_complete import MapGate, Supervisor, assess

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

    class MapSupervisor(Node):
        def __init__(self):
            super().__init__('map_supervisor')
            p = lambda n, v: self.declare_parameter(n, v).value
            self.sup = Supervisor(dict(timeout_s=p('timeout_s', 240.0), hold_s=p('hold_s', 3.0),
                                       stale_s=p('stale_s', 45.0), edges_s=p('edges_s', 150.0)))
            self.gate = MapGate(p('min_map_age_s', 5.0))
            self.frozen, self.map, self.map_id, self.saver = False, None, None, None
            self.dirty, self.prev, self.still_at = False, None, 0.0
            self.odom_at = None
            self.frozen_pub = self.create_publisher(Bool, '/slam/frozen', latched)
            self.status_pub = self.create_publisher(String, '/slam/map_status', latched)
            self.frozen_pub.publish(Bool(data=False))
            self.pause = self.create_client(Pause, '/slam_toolbox/pause_new_measurements')
            self.params = self.create_client(GetParameters, '/slam_toolbox/get_parameters')
            self.buf = tf2_ros.Buffer()
            self.tfl = tf2_ros.TransformListener(self.buf, self)
            self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
            self.create_subscription(Odometry, '/odom', self.on_odom, 10)
            self.create_subscription(Empty, '/slam/map_reset', self.on_reset,
                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
            self.create_timer(0.2, self.tick)
            self.create_timer(1.0, self.assess)
            self.create_timer(1.0, self.publish)

        def on_odom(self, m):
            q, pos, now = m.pose.pose.orientation, m.pose.pose.position, time.monotonic()
            cur = (pos.x, pos.y, 2 * np.arctan2(q.z, q.w))
            if self.prev is None or now - self.prev[1] > 0.5:
                if self.prev is not None:
                    a = self.prev[0]
                    dyaw = abs((cur[2] - a[2] + np.pi) % (2 * np.pi) - np.pi)
                    if np.hypot(cur[0] - a[0], cur[1] - a[1]) > 0.004 or dyaw > 0.01:
                        self.still_at = now
                else:
                    self.still_at = now
                self.prev = (cur, now)
            self.odom_at = now

        def on_map(self, m):
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if not self.gate.accept(stamp, time.monotonic()):
                return
            d = np.asarray(m.data, np.int8)
            i = m.info
            mid = hashlib.md5(d.tobytes() + repr((i.width, i.height, i.origin.position.x,
                                                  i.origin.position.y)).encode()).hexdigest()
            self.dirty |= mid != self.map_id
            self.map_id, self.map = mid, (d.reshape(i.height, i.width), i.resolution,
                                          (i.origin.position.x, i.origin.position.y))

        def on_reset(self, _):
            self.map = self.map_id = None
            self.dirty = False
            self.gate.reset(time.monotonic(), self.get_clock().now().nanoseconds * 1e-9)
            self.act(self.sup.reset(time.monotonic()))
            self.publish()

        def assess(self):
            if self.map is None or not self.dirty or self.sup.freeze_sent:
                return
            try:
                t = self.buf.lookup_transform('map', 'base_footprint', rclpy.time.Time()).transform
            except Exception:
                return
            self.dirty = False
            r = assess(*self.map, (t.translation.x, t.translation.y))
            self.act(self.sup.update(time.monotonic(), r, self.still(), self.map_id))

        def still(self):
            now = time.monotonic()
            return (self.odom_at is not None and now - self.odom_at < 0.5 and
                    now - self.still_at > 0.7)

        def tick(self):
            if self.saver is not None and self.saver[0].poll() is not None:
                proc, epoch, self.saver = self.saver[0], self.saver[1], None
                self.sup.on_saved(proc.returncode == 0, epoch)
            self.act(self.sup.update(time.monotonic(), None, self.still(), self.map_id))

        def act(self, actions):
            for a in actions:
                if a[0] == 'frozen':
                    self.frozen = a[1]
                    self.publish()
                elif a[0] == 'freeze':
                    self.freeze()
                elif a[0] == 'save':
                    d = os.path.expanduser('~/ros2_ws/maps')
                    os.makedirs(d, exist_ok=True)
                    self.saver = (subprocess.Popen(
                        ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f',
                         os.path.join(d, time.strftime('auto_%Y%m%d_%H%M%S')), '--ros-args', '-p',
                         'map_subscribe_transient_local:=true', '-p', 'save_map_timeout:=10.0'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), self.sup.epoch)

        def freeze(self):
            """Read the pause flag first (the service TOGGLES); call it only when not paused."""
            epoch = self.sup.epoch
            if not self.pause.service_is_ready():
                self.sup.on_freeze(False, epoch)
                return

            def call():
                if epoch == self.sup.epoch:
                    self.pause.call_async(Pause.Request()).add_done_callback(
                        lambda f: self.sup.on_freeze(f.exception() is None and f.result().status, epoch))

            def got(f):
                v = f.result().values if f.exception() is None else []
                if v and v[0].type == 1 and v[0].bool_value:    # already paused
                    self.sup.on_freeze(True, epoch)
                else:
                    call()
            if self.params.service_is_ready():
                self.params.call_async(GetParameters.Request(
                    names=['paused_new_measurements'])).add_done_callback(got)
            else:
                call()

        def publish(self):
            self.frozen_pub.publish(Bool(data=self.frozen))
            self.status_pub.publish(String(data=json.dumps(self.sup.status(time.monotonic()))))

    rclpy.init()
    node = MapSupervisor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.frozen_pub.publish(Bool(data=False))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
