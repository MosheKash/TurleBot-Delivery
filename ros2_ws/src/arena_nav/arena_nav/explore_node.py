"""Runs auto-mapping. Nothing moves until the parameter enabled:=true AND /arena/explore arrives.

In:  /arena/explore (Empty)   start or continue exploring (the drive window's button)
Out: /arena/status (String JSON, latched, 2 Hz): {"poll", "view"}
Don't run together with delivery_nav's real driver: both would command the robot.
"""
import json


def main():
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Empty, String
    from arena_nav.ros_adapter import make_driver

    rclpy.init()
    n = rclpy.create_node('arena_explore')
    enabled = bool(n.declare_parameter('enabled', False).value)
    # house visits after the freeze (off since 2026-12-08; labels come from exploring only)
    view = bool(n.declare_parameter('view_houses', False).value)
    from arena_nav.driver import VIEW_CAP
    d = make_driver(n, 0.20, enabled=enabled, view_cap=VIEW_CAP if view else 0.0)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = n.create_publisher(String, '/arena/status', latched)

    def start(_):
        n.get_logger().info('explore requested (enabled=%s)' % enabled)
        d.cancel()
        d.explore()

    def status():
        try:
            view = d.view_status()
        except Exception:
            view = None
        pub.publish(String(data=json.dumps({'enabled': enabled, 'poll': d.poll(), 'why': d.why, 'mode': d.mode, 'view': view}, default=str)))
    n.create_subscription(Empty, '/arena/explore', start, 1)
    n.create_timer(0.5, status)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            d.cancel()
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
