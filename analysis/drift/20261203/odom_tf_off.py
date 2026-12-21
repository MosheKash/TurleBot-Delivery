"""Replay helper: odom -> base_footprint TF from /odom, plus the burger's static
frames, and a logger of SLAM's map -> odom. Saves the log on SIGINT."""
import math, signal, sys, numpy as np, rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
rclpy.init(); n = rclpy.create_node('replay_helper', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
br = TransformBroadcaster(n); sb = StaticTransformBroadcaster(n)
def tf(parent, child, x, y, z, stamp):
    t = TransformStamped(); t.header.frame_id = parent; t.child_frame_id = child; t.header.stamp = stamp
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), float(z)
    t.transform.rotation.w = 1.0; return t
sb.sendTransform([tf('base_footprint', 'base_link', 0, 0, 0.010, n.get_clock().now().to_msg()),
                  tf('base_link', 'base_scan', float(__import__("os").environ["LX"]), float(__import__("os").environ["LY"]), 0.172, n.get_clock().now().to_msg())])
def on_odom(m):
    t = TransformStamped(); t.header = m.header; t.header.frame_id = 'odom'; t.child_frame_id = 'base_footprint'
    p = m.pose.pose; t.transform.translation.x, t.transform.translation.y = p.position.x, p.position.y
    t.transform.rotation = p.orientation; br.sendTransform(t)
log = []
def on_tf(m):
    for t in m.transforms:
        if t.header.frame_id == 'map' and t.child_frame_id == 'odom':
            q = t.transform.rotation
            log.append((t.header.stamp.sec + t.header.stamp.nanosec * 1e-9, t.transform.translation.x, t.transform.translation.y,
                        math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
n.create_subscription(Odometry, '/odom', on_odom, 100)
n.create_subscription(TFMessage, '/tf', on_tf, 100)
def save(*_):
    np.save(sys.argv[1], np.array(log)); print('saved', len(log), flush=True); sys.exit(0)
signal.signal(signal.SIGINT, save); signal.signal(signal.SIGTERM, save)
rclpy.spin(n)
