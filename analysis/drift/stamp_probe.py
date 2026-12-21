import rclpy, time, statistics as st
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
rclpy.init(); n = rclpy.create_node('stamp_probe')
d = {'scan': [], 'odom': []}; info = {}
now = lambda: n.get_clock().now().nanoseconds * 1e-9
def sc(m):
    t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    d['scan'].append(now() - t)
    info.update(frame=m.header.frame_id, scan_time=m.scan_time, tinc=m.time_increment, n=len(m.ranges), amin=m.angle_min, amax=m.angle_max, inc=m.angle_increment)
def od(m):
    t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    d['odom'].append(now() - t)
n.create_subscription(LaserScan, '/scan', sc, qos_profile_sensor_data)
n.create_subscription(Odometry, '/odom', od, 10)
end = time.time() + 6
while time.time() < end: rclpy.spin_once(n, timeout_sec=0.1)
for k, v in d.items():
    if v: print(k, 'n=%d age median %.1f ms  min %.1f  max %.1f' % (len(v), st.median(v)*1e3, min(v)*1e3, max(v)*1e3))
print(info)
