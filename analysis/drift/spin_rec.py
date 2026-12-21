"""Wait for the robot to start rotating, then record /scan + /odom for 30 s."""
import collections, time
import numpy as np, rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
rclpy.init(); n = rclpy.create_node('spin_rec')
pre = collections.deque(maxlen=20)
scans, odoms = [], []
state = {'t0': None}
ts = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
def sc(m):
    rec = (ts(m.header), m.angle_min, m.angle_increment, m.time_increment, m.scan_time,
           np.asarray(m.ranges, np.float32))
    (scans if state['t0'] else pre).append(rec)
def od(m):
    q = m.pose.pose.orientation
    yaw = np.arctan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
    w = m.twist.twist.angular.z
    odoms.append((ts(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yaw,
                  m.twist.twist.linear.x, w))
    if not state['t0']:
        del odoms[:-400]
    if state['t0'] is None and abs(w) > 0.2:
        state['t0'] = time.time(); print('rotation detected, recording', flush=True)
n.create_subscription(LaserScan, '/scan', sc, qos_profile_sensor_data)
n.create_subscription(Odometry, '/odom', od, 50)
deadline = time.time() + 1800
while time.time() < deadline and (state['t0'] is None or time.time() - state['t0'] < 30):
    rclpy.spin_once(n, timeout_sec=0.05)
allscans = list(pre) + scans
np.savez('/root/ros2_ws/spin_rec.npz', npre=len(pre),
         scan_meta=np.array([s[:5] for s in allscans]),
         ranges=np.array([np.resize(s[5], 260) if len(s[5]) else np.zeros(260) for s in allscans]),
         nbeams=np.array([len(s[5]) for s in allscans]), odom=np.array(odoms))
print('saved', len(pre), len(scans), len(odoms), flush=True)
