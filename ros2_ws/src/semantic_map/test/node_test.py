"""Feed semantic_mapper simulated topics (run in the container on an isolated ROS_DOMAIN_ID).
Start the mapper first with -p size_m:=4.0 -p port:=18766 on the same domain."""
import json, math, sys, time, socket
import numpy as np, rclpy
from sim import C, build_map, cast
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from delivery_interfaces.msg import HouseDetection, HouseDetectionArray
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
rclpy.init(); n = rclpy.create_node('fake')
L = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
mp = n.create_publisher(OccupancyGrid, '/map', L); sp = n.create_publisher(LaserScan, '/scan_fixed', qos_profile_sensor_data)
hp = n.create_publisher(HouseDetectionArray, '/vision/houses', 10); rp = n.create_publisher(Empty, '/slam/map_reset', 1)
got = {}
n.create_subscription(OccupancyGrid, '/semantic_map', lambda m: got.update(grid=m), L)
n.create_subscription(String, '/semantic_map/houses', lambda m: got.update(houses=json.loads(m.data)), L)
br, sb = TransformBroadcaster(n), StaticTransformBroadcaster(n)
def tf(p, c, x, y, th):
    t = TransformStamped(); t.header.stamp = n.get_clock().now().to_msg(); t.header.frame_id, t.child_frame_id = p, c
    t.transform.translation.x, t.transform.translation.y = float(x), float(y)
    t.transform.rotation.z, t.transform.rotation.w = math.sin(th/2), math.cos(th/2); return t
sb.sendTransform(tf('base_link', 'base_scan', -.032, 0, 0))
g, o, truth = build_map(); cam = C.Camera(); rng = np.random.default_rng(0)
Q = [(0,0),(.8,0),(.8,.75),(0,.75),(-.8,.75),(-.8,0),(-.1,-.2),(.75,-.75),(-.2,-.8)]
def send_map():
    m = OccupancyGrid(); m.header.frame_id = 'map'; m.info.width = m.info.height = 240; m.info.resolution = .01
    m.info.origin.position.x, m.info.origin.position.y = o; m.data = g.ravel().tolist(); mp.publish(m)
def spin(sec):
    t = time.time()
    while time.time() - t < sec: rclpy.spin_once(n, timeout_sec=.02)
def step(q, th):
    for i in range(8):                # hold still: 0.4 s of odometry, then frames
        br.sendTransform([tf('map', 'odom', .0, 0, 0), tf('odom', 'base_link', q[0], q[1], th)]); spin(.05)
        if i not in (4, 6): continue
        lid = np.array(q) + -.032*np.array([math.cos(th), math.sin(th)]); ang = np.arange(1440)*2*math.pi/1440
        r, _ = cast(lid, ang+th); r = r + rng.normal(0, .006, 1440); r[np.arange(1440) % 6 != 0] = np.inf
        s = LaserScan(); s.header.frame_id = 'base_scan'; s.header.stamp = n.get_clock().now().to_msg()
        s.angle_increment = 2*math.pi/1440; s.range_min, s.range_max = .12, 8.; s.ranges = r.astype(float).tolist(); sp.publish(s)
        h = HouseDetectionArray(); h.header.stamp = s.header.stamp; R = np.array([math.cos(th), math.sin(th)])
        u = np.arange(0, 640, 2); _, lab = cast(np.array(q)+cam.x*R+cam.y*np.array([-R[1], R[0]]), th-np.arctan((u-320)/cam.focal))
        for k, c in enumerate(C.COLORS):
            on = u[(lab == C.HOUSE0+k) | ((lab == 99) & (k == 1))]
            if len(on) > 8: h.houses.append(HouseDetection(color=c, x=int(on.min()), width=int(np.ptp(on))))
        hp.publish(h)
spin(2); send_map(); t0 = time.time(); i = 0
while i < 9*16:
    step(Q[i % 9], (i//9)*2*math.pi/16); send_map() if i % 5 == 0 else None; i += 1
spin(2); lab = np.array(got['grid'].data).reshape(240, 240)
for l in sorted(set(truth.ravel()) - {0}): print('label', l, 'ok %.0f%%' % (100*(lab[truth == l] == l).mean()))
print('houses', got['houses'])
c = socket.create_connection(('127.0.0.1', 18766), 3); m = json.loads(c.makefile().readline()); print('viewer', m['w'], m['h'], m['stats'])
rp.publish(Empty()); spin(1); send_map()
for _ in range(25): br.sendTransform([tf('map', 'odom', 0, 0, 0), tf('odom', 'base_link', 0, 0, 0)]); spin(.1)
lab = np.array(got['grid'].data); print('after reset: house cells', int((lab >= 10).sum()), 'houses', got['houses'])
