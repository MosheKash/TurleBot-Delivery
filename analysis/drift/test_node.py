import sys, types, math, numpy as np
# stub ROS modules so scan_normalizer imports without ROS
for name in ['rclpy', 'rclpy.node', 'rclpy.qos', 'nav_msgs', 'nav_msgs.msg', 'sensor_msgs', 'sensor_msgs.msg']:
    sys.modules[name] = types.ModuleType(name)
class Node:
    def __init__(self, *a): pass
    def declare_parameter(self, n, v): return types.SimpleNamespace(value=v)
    def create_publisher(self, *a): return types.SimpleNamespace(publish=lambda m: OUT.append(m))
    def create_subscription(self, *a): pass
    def get_clock(self): return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=0))
    def get_logger(self): return types.SimpleNamespace(warn=print)
sys.modules['rclpy.node'].Node = Node
sys.modules['rclpy.qos'].qos_profile_sensor_data = None
class LaserScan:
    def __init__(self): self.header = None
sys.modules['sensor_msgs.msg'].LaserScan = LaserScan
sys.modules['nav_msgs.msg'].Odometry = object
sys.path.insert(0, sys.argv[2]); import scan_normalizer as sn
OUT = []
d = np.load(sys.argv[1]); npre = int(d['npre']); meta, R, NB, od = d['scan_meta'], d['ranges'], d['nbeams'], d['odom']
node = sn.ScanNormalizer()
def stamp(t): return types.SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))
oi = 0
results = []
for k in range(len(meta)):
    st, amin, inc, tinc, T = meta[k]
    while oi < len(od) and od[oi, 0] <= st + 0.03:      # odom arriving up to ~30 ms after the scan
        t, x, y, yaw = od[oi, :4]
        node.on_odom(types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp(t)),
            pose=types.SimpleNamespace(pose=types.SimpleNamespace(position=types.SimpleNamespace(x=x, y=y),
            orientation=types.SimpleNamespace(x=0, y=0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))))
        oi += 1
    n = min(NB[k], R.shape[1])
    # keep the real beam count for timing: pad the truncated tail with inf
    ranges = np.r_[R[k, :n], np.full(NB[k] - n, np.inf)]
    m = types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp(st)), ranges=ranges, angle_min=amin,
        angle_increment=inc, time_increment=tinc, scan_time=T, intensities=[])
    node.cb(m); results.append((k, st, np.array(OUT[-1].ranges)))
np.savez(sys.argv[3], k=np.array([r[0] for r in results]), st=np.array([r[1] for r in results]), ranges=np.array([r[2] for r in results]))
print('processed', len(results))
