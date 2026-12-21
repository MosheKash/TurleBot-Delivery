import sys, math, numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id='sqlite3'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
ts = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
yawq = lambda q: math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
odom, m2o, raw, fixed, static = [], [], [], [], []
imu, js = [], []
while r.has_next():
    topic, data, t_rec = r.read_next()
    m = deserialize_message(data, get_message(types[topic]))
    if topic == '/odom':
        odom.append((ts(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yawq(m.pose.pose.orientation), m.twist.twist.linear.x, m.twist.twist.angular.z))
    elif topic == '/imu': imu.append((ts(m.header), yawq(m.orientation), m.angular_velocity.z, m.orientation.x, m.orientation.y))
    elif topic == '/joint_states': js.append((ts(m.header),) + tuple(m.position[m.name.index(k)] for k in ('wheel_left_joint','wheel_right_joint')))
    elif topic in ('/tf', '/tf_static'):
        for tr in m.transforms:
            row = (ts(tr.header), tr.transform.translation.x, tr.transform.translation.y, yawq(tr.transform.rotation))
            if tr.header.frame_id == 'map' and tr.child_frame_id == 'odom': m2o.append(row)
            if topic == '/tf_static': static.append((tr.header.frame_id, tr.child_frame_id) + row[1:])
    elif topic in ('/scan', '/scan_fixed'):
        rr = np.asarray(m.ranges, np.float32)
        (raw if topic == '/scan' else fixed).append((ts(m.header), m.angle_min, m.angle_increment, m.scan_time, rr))
def pack(L, w):
    meta = np.array([x[:4] for x in L]); R = np.full((len(L), w), np.inf, np.float32); nb = np.array([len(x[4]) for x in L])
    for i, x in enumerate(L): R[i, :min(w, len(x[4]))] = x[4][:w]
    return meta, R, nb
rm, rR, rn = pack(raw, 300); fm, fR, fn = pack(fixed, 1440)
np.savez_compressed(sys.argv[2], imu=np.array(imu), js=np.array(js), odom=np.array(odom), m2o=np.array(m2o), raw_meta=rm, raw_R=rR, raw_n=rn, fix_meta=fm, fix_R=fR)
print('odom', len(odom), 'map->odom', len(m2o), 'scan', len(raw), 'scan_fixed', len(fixed)); print('static', [s for s in static if 'scan' in s[1]])
