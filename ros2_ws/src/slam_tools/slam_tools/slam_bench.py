"""Measure how fast slam_toolbox updates on this machine.

    ros2 run slam_tools slam_bench --duration 60 [--json out.json] [--label name]

Passively watches a running slam_toolbox + bringup and reports:
  * /scan_fixed rate                 - lidar input rate (after scan_normalizer)
  * /pose rate                       - scans actually processed (scan-matched and
                                       added to the pose graph) per second
  * scan->pose latency               - wall time from the scan's stamp until
                                       slam_toolbox publishes the corrected pose
                                       (= scan matching + graph update time)
  * /map rate + size                 - occupancy grid regeneration rate
  * slam_toolbox CPU % and RSS       - from /proc (the container uses pid: host)
  * pose-graph size growth           - via processed-scan count

Can be run while driving with wasd_drive to measure under real motion.
"""

import argparse
import json
import os
import statistics
import time

import rclpy
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan

CLK_TCK = os.sysconf('SC_CLK_TCK')


def find_pids(needle='slam_toolbox'):
    pids = []
    for p in os.listdir('/proc'):
        if not p.isdigit():
            continue
        try:
            with open('/proc/%s/cmdline' % p, 'rb') as f:
                cmd = f.read().split(b'\0')
        except OSError:
            continue
        if cmd and needle.encode() in os.path.basename(cmd[0]):
            pids.append(int(p))
    return pids


def proc_cpu_ticks(pid):
    with open('/proc/%d/stat' % pid) as f:
        fields = f.read().rsplit(')', 1)[1].split()
    return int(fields[11]) + int(fields[12])      # utime + stime


def proc_rss_mb(pid):
    with open('/proc/%d/status' % pid) as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    return float('nan')


def pct(xs, q):
    if not xs:
        return float('nan')
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q / 100.0 * (len(xs) - 1)))))
    return xs[i]


def rate(times):
    if len(times) < 2:
        return 0.0
    return (len(times) - 1) / (times[-1] - times[0])


class Bench:
    def __init__(self, node, scan_topic):
        self.node = node
        self.scan_t, self.pose_t, self.map_t = [], [], []
        self.pose_lat = []
        self.map_sizes = []
        self.map_build = []    # receipt time minus map header stamp
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(LaserScan, scan_topic, self.on_scan, qos_profile_sensor_data)
        node.create_subscription(PoseWithCovarianceStamped, 'pose', self.on_pose, 50)
        node.create_subscription(OccupancyGrid, 'map', self.on_map, map_qos)
        self.first_map = True

    @staticmethod
    def stamp_s(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def now_s(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def on_scan(self, _m):
        self.scan_t.append(time.monotonic())

    def on_pose(self, m):
        self.pose_t.append(time.monotonic())
        self.pose_lat.append((self.now_s() - self.stamp_s(m.header)) * 1000.0)

    def on_map(self, m):
        if self.first_map:          # latched copy from before we started
            self.first_map = False
            return
        self.map_t.append(time.monotonic())
        self.map_sizes.append((m.info.width, m.info.height))
        self.map_build.append((self.now_s() - self.stamp_s(m.header)) * 1000.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--duration', type=float, default=60.0)
    ap.add_argument('--warmup', type=float, default=3.0, help='seconds to ignore at start')
    ap.add_argument('--json', help='write results to this file')
    ap.add_argument('--label', default='')
    ap.add_argument('--scan-topic', default='scan_fixed', help='scan topic slam_toolbox consumes')
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node('slam_bench')
    b = Bench(node, args.scan_topic)

    t_end = time.monotonic() + args.warmup
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)
    for lst in (b.scan_t, b.pose_t, b.map_t, b.pose_lat, b.map_sizes, b.map_build):
        lst.clear()

    pids = find_pids()
    pid = pids[0] if pids else None
    t0 = time.monotonic()
    cpu0 = proc_cpu_ticks(pid) if pid else 0
    sys0 = os.times().elapsed
    rss = []
    last_print = t0
    print('[slam_bench] measuring for %.0f s (slam_toolbox pid=%s)...' % (args.duration, pid), flush=True)
    while time.monotonic() - t0 < args.duration:
        rclpy.spin_once(node, timeout_sec=0.05)
        if pid and time.monotonic() - last_print > 5:
            last_print = time.monotonic()
            try:
                rss.append(proc_rss_mb(pid))
            except OSError:
                pid = None
            print('  t=%4.0fs  scans=%d  processed=%d  maps=%d' % (
                last_print - t0, len(b.scan_t), len(b.pose_t), len(b.map_t)), flush=True)
    elapsed = time.monotonic() - t0
    cpu_pct = float('nan')
    if pid:
        try:
            cpu_pct = (proc_cpu_ticks(pid) - cpu0) / CLK_TCK / (os.times().elapsed - sys0) * 100.0
            rss.append(proc_rss_mb(pid))
        except OSError:
            pass
    load1 = os.getloadavg()[0]

    map_dt = [b2 - a for a, b2 in zip(b.map_t, b.map_t[1:])]
    res = {
        'label': args.label,
        'duration_s': round(elapsed, 1),
        'scan_hz': round(rate(b.scan_t), 2),
        'processed_scans': len(b.pose_t),
        'processed_hz': round(len(b.pose_t) / elapsed, 2),
        'processed_frac_of_scans': round(len(b.pose_t) / max(1, len(b.scan_t)), 3),
        'scan_to_pose_ms_median': round(pct(b.pose_lat, 50), 1),
        'scan_to_pose_ms_p95': round(pct(b.pose_lat, 95), 1),
        'scan_to_pose_ms_max': round(max(b.pose_lat), 1) if b.pose_lat else float('nan'),
        'map_updates': len(b.map_t),
        'map_period_s_mean': round(statistics.mean(map_dt), 2) if map_dt else float('nan'),
        'map_period_s_max': round(max(map_dt), 2) if map_dt else float('nan'),
        'map_size_last': list(b.map_sizes[-1]) if b.map_sizes else None,
        'slam_cpu_pct': round(cpu_pct, 1),      # 100 = one full core (Pi 4 has 4)
        'slam_rss_mb_last': round(rss[-1], 1) if rss else float('nan'),
        'load1': round(load1, 2),
    }

    print('\n==== slam_bench %s ====' % args.label)
    w = max(len(k) for k in res)
    for k, v in res.items():
        print('  %-*s  %s' % (w, k, v))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(res, f, indent=2)
        print('wrote', args.json)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
