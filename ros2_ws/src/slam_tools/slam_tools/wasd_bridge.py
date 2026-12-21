"""TCP bridge so the WASD drive window can run natively on the dev machine.

Run on the robot (in the ros2_humble container), next to slam.launch.py:

    ros2 run slam_tools wasd_bridge            # listens on 0.0.0.0:8765

and on the dev machine (no ROS needed, stdlib only):

    /usr/bin/python3 operator/wasd_client.py [pi-address]

Why: Tk over `ssh -Y` to the dev machine's XWayland stalls on X round trips
(seconds per frame, and canvas.create_image() never returns), so the old
X-forwarded wasd_drive window froze. Here only small JSON messages cross the
network and all drawing is local.

Protocol: newline-delimited JSON over one TCP connection (TCP_NODELAY).
  bridge -> client
    {"t": "state", "pose": [x, y, yaw] | null, "bat": V | null,
     "odom_age": s | null, "scan_hz": f, "map_period": s | null, "map_age": s | null,
     "mission": {"state": str | null, "order": [color, ...] | null,
                 "event": {"kind": "done" | "failed", "color", "number", "reason", "age": s} | null}}
                                                            (10 Hz)
        "mission" (optional; older clients ignore it) comes from delivery_nav: /mission/state,
        /delivery_order (stops[].color) and the last /mission/house_done / house_failed.
    {"t": "map", "w", "h", "res", "ox", "oy", "grid": base64(zlib(w*h bytes))}
        on every new /map, at FULL resolution: one byte per cell, row 0 = top (max y):
        0-3 house red/green/blue/purple, 4 wall or obstacle, 5 occupied but not labeled,
        6 free, 7 unknown. Labels come from /semantic_map.
    {"t":"cam", "png":b64, "boxes":[[color,x,y,w,h]], "mean":V}   camera preview, 2 Hz
    {"t": "msg", "text": "..."}
  client -> bridge
    {"lin": m/s, "ang": rad/s}    at ~20 Hz while connected (heartbeat)
    {"cmd": "save"}               save the map with map_saver_cli
    {"cmd": "reset"}              clear the map: restart slam_toolbox (2.6.10 has
                                  no reset service); bridge -> client {"t": "reset"}
                                  and std_msgs/Empty goes out on /slam/map_reset
    {"cmd": "stop"}               Space: stop, and take manual control
    {"cmd": "explore"}            start auto-mapping (/arena/explore); clears manual control
    {"cmd": "auto"}               hand control back to self-driving
    {"cmd": "record", "on": bool}  start/stop a rosbag in ~/ros2_ws/bags/; status is the
                                  "rec" field of the state message

Safety: /cmd_vel is published from the latest client command only while
commands keep arriving; after WATCHDOG_S without one (window frozen, network
down, client killed) the robot is stopped. Speeds are clamped to the burger's
limits here as well. One client at a time: a new connection replaces the old.
"""

import json
import math
import queue
import os
import shutil
import signal
import socket
import subprocess
import threading
import time

PORT = 8765
WATCHDOG_S = 0.3
CMD_SILENCE_S = 0.6
CAM_HZ, CAM_W, CAM_H = 2.0, 320, 240   # camera preview (PNG: Tk has no JPEG decoder)
PUBLISH_HZ = 20.0
STATE_HZ = 10.0
MAX_LIN = 0.22
MAX_ANG = 2.84
BAG_DIR = '/root/ros2_ws/bags'
BAG_TOPICS = ['/scan', '/scan_fixed', '/odom', '/imu', '/joint_states', '/cmd_vel', '/tf',
              '/tf_static', '/camera/image/compressed', '/vision/houses', '/slam/map_reset',
              '/semantic_map/houses', '/arena/status', '/arena/explore', '/slam/map_status', '/slam/frozen',
              '/slam/localizer_status', '/drive/manual',
              '/mission/state', '/mission/house_done', '/mission/house_failed', '/mission/control',
              '/delivery_order', '/voice/command']
REC_MIN_FREE_MB = 700        # refuse to start below this
REC_STOP_FREE_MB = 300       # stop recording below this


def map_to_grid(msg, sem=None):
    """OccupancyGrid -> zlib-compressed full-resolution class grid, base64 text.

    One byte per cell (see Protocol). Rows are flipped so row 0 is the TOP of the
    map (max y), i.e. image order. Classes are ordered so that min() pooling keeps
    houses, then walls (occupied > free > unknown). sem: latest /semantic_map.
    """
    import base64
    import zlib
    import numpy as np
    w, h = msg.info.width, msg.info.height
    d = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
    cls = np.full((h, w), 7, dtype=np.uint8)
    cls[d >= 0] = 6
    cls[d >= 50] = 5
    if sem is not None and abs(sem.info.resolution - msg.info.resolution) < 1e-6:
        # the labels may belong to a slightly older, smaller map: align by origin
        res, i, j = msg.info.resolution, sem.info, msg.info
        dx = int(round((i.origin.position.x - j.origin.position.x) / res))
        dy = int(round((i.origin.position.y - j.origin.position.y) / res))
        s = np.asarray(sem.data, dtype=np.int16).reshape(i.height, i.width)
        y0, y1, x0, x1 = max(0, dy), min(h, dy + i.height), max(0, dx), min(w, dx + i.width)
        if y1 > y0 and x1 > x0:
            s = s[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
            c = cls[y0:y1, x0:x1]
            occ = c == 5
            c[occ & ((s == 2) | (s == 3))] = 4        # border, obstacle (semantic_map/core.py)
            for k in range(4):
                c[occ & (s == 10 + k)] = k            # red, green, blue, purple
    cls = np.ascontiguousarray(cls[::-1])
    return base64.b64encode(zlib.compress(cls.tobytes(), 6)).decode('ascii')


class Bridge:
    def __init__(self, port=PORT):
        import rclpy
        from rclpy.qos import (QoSProfile, DurabilityPolicy, ReliabilityPolicy,
                               qos_profile_sensor_data)
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import OccupancyGrid, Odometry
        from std_msgs.msg import Bool, Empty, String
        from sensor_msgs.msg import BatteryState, LaserScan
        import tf2_ros

        self._rclpy = rclpy
        self._Twist = Twist
        self._Empty = Empty
        self._Bool = Bool
        rclpy.init()
        self.node = rclpy.create_node('wasd_bridge')
        self.log = self.node.get_logger()
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.node.create_publisher(Twist, 'cmd_vel', 10)
        # Dead-man for ANY /cmd_vel publisher: if the last command was nonzero and none has
        # followed for CMD_SILENCE_S, stop the robot (the base keeps its last velocity).
        self.last_twist = (0.0, False)          # (monotonic time, was nonzero)
        self.node.create_subscription(Twist, 'cmd_vel', self._on_cmd_vel, 10)
        self.node.create_timer(0.1, self._dead_man)
        self.explore_pub = self.node.create_publisher(Empty, '/arena/explore', 1)
        self.sem = None
        self.node.create_subscription(OccupancyGrid, '/semantic_map', self._on_sem, map_qos)
        self.cam_time, self.boxes, self.boxes_time = 0.0, [], 0.0
        self._start_camera(qos_profile_sensor_data)
        self.arena = None
        self.node.create_subscription(String, '/arena/status', self._on_arena, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.map_status = None
        self.node.create_subscription(String, '/slam/map_status', self._on_map_status, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # tells other map users the map frame was discarded (published between
        # killing the old slam_toolbox and starting the new one)
        self.reset_pub = self.node.create_publisher(
            Empty, '/slam/map_reset', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        # Manual control wins: any drive key or Space sets this true (latched) and
        # self-driving must stop and stay off until the client sends {"cmd": "auto"}.
        self.manual = False
        self.manual_pub = self.node.create_publisher(Bool, '/drive/manual', map_qos)
        self.manual_pub.publish(Bool(data=False))
        self.node.create_timer(1.0, lambda: self.manual_pub.publish(self._Bool(data=self.manual)))
        self._start_mission(String)
        self.node.create_subscription(Odometry, 'odom', self._on_odom, 10)
        self.node.create_subscription(BatteryState, 'battery_state', self._on_battery,
                                      qos_profile_sensor_data)
        self.node.create_subscription(OccupancyGrid, 'map', self._on_map, map_qos)
        self.node.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self.node)

        self.lock = threading.Lock()
        self.odom_time = None
        self.battery_v = None
        self.scan_times = []
        self.map_times = []
        self.map_payload = None      # last encoded map line (bytes)
        self.cmd = (0.0, 0.0)
        self.cmd_time = 0.0
        self.client = None           # current socket
        # all socket writes happen on one sender thread, so a stalled client
        # can never block the executor (and with it the /cmd_vel watchdog)
        self.outq = queue.Queue(maxsize=64)
        threading.Thread(target=self._send_loop, daemon=True).start()

        self.node.create_timer(1.0 / PUBLISH_HZ, self._publish_cmd)
        self.node.create_timer(1.0 / STATE_HZ, self._send_state)
        self.stopped_sent = 0
        self.reset_lock = threading.Lock()
        self.save_proc = None
        self.rec_lock = threading.Lock()
        self.rec = None              # {'proc', 'dir', 't0'} while recording
        self.rec_status = None       # sent to the client, refreshed at 1 Hz
        threading.Thread(target=self._rec_watch, daemon=True).start()

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(('0.0.0.0', port))
        self.server.listen(2)
        threading.Thread(target=self._accept_loop, daemon=True).start()
        self.log.info('wasd_bridge listening on tcp/%d' % port)

    # ---- ROS callbacks ----------------------------------------------------
    def _on_odom(self, _msg):
        self.odom_time = time.monotonic()

    def _on_battery(self, msg):
        self.battery_v = float(msg.voltage)

    def _on_scan(self, _msg):
        now = time.monotonic()
        with self.lock:
            self.scan_times.append(now)
            self.scan_times = [t for t in self.scan_times if now - t < 2.0]

    def _on_map(self, msg):
        payload = {'t': 'map', 'w': msg.info.width, 'h': msg.info.height,
                   'res': msg.info.resolution,
                   'ox': msg.info.origin.position.x, 'oy': msg.info.origin.position.y,
                   'grid': map_to_grid(msg, self.sem)}
        line = (json.dumps(payload, separators=(',', ':')) + '\n').encode()
        with self.lock:
            self.map_payload = line
            self.map_times.append(time.monotonic())
            self.map_times = self.map_times[-10:]
        self._send(line)

    # ---- outgoing ---------------------------------------------------------
    def _pose(self):
        from rclpy.time import Time
        for base in ('base_footprint', 'base_link'):
            try:
                t = self.tf_buffer.lookup_transform('map', base, Time())
            except Exception:
                continue
            q = t.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            return [t.transform.translation.x, t.transform.translation.y, yaw]
        return None

    def _send_state(self):
        if self.client is None:
            return
        now = time.monotonic()
        with self.lock:
            scan_hz = len(self.scan_times) / 2.0
            mt = list(self.map_times)
        map_period = (mt[-1] - mt[0]) / (len(mt) - 1) if len(mt) >= 2 else None
        st = {'t': 'state', 'pose': self._pose(), 'bat': self.battery_v,
              'odom_age': (now - self.odom_time) if self.odom_time else None,
              'scan_hz': scan_hz, 'map_period': map_period,
              'map_age': (now - mt[-1]) if mt else None,
              'rec': self.rec_status, 'manual': self.manual, 'auto': self._auto_status(),
              'mission': self._mission_status()}
        self._send((json.dumps(st) + '\n').encode())

    def _send(self, data, sock=None):
        sock = sock or self.client
        if sock is None:
            return
        try:
            self.outq.put_nowait((sock, data))
        except queue.Full:
            pass                     # client is behind; drop this update

    def _send_loop(self):
        while True:
            sock, data = self.outq.get()
            if sock is not self.client:
                continue
            try:
                sock.sendall(data)
            except OSError:
                self._drop(sock)

    def _publish_cmd(self):
        lin, ang = self.cmd
        if time.monotonic() - self.cmd_time > WATCHDOG_S:
            lin = ang = 0.0
        msg = self._Twist()
        msg.linear.x = float(lin)
        msg.angular.z = float(ang)
        # stream while moving; a few zeros after stopping, then go quiet so
        # other teleop tools can still be used
        if lin or ang:
            self.pub.publish(msg)
            self.stopped_sent = 0
        elif self.stopped_sent < 5:
            self.pub.publish(msg)
            self.stopped_sent += 1

    # ---- client connection --------------------------------------------------
    def _accept_loop(self):
        while True:
            sock, addr = self.server.accept()
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(2.0)     # bounds sendall() if the client stalls
            old, self.client = self.client, sock
            if old is not None:
                self._drop(old)
            self.log.info('client connected from %s:%d' % addr)
            self.cmd_time = 0.0
            with self.lock:
                line = self.map_payload
            if line:
                self._send(line, sock)
            threading.Thread(target=self._recv_loop, args=(sock, addr), daemon=True).start()

    def _drop(self, sock):
        if self.client is sock:
            self.client = None
            self.cmd = (0.0, 0.0)
            self.log.info('client disconnected; robot stopped')
        try:
            sock.close()
        except OSError:
            pass

    def _recv_loop(self, sock, addr):
        buf = b''
        while self.client is sock:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if 'lin' in m:
                    lin = max(-MAX_LIN, min(MAX_LIN, float(m['lin'])))
                    ang = max(-MAX_ANG, min(MAX_ANG, float(m['ang'])))
                    if lin or ang:
                        self._set_manual(True)
                    self.cmd, self.cmd_time = (lin, ang), time.monotonic()
                elif m.get('cmd') == 'stop':
                    self._set_manual(True)
                    self.cmd, self.cmd_time = (0.0, 0.0), time.monotonic()
                    self.stopped_sent = 0
                elif m.get('cmd') == 'explore':
                    self._set_manual(False)
                    threading.Timer(0.5, lambda: self.explore_pub.publish(self._Empty())).start()
                elif m.get('cmd') == 'auto':
                    self._set_manual(False)
                elif m.get('cmd') == 'save':
                    self._save_map(sock)
                elif m.get('cmd') == 'record':
                    threading.Thread(target=self._record, args=(bool(m.get('on')),),
                                     daemon=True).start()
                elif m.get('cmd') == 'reset':
                    threading.Thread(target=self._reset_slam, daemon=True).start()
        self._drop(sock)

    def _save_map(self, sock):
        d = os.path.expanduser('~/ros2_ws/maps')
        os.makedirs(d, exist_ok=True)
        name = os.path.join(d, time.strftime('map_%Y%m%d_%H%M%S'))
        logf = open(os.path.expanduser('~/ros2_ws/map_saver.log'), 'ab')
        self.save_proc = subprocess.Popen(
            ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', name,
             '--ros-args', '-p', 'map_subscribe_transient_local:=true',
             '-p', 'save_map_timeout:=10.0'],
            stdout=logf, stderr=subprocess.STDOUT)
        self.log.info('saving map to %s' % name)
        self._send((json.dumps({'t': 'msg', 'text': 'saving %s.{pgm,yaml} on the Pi' % name})
                    + '\n').encode(), sock)

    def _start_camera(self, qos):
        from sensor_msgs.msg import CompressedImage
        self.node.create_subscription(CompressedImage, '/camera/image/compressed', self._on_cam, qos)
        try:
            from delivery_interfaces.msg import HouseDetectionArray
        except ImportError:
            return
        self.node.create_subscription(HouseDetectionArray, '/vision/houses', self._on_boxes, 10)

    # ---- delivery mission (all optional: nothing breaks if delivery_nav is not running) ----
    def _start_mission(self, String):
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.mission_state = None    # str
        self.mission_order = None    # [color, ...]; [] = no order
        self.mission_event = None    # (monotonic time, dict)
        self.node.create_subscription(String, '/mission/state', self._on_mission_state, latched)
        try:
            from delivery_interfaces.msg import DeliveryOrder
        except ImportError:
            self.log.warn('delivery_interfaces not importable: no order shown in the window')
        else:
            self.node.create_subscription(DeliveryOrder, '/delivery_order', self._on_order, latched)
        # house_done is delivery_interfaces/DeliveryStop in mission_node today, house_failed is
        # String JSON; subscribe with whatever type the publisher really uses (checked every 2 s
        # until both are found), so a type change on either side cannot break the bridge.
        self.mission_subs = {}
        self.mission_check = self.node.create_timer(2.0, self._mission_subscribe)

    def _mission_subscribe(self):
        types = dict(self.node.get_topic_names_and_types())
        for topic, kind in (('/mission/house_done', 'done'), ('/mission/house_failed', 'failed')):
            if topic in self.mission_subs or not types.get(topic):
                continue
            tname = types[topic][0]
            try:
                if tname == 'std_msgs/msg/String':
                    from std_msgs.msg import String as T
                elif tname == 'delivery_interfaces/msg/DeliveryStop':
                    from delivery_interfaces.msg import DeliveryStop as T
                else:
                    raise ImportError(tname)
            except ImportError as e:
                self.log.warn('%s: cannot subscribe (%s)' % (topic, e))
                self.mission_subs[topic] = None
                continue
            self.mission_subs[topic] = self.node.create_subscription(
                T, topic, lambda m, k=kind: self._on_mission_event(k, m), 10)
        if len(self.mission_subs) == 2:
            self.mission_check.cancel()

    def _on_mission_state(self, m):
        self.mission_state = m.data

    def _on_order(self, m):
        self.mission_order = [s.color for s in m.stops]

    def _on_mission_event(self, kind, m):
        ev = {'kind': kind}
        if hasattr(m, 'color'):                       # DeliveryStop
            ev.update(color=m.color, number=int(m.number))
        else:                                         # String, JSON or plain text
            try:
                d = json.loads(m.data)
            except ValueError:
                d = None
            if isinstance(d, dict):
                ev.update({k: d.get(k) for k in ('color', 'number', 'reason')})
            else:
                ev['reason'] = m.data
        self.mission_event = (time.monotonic(), ev)

    def _mission_status(self):
        ev = None
        if self.mission_event:
            ev = dict(self.mission_event[1], age=round(time.monotonic() - self.mission_event[0], 1))
        return {'state': self.mission_state, 'order': self.mission_order, 'event': ev}

    def _on_boxes(self, m):
        self.boxes = [(h.color, h.x, h.y, h.width, h.height) for h in m.houses]
        self.boxes_time = time.monotonic()

    def _on_cam(self, m):
        now = time.monotonic()
        # only for a connected client that is keeping up
        if self.client is None or now - self.cam_time < 1.0 / CAM_HZ or not self.outq.empty():
            return
        self.cam_time = now
        import base64
        import cv2
        import numpy as np
        im = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return
        fx, fy = CAM_W / im.shape[1], CAM_H / im.shape[0]
        mean = float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
        im = cv2.resize(im, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode('.png', im & 0xFC, [cv2.IMWRITE_PNG_COMPRESSION, 4])
        if not ok:
            return
        fresh = now - self.boxes_time < 1.0
        boxes = [(c, x * fx, y * fy, w * fx, h * fy) for c, x, y, w, h in self.boxes] if fresh else []
        self._send((json.dumps({'t': 'cam', 'png': base64.b64encode(png.tobytes()).decode(),
                                'boxes': boxes, 'mean': round(mean, 1)}) + '\n').encode())

    def _on_sem(self, m):
        self.sem = m

    def _on_cmd_vel(self, m):
        self.last_twist = (time.monotonic(), bool(m.linear.x or m.angular.z))

    def _dead_man(self):
        t, moving = self.last_twist
        if moving and time.monotonic() - t > CMD_SILENCE_S:
            self.log.warn('cmd_vel went silent while moving: stopping the robot')
            for _ in range(3):
                self.pub.publish(self._Twist())
            self.last_twist = (time.monotonic(), False)

    def _on_arena(self, m):
        try:
            self.arena = (time.monotonic(), json.loads(m.data))
        except ValueError:
            pass

    def _on_map_status(self, m):
        try:
            self.map_status = (time.monotonic(), json.loads(m.data))
        except ValueError:
            pass

    def _auto_status(self):
        now = time.monotonic()
        a = self.arena[1] if self.arena and now - self.arena[0] < 3 else None
        s = self.map_status[1] if self.map_status and now - self.map_status[0] < 4 else None
        return {'poll': a and a.get('poll'), 'why': a and a.get('why'), 'mode': a and a.get('mode'),
                'view': a and a.get('view') and {k: (len(v) if isinstance(v, list) else v)
                                                 for k, v in a['view'].items()}, 'enabled': a and a.get('enabled'),
                # set only by delivery_nav's mission_node (absent with explore_node)
                'mission': a and a.get('mission'), 'order': a and a.get('order'),
                'explore': a and a.get('explore'),
                'map': s and {k: s.get(k) for k in ('state', 'reasons', 'stop', 'save_ok', 'elapsed')}}

    def _set_manual(self, on):
        if on != self.manual:
            self.manual = on
            self.manual_pub.publish(self._Bool(data=on))
            self.log.info('manual control %s' % ('ON' if on else 'OFF'))

    def _msg(self, text):
        self._send((json.dumps({'t': 'msg', 'text': text}) + '\n').encode())

    # ---- recording ----------------------------------------------------------
    @staticmethod
    def _free_mb():
        return shutil.disk_usage('/root/ros2_ws').free / 1e6

    def _record(self, on):
        try:
            with self.rec_lock:
                if on:
                    self._rec_start()
                else:
                    self._rec_stop('stopped by the client')
        except Exception as e:      # never let a recording failure kill the bridge
            self.log.error('record failed: %r' % e)
            self._msg('recording FAILED: %r' % e)

    def _rec_start(self):
        if self.rec is not None:
            return
        free = self._free_mb()
        if free < REC_MIN_FREE_MB:
            self._msg('NOT recording: only %.0f MB free on the Pi' % free)
            return
        os.makedirs(BAG_DIR, exist_ok=True)
        d = os.path.join(BAG_DIR, time.strftime('drive_%Y%m%d_%H%M%S'))
        logf = open(d + '.log', 'ab')
        proc = subprocess.Popen(['ros2', 'bag', 'record', '-o', d] + BAG_TOPICS,
                                stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True,
                                # SIGINT may be inherited as ignored; rosbag needs it
                                preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        self.rec = {'proc': proc, 'dir': d, 't0': time.monotonic()}
        self.log.info('recording to %s' % d)
        self._msg('recording to %s' % d)

    def _rec_stop(self, why):
        r = self.rec
        if r is None:
            return
        if r['proc'].poll() is None:
            # SIGINT lets rosbag write metadata.yaml; signal the whole group
            os.killpg(r['proc'].pid, signal.SIGINT)
            try:
                r['proc'].wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(r['proc'].pid, signal.SIGKILL)
        ok = os.path.exists(os.path.join(r['dir'], 'metadata.yaml'))
        self.rec, self.rec_status = None, None
        self.log.info('recording ended (%s): %s' % (why, r['dir']))
        self._msg('recording %s (%s): %s' % ('saved' if ok else 'ended WITHOUT metadata',
                                             why, r['dir']))

    def _rec_watch(self):
        while True:
            time.sleep(1.0)
            try:
                with self.rec_lock:
                    r = self.rec
                    if r is None:
                        continue
                    if r['proc'].poll() is not None:
                        self._rec_stop('recorder exited by itself, see %s.log' % r['dir'])
                        continue
                    free = self._free_mb()
                    if free < REC_STOP_FREE_MB:
                        self._rec_stop('disk almost full')
                        continue
                    mb = 0.0
                    if os.path.isdir(r['dir']):
                        mb = sum(e.stat().st_size for e in os.scandir(r['dir'])) / 1e6
                    self.rec_status = {'name': os.path.basename(r['dir']), 'mb': mb,
                                       's': time.monotonic() - r['t0'], 'free': free}
            except Exception as e:
                self.log.error('recording watch: %r' % e)

    def _reset_slam(self):
        """Clear the map by restarting slam_toolbox with the same params.

        Only the slam_toolbox process is replaced; the bringup, scan_normalizer
        and this bridge keep running (ros2 launch does not shut down when one of
        its nodes dies). The new node logs to ~/ros2_ws/slam_reset.log.
        """
        if not self.reset_lock.acquire(blocking=False):
            return
        try:
            from ament_index_python.packages import get_package_share_directory
            params = os.path.join(get_package_share_directory('slam_tools'),
                                  'config', 'slam_pi.yaml')
            self.log.info('reset requested: restarting slam_toolbox')
            sp = self.save_proc
            if sp is not None and sp.poll() is None:
                # don't kill SLAM under a map save the user just asked for
                self._msg('waiting for the map save to finish before clearing...')
                try:
                    sp.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
            self._msg('clearing map: restarting slam_toolbox...')
            subprocess.run(['pkill', '-INT', '-f', '[a]sync_slam_toolbox_node'])
            for _ in range(30):
                if subprocess.run(['pgrep', '-f', '[a]sync_slam_toolbox_node'],
                                  stdout=subprocess.DEVNULL).returncode != 0:
                    break
                time.sleep(0.1)
            else:
                subprocess.run(['pkill', '-9', '-f', '[a]sync_slam_toolbox_node'])
                time.sleep(0.3)
            with self.lock:
                self.map_payload = None
                self.map_times = []
            self._send(b'{"t":"reset"}\n')
            self.sem = None
            self.reset_pub.publish(self._Empty())
            logf = open(os.path.expanduser('~/ros2_ws/slam_reset.log'), 'ab')
            subprocess.Popen(['ros2', 'run', 'slam_toolbox', 'async_slam_toolbox_node',
                              '--ros-args', '-r', '__node:=slam_toolbox',
                              '--params-file', params, '-p', 'use_sim_time:=false'],
                             stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            self._msg('map cleared: slam_toolbox restarted (new map in a few seconds)')
        except Exception as e:      # never let a reset failure kill the bridge
            self.log.error('reset failed: %r' % e)
            self._msg('map reset FAILED: %r' % e)
        finally:
            self.reset_lock.release()

    def spin(self):
        try:
            self._rclpy.spin(self.node)
        except KeyboardInterrupt:
            pass
        finally:
            self.cmd = (0.0, 0.0)
            for _ in range(5):
                self.pub.publish(self._Twist())
                time.sleep(0.02)


def main():
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else PORT
    Bridge(port).spin()


if __name__ == '__main__':
    main()
