"""WASD drive window with a live SLAM map, for the TurtleBot3 (ROS 2 Humble).

Run inside the ros2_humble container with X forwarded to the dev machine:

    operator/ros2_gui.sh ros2 run slam_tools wasd_drive

Controls (click the window so it has keyboard focus):
    W / S        forward / backward      (hold; release to stop)
    A / D        turn left / right       (hold; combine with W/S to arc)
    Shift        hold for 2x speed
    + / -        raise / lower the base speed
    Space        emergency stop (also clears all held keys)
    R            clear the driven-path trail
    M            save the current map to ~/ros2_ws/maps/map_<time>.{pgm,yaml}
    Esc / close  quit (robot is stopped)

Safety design: the window (Tk + map display) runs in a *child process*. The
parent process owns /cmd_vel and only forwards velocity commands it keeps
receiving from the child as a heartbeat. If the window freezes, the X / SSH
connection drops (Xlib then kills the child without any Python cleanup), or
focus is lost, the parent publishes zero velocity within WATCHDOG_S.
"""

import math
import multiprocessing as mp
import os
import subprocess
import threading
import time

WATCHDOG_S = 0.3      # parent stops the robot if no heartbeat for this long
PUBLISH_HZ = 20.0
GUI_TICK_MS = 50      # heartbeat / key-state period
MAP_REDRAW_MS = 250

# TurtleBot3 burger limits: 0.22 m/s, 2.84 rad/s
MAX_LIN = 0.22
MAX_ANG = 2.84
DEFAULT_LIN = 0.12
DEFAULT_ANG = 1.0


# --------------------------------------------------------------------------
# Parent: /cmd_vel publisher with watchdog
# --------------------------------------------------------------------------
def _cmd_vel_loop(conn, child):
    import rclpy
    from geometry_msgs.msg import Twist

    rclpy.init()
    node = rclpy.create_node('wasd_drive_cmd')
    pub = node.create_publisher(Twist, 'cmd_vel', 10)

    lin = ang = 0.0
    last_beat = 0.0
    period = 1.0 / PUBLISH_HZ
    stopped_sent = 0
    try:
        while child.is_alive():
            # drain everything the GUI sent since the last cycle
            while conn.poll():
                try:
                    lin, ang = conn.recv()
                    last_beat = time.monotonic()
                except (EOFError, OSError):
                    break
            if time.monotonic() - last_beat > WATCHDOG_S:
                lin = ang = 0.0
            msg = Twist()
            msg.linear.x = float(lin)
            msg.angular.z = float(ang)
            # publish continuously while moving; a few zeros after stopping,
            # then go quiet so other teleop tools can still be used
            if lin != 0.0 or ang != 0.0:
                pub.publish(msg)
                stopped_sent = 0
            elif stopped_sent < 5:
                pub.publish(msg)
                stopped_sent += 1
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            pub.publish(Twist())
            time.sleep(0.02)
        node.destroy_node()
        rclpy.shutdown()


# --------------------------------------------------------------------------
# Child: Tk window, key handling, map + pose display
# --------------------------------------------------------------------------
class _RosView:
    """Subscribes to /map, /scan and TF; the Tk loop reads the latest values."""

    def __init__(self):
        import rclpy
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
        from nav_msgs.msg import OccupancyGrid
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import BatteryState, LaserScan
        import tf2_ros

        rclpy.init()
        self.node = rclpy.create_node('wasd_drive_view')
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.lock = threading.Lock()
        self.map_msg = None
        self.map_seq = 0
        self.map_times = []
        self.scan_times = []
        self.odom_time = None
        self.battery_v = None
        self.node.create_subscription(Odometry, 'odom', self._on_odom, 10)
        self.node.create_subscription(BatteryState, 'battery_state', self._on_battery,
                                      qos_profile_sensor_data)
        self.node.create_subscription(OccupancyGrid, 'map', self._on_map, map_qos)
        self.node.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self.node)
        self._rclpy = rclpy
        threading.Thread(target=self._spin, daemon=True).start()

    def _spin(self):
        try:
            self._rclpy.spin(self.node)
        except Exception:
            pass

    def _on_map(self, msg):
        with self.lock:
            self.map_msg = msg
            self.map_seq += 1
            self.map_times.append(time.monotonic())
            self.map_times = self.map_times[-10:]

    def _on_odom(self, _msg):
        self.odom_time = time.monotonic()

    def _on_battery(self, msg):
        self.battery_v = msg.voltage

    def health(self):
        """List of problems that make driving / mapping impossible."""
        now = time.monotonic()
        probs = []
        if self.odom_time is None or now - self.odom_time > 1.0:
            probs.append('NO /odom - turtlebot3_ros (motor/odometry node) is not running or the '
                         'OpenCR stopped answering (low battery?). Robot cannot drive; map will not update.')
        if not self.scan_times or now - self.scan_times[-1] > 1.0:
            probs.append('NO /scan - lidar driver not running.')
        if self.map_msg is None:
            probs.append('NO /map - slam_toolbox not running.')
        return probs

    def _on_scan(self, _msg):
        now = time.monotonic()
        with self.lock:
            self.scan_times.append(now)
            self.scan_times = [t for t in self.scan_times if now - t < 2.0]

    def pose(self):
        """(x, y, yaw) of base_footprint in map, or None."""
        from rclpy.time import Time
        for base in ('base_footprint', 'base_link'):
            try:
                t = self.tf_buffer.lookup_transform('map', base, Time())
            except Exception:
                continue
            q = t.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            return t.transform.translation.x, t.transform.translation.y, yaw
        return None

    def stats(self):
        now = time.monotonic()
        with self.lock:
            scan_hz = len(self.scan_times) / 2.0
            mt = list(self.map_times)
        if len(mt) >= 2:
            dts = [b - a for a, b in zip(mt, mt[1:])]
            map_period = sum(dts) / len(dts)
        else:
            map_period = None
        map_age = (now - mt[-1]) if mt else None
        return scan_hz, map_period, map_age


MAP_MIN_BLOCK_PX = 4   # downsample the grid so one drawn block is at least this many px
MAP_COLORS = {1: '#ffffff', 2: '#000000'}   # free, occupied (unknown = background)
MAP_UNKNOWN = '#cdcdcd'


def _grid_to_runs(msg, out_w, out_h):
    """OccupancyGrid -> (runs, geom).

    The map is drawn as canvas rectangles, not a PhotoImage: over ssh -Y to an
    XWayland display, Tk blocks forever inside canvas.create_image() for any
    photo image (even 64x64), so images are unusable there. Cells are pooled
    into blocks of >= MAP_MIN_BLOCK_PX (occupied wins over free wins over
    unknown) and each row is run-length merged, so a map is a few hundred to a
    few thousand rectangles.

    runs: list of (x0, y0, x1, y1, color) in canvas px.
    geom: (scale px/cell, x_off, y_off, img_w, img_h), as used by to_px().
    """
    import numpy as np
    w, h = msg.info.width, msg.info.height
    data = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
    scale = min(out_w / w, out_h / h)
    img_w, img_h = max(1, int(w * scale)), max(1, int(h * scale))
    x_off, y_off = (out_w - img_w) // 2, (out_h - img_h) // 2

    f = max(1, math.ceil(MAP_MIN_BLOCK_PX / scale))
    bh, bw = math.ceil(h / f), math.ceil(w / f)
    pad = np.full((bh * f, bw * f), -1, dtype=np.int16)
    pad[:h, :w] = data
    blocks = pad.reshape(bh, f, bw, f)
    occ = (blocks >= 50).any(axis=(1, 3))
    free = ((blocks >= 0) & (blocks < 50)).any(axis=(1, 3))
    cls = np.where(occ, 2, np.where(free, 1, 0)).astype(np.int8)

    runs = []
    for r in range(bh):                       # r = block row, from map y = origin upward
        row = cls[r]
        y_top = img_h - min((r + 1) * f, h) * scale + y_off
        y_bot = img_h - r * f * scale + y_off
        edges = np.flatnonzero(np.diff(row)) + 1
        starts = np.concatenate(([0], edges))
        ends = np.concatenate((edges, [bw]))
        for c0, c1 in zip(starts, ends):
            v = int(row[c0])
            if v:
                runs.append((c0 * f * scale + x_off, y_top,
                             min(c1 * f, w) * scale + x_off, y_bot, MAP_COLORS[v]))
    return runs, (scale, x_off, y_off, img_w, img_h)


def _gui_main(conn):
    import tkinter as tk

    view = _RosView()

    root = tk.Tk()
    root.title('TurtleBot3 WASD drive + SLAM map')
    W, H = 720, 720
    canvas = tk.Canvas(root, width=W, height=H, bg='#808080', highlightthickness=0)
    canvas.pack(side=tk.TOP)
    alert = tk.Label(root, font=('sans', 11, 'bold'), fg='white', bg='#c0392b',
                     justify=tk.LEFT, anchor='w', wraplength=W)
    status = tk.Label(root, font=('monospace', 10), justify=tk.LEFT, anchor='w')
    status.pack(side=tk.TOP, fill=tk.X)
    help_lbl = tk.Label(root, font=('monospace', 9), fg='#444', anchor='w', justify=tk.LEFT,
                        text='W/S fwd/back  A/D turn  Shift 2x  +/- speed  '
                             'Space stop  R clear trail  M save map  Esc quit')
    help_lbl.pack(side=tk.TOP, fill=tk.X)

    held = set()             # currently held keys (lowercase keysyms)
    pending_release = {}     # key -> after() id; debounces X auto-repeat
    st = {'lin': DEFAULT_LIN, 'ang': DEFAULT_ANG, 'shift': False, 'msg': '',
          'map_info': None, 'geom': None, 'map_seq': -1, 'trail': [], 'focus': True}

    def flash(text):
        st['msg'] = text

    # --- keys -------------------------------------------------------------
    def norm(ev):
        return ev.keysym.lower()

    def on_press(ev):
        k = norm(ev)
        if k in ('shift_l', 'shift_r'):
            st['shift'] = True
            return
        if k in pending_release:              # auto-repeat: cancel the fake release
            root.after_cancel(pending_release.pop(k))
        if k in ('w', 'a', 's', 'd'):
            held.add(k)
        elif k == 'space':
            held.clear()
            flash('STOP')
        elif k in ('plus', 'equal', 'kp_add'):
            st['lin'] = min(MAX_LIN, round(st['lin'] + 0.02, 3))
            st['ang'] = min(MAX_ANG, round(st['ang'] + 0.2, 2))
        elif k in ('minus', 'kp_subtract', 'underscore'):
            st['lin'] = max(0.02, round(st['lin'] - 0.02, 3))
            st['ang'] = max(0.2, round(st['ang'] - 0.2, 2))
        elif k == 'r':
            st['trail'].clear()
        elif k == 'm':
            save_map()
        elif k == 'escape':
            root.destroy()

    def on_release(ev):
        k = norm(ev)
        if k in ('shift_l', 'shift_r'):
            st['shift'] = False
            return
        if k in held:
            def really_release(k=k):
                pending_release.pop(k, None)
                held.discard(k)
            pending_release[k] = root.after(40, really_release)

    def on_focus_out(_ev):
        held.clear()
        st['shift'] = False
        st['focus'] = False

    def on_focus_in(_ev):
        st['focus'] = True

    root.bind('<KeyPress>', on_press)
    root.bind('<KeyRelease>', on_release)
    root.bind('<FocusOut>', on_focus_out)
    root.bind('<FocusIn>', on_focus_in)

    def save_map():
        d = os.path.expanduser('~/ros2_ws/maps')
        os.makedirs(d, exist_ok=True)
        name = os.path.join(d, time.strftime('map_%Y%m%d_%H%M%S'))
        subprocess.Popen(['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', name,
                          '--ros-args', '-p', 'map_subscribe_transient_local:=true'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        flash('saving ' + name + '.{pgm,yaml}')

    # --- velocity heartbeat -------------------------------------------------
    def command():
        boost = 2.0 if st['shift'] else 1.0
        lin = ang = 0.0
        if 'w' in held:
            lin += st['lin']
        if 's' in held:
            lin -= st['lin']
        if 'a' in held:
            ang += st['ang']
        if 'd' in held:
            ang -= st['ang']
        lin = max(-MAX_LIN, min(MAX_LIN, lin * boost))
        ang = max(-MAX_ANG, min(MAX_ANG, ang * boost))
        return lin, ang

    def tick():
        lin, ang = command()
        try:
            conn.send((lin, ang))
        except (BrokenPipeError, OSError):
            root.destroy()
            return
        scan_hz, map_period, map_age = view.stats()
        pose = view.pose()
        ps = 'pose  x=%+.2f y=%+.2f yaw=%+4.0f°' % (pose[0], pose[1], math.degrees(pose[2])) \
            if pose else 'pose  (no map->base_footprint TF yet)'
        mp_s = ('%.2f s' % map_period) if map_period else '--'
        ma_s = ('%.1f s ago' % map_age) if map_age is not None else 'none yet'
        m = view.map_msg
        size = ('%dx%d @ %.3f m' % (m.info.width, m.info.height, m.info.resolution)) if m else '--'
        probs = view.health()
        if not st['focus']:
            probs.insert(0, 'Window not focused - click on it to drive.')
        if probs:
            alert.config(text='\n'.join(probs))
            alert.pack(side=tk.TOP, fill=tk.X, before=status)
        else:
            alert.pack_forget()
        keys = ' '.join(k.upper() for k in sorted(held)) or '-'
        bv = view.battery_v
        bat = ('battery %.2f V%s' % (bv, '  LOW' if bv < 11.0 else '')) if bv else 'battery --'
        status.config(text=(
            'keys  %-8s cmd lin=%+.2f m/s ang=%+.2f rad/s   base %.2f m/s %.1f rad/s%s\n'
            '%s   %s\nscan  %.1f Hz   map every %s (last %s)   grid %s\n%s') % (
            keys, lin, ang, st['lin'], st['ang'], '  [2x]' if st['shift'] else '',
            ps, bat, scan_hz, mp_s, ma_s, size, st['msg']))
        root.after(GUI_TICK_MS, tick)

    # --- map drawing ----------------------------------------------------------
    def to_px(x, y):
        info, (scale, xo, yo, _iw, ih) = st['map_info'], st['geom']
        res = info.resolution
        cx = (x - info.origin.position.x) / res * scale + xo
        cy = ih - (y - info.origin.position.y) / res * scale + yo
        return cx, cy

    def redraw():
        m = view.map_msg
        if m is not None and view.map_seq != st['map_seq']:
            # map changed (~1 Hz): rebuild the 'map' items only
            st['map_seq'] = view.map_seq
            runs, st['geom'] = _grid_to_runs(m, W, H)
            st['map_info'] = m.info
            _s, xo, yo, iw, ih = st['geom']
            canvas.delete('map')
            canvas.create_rectangle(xo, yo, xo + iw, yo + ih, fill=MAP_UNKNOWN, width=0,
                                    tags='map')
            for x0, y0, x1, y1, col in runs:
                canvas.create_rectangle(x0, y0, x1, y1, fill=col, width=0, tags='map')
            canvas.tag_lower('map')
        canvas.delete('robot')
        if st['geom'] is not None:
            m = st['map_info']
            pose = view.pose()
            if pose:
                x, y, yaw = pose
                tr = st['trail']
                if not tr or math.hypot(tr[-1][0] - x, tr[-1][1] - y) > 0.03:
                    tr.append((x, y))
                    del tr[:-2000]
                if len(tr) >= 2:
                    pts = [c for p in tr for c in to_px(*p)]
                    canvas.create_line(*pts, fill='#1f77b4', width=2, tags='robot')
                cx, cy = to_px(x, y)
                r = max(6.0, 0.105 / m.resolution * st['geom'][0])  # burger radius ~0.105 m
                canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline='#d62728', width=2,
                                   tags='robot')
                canvas.create_line(cx, cy, cx + 2 * r * math.cos(yaw), cy - 2 * r * math.sin(yaw),
                                   fill='#d62728', width=3, arrow=tk.LAST, tags='robot')
        else:
            canvas.create_text(W / 2, H / 2, fill='white', font=('sans', 14), tags='robot',
                               text='waiting for /map from slam_toolbox...\n'
                                    '(ros2 launch slam_tools slam.launch.py)')
        root.after(MAP_REDRAW_MS, redraw)

    root.after(GUI_TICK_MS, tick)
    root.after(100, redraw)
    root.focus_force()
    root.mainloop()
    try:
        conn.send((0.0, 0.0))
    except Exception:
        pass


def main():
    ctx = mp.get_context('spawn')   # child gets its own fresh rclpy
    parent_conn, child_conn = ctx.Pipe()
    child = ctx.Process(target=_gui_main, args=(child_conn,), daemon=True)
    child.start()
    _cmd_vel_loop(parent_conn, child)
    child.join(timeout=1.0)


if __name__ == '__main__':
    main()
