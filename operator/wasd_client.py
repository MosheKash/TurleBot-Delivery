#!/usr/bin/env python3
"""WASD drive window + live SLAM map, running natively on the dev machine.

Talks to `ros2 run slam_tools wasd_bridge` on the robot over TCP (port 8765),
so no ROS and no X forwarding are needed here. Standard library only; use the
system python for good Tk fonts:

    /usr/bin/python3 operator/wasd_client.py            # tries the Pi's known .13 addresses
    /usr/bin/python3 operator/wasd_client.py 192.168.137.13     # or host:port

Controls (click the window so it has keyboard focus):
    W / S   forward / backward (hold)      A / D   turn left / right (hold)
    Shift   2x speed    + / -  base speed  Space   stop
    R       clear trail M      save map on the Pi (~/ros2_ws/maps/)
    Record button: start / stop a rosbag of the drive on the Pi
    N       clear the SLAM map and start a new one (asks first; also a button)
    Esc     quit
Map view (full SLAM resolution; one map cell = 1 image pixel before zoom):
    mouse wheel  zoom about the cursor     left-drag  pan
    F            fit whole map (default)   C          toggle follow-robot

Safety: commands are sent at 20 Hz only while the Tk loop is alive (heartbeat)
and the window has focus; the bridge stops the robot 0.3 s after commands stop.
"""

import base64
import json
import math
import socket
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
import zlib

PORT = 8765
HOSTS = ['192.168.137.13', '172.20.10.13', '10.40.8.13']
SEND_HZ = 20.0
HEARTBEAT_S = 0.25      # sender sends zero if the Tk loop hasn't ticked this recently
CAM_W, CAM_H = 320, 240          # preview size the bridge sends, shown at 2x
CAM_COLORS = {'red': '#ff5050', 'green': '#50ff50', 'blue': '#6090ff', 'purple': '#e060ff'}
GUI_TICK_MS = 50
MAX_LIN, MAX_ANG = 0.22, 2.84
DEFAULT_LIN, DEFAULT_ANG = 0.12, 1.0
W, H = 900, 760            # initial canvas size; the window is resizable
# class byte -> color: house red/green/blue/purple, wall or obstacle, occupied but not
# labeled yet, free, unknown (the bridge's protocol)
COLORS = [(255, 0, 0), (0, 190, 0), (30, 80, 255), (170, 0, 220), (139, 90, 43), (0, 0, 0),
          (254, 254, 254), (205, 205, 205)]
CHANNELS = [bytes([c[i] for c in COLORS] + [128] * (256 - len(COLORS))) for i in range(3)]


def ppm(cls, w, h):
    rgb = bytearray(3 * len(cls))
    for i in range(3):
        rgb[i::3] = cls.translate(CHANNELS[i])
    return b'P6 %d %d 255\n' % (w, h) + bytes(rgb)

# zoom levels in screen px per map cell; < 1 is min-pooled so walls survive
ZOOMS = [1 / 8, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32]


def pool_min(cls, w, h, q):
    """Downsample a class grid by q with min() (walls win), pure Python."""
    rows = [cls[r * w:(r + 1) * w] for r in range(h)]
    out_rows = []
    for r0 in range(0, h, q):
        grp = rows[r0:r0 + q]
        row = bytes(map(min, *grp)) if len(grp) > 1 else grp[0]
        cols = [row[i::q] for i in range(q)]
        n = len(cols[0])
        cols = [c + b'\x07' * (n - len(c)) for c in cols]
        out_rows.append(bytes(map(min, *cols)) if q > 1 else row)
    return b''.join(out_rows), (w + q - 1) // q, len(out_rows)


class Link:
    """TCP connection to wasd_bridge with automatic reconnect."""

    def __init__(self, hosts):
        self.hosts = hosts
        self.host = None
        self.sock = None
        self.lock = threading.Lock()
        self.state = None            # latest 'state' message
        self.state_time = None
        self.map = None              # latest 'map' message
        self.map_seq = 0
        self.cam = None              # (arrival time, latest 'cam' message)
        self.reset_seq = 0           # bumped when the bridge says SLAM was reset
        self.msg = ''
        self.cmd = (0.0, 0.0)
        self.beat = 0.0
        self.pending = []            # extra lines to send (e.g. save)
        threading.Thread(target=self._conn_loop, daemon=True).start()
        threading.Thread(target=self._send_loop, daemon=True).start()

    def connected(self):
        return self.sock is not None

    def _connect(self):
        for h in self.hosts:
            host, _, port = h.partition(':')
            try:
                s = socket.create_connection((host, int(port or PORT)), timeout=1.5)
            except OSError:
                continue
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(3.0)
            self.host = h
            return s
        return None

    def _conn_loop(self):
        while True:
            s = self._connect()
            if s is None:
                time.sleep(1.0)
                continue
            self.sock = s
            buf = b''
            try:
                while True:
                    try:
                        chunk = s.recv(65536)
                    except socket.timeout:
                        if self.state_time and time.monotonic() - self.state_time > 3.0:
                            break        # bridge went silent
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b'\n' in buf:
                        line, buf = buf.split(b'\n', 1)
                        self._handle(line)
            except OSError:
                pass
            self.sock = None
            self.state = None
            try:
                s.close()
            except OSError:
                pass
            time.sleep(0.5)

    def _handle(self, line):
        try:
            m = json.loads(line)
        except ValueError:
            return
        t = m.get('t')
        if t == 'state':
            self.state, self.state_time = m, time.monotonic()
        elif t == 'map':
            self.map = m
            self.map_seq += 1
        elif t == 'cam':
            self.cam = (time.monotonic(), m)
        elif t == 'reset':
            self.map = None
            self.reset_seq += 1
        elif t == 'msg':
            self.msg = m.get('text', '')

    def _send_loop(self):
        period = 1.0 / SEND_HZ
        while True:
            s = self.sock
            if s is not None:
                lin, ang = self.cmd
                if time.monotonic() - self.beat > HEARTBEAT_S:
                    lin = ang = 0.0          # GUI frozen: never keep driving
                lines = [json.dumps({'lin': lin, 'ang': ang})]
                with self.lock:
                    lines += self.pending
                    self.pending = []
                try:
                    s.sendall(('\n'.join(lines) + '\n').encode())
                except OSError:
                    pass                     # conn loop notices and reconnects
            time.sleep(period)

    def send_cmd(self, cmd):
        with self.lock:
            self.pending.append(json.dumps(cmd))


def mission_line(mi):
    """One status line from the bridge's optional "mission" field (delivery_nav), or ''."""
    if not isinstance(mi, dict):
        return ''
    state, order, ev = mi.get('state'), mi.get('order'), mi.get('event')
    if state is None and order is None and not ev:
        return ''
    if order is None:
        o = '--'
    else:
        o = ' > '.join(map(str, order)) or 'none'
    text = 'mission  %s   order %s' % (state or '--', o)
    if isinstance(ev, dict):
        what = str(ev.get('color') or '?')
        if isinstance(ev.get('number'), int) and ev['number'] >= 0:
            what += ' #%d' % ev['number']
        if ev.get('kind') == 'failed':
            what = 'FAILED %s%s' % (what, (': %s' % ev['reason']) if ev.get('reason') else '')
        else:
            what = 'delivered ' + what
        age = ev.get('age')
        text += '   last: %s%s' % (what, (' (%.0f s ago)' % age) if isinstance(age, (int, float)) else '')
    return text[:160]


def main():
    hosts = sys.argv[1:] or HOSTS
    link = Link(hosts)

    root = tk.Tk()
    root.title('TurtleBot3 WASD drive + SLAM map')
    top = tk.Frame(root)
    top.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    canvas = tk.Canvas(top, width=W, height=H, bg='#808080', highlightthickness=0)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    cam = tk.Canvas(top, width=CAM_W * 2, height=CAM_H * 2 + 36, bg='#202020', highlightthickness=0)
    cam.pack(side=tk.RIGHT, fill=tk.Y)
    alert = tk.Label(root, font=('sans', 11, 'bold'), fg='white', bg='#c0392b',
                     justify=tk.LEFT, anchor='w', wraplength=W)
    phase = tk.Label(root, font=('sans', 15, 'bold'), fg='white', bg='#555', anchor='w', padx=8)
    phase.pack(side=tk.TOP, fill=tk.X)
    status = tk.Label(root, font=('monospace', 10), justify=tk.LEFT, anchor='w')
    status.pack(side=tk.TOP, fill=tk.X)
    bar = tk.Frame(root)
    bar.pack(side=tk.TOP, fill=tk.X)
    tk.Label(bar, font=('monospace', 9), fg='#444', anchor='w', justify=tk.LEFT,
             text='W/S fwd/back  A/D turn  Shift 2x  +/- speed  Space stop  R clear trail  '
                  'M save map  N clear SLAM  Esc quit  |  wheel zoom  drag pan  F fit  C follow'
             ).pack(side=tk.LEFT, fill=tk.X, expand=True)
    clear_btn = tk.Button(bar, text='Clear SLAM map', takefocus=0)
    clear_btn.pack(side=tk.RIGHT, padx=4, pady=2)
    rec_btn = tk.Button(bar, text='● Record', takefocus=0, fg='#c0392b', width=26)
    rec_btn.pack(side=tk.RIGHT, padx=4, pady=2)

    held = set()
    pending_release = {}
    st = {'lin': DEFAULT_LIN, 'ang': DEFAULT_ANG, 'shift': False, 'focus': True,
          'map_seq': -1, 'trail': [], 'flash': ''}
    # view: zoom = screen px per cell, (cu, cv) = map image coords at canvas centre
    view = {'zoom': 1.0, 'cu': 0.0, 'cv': 0.0, 'fit': True, 'follow': False,
            'dirty': True, 'drag': None}
    mp = {'m': None, 'cls': None, 'base': None, 'pooled': {}, 'disp': None}

    def clear_slam(_ev=None):
        held.clear()                           # stop while the dialog is up
        if not link.connected():
            st['flash'] = 'not connected; cannot clear the map'
            return
        if messagebox.askyesno('Clear SLAM map',
                               'Discard the current map and restart SLAM from the '
                               "robot's current position?\n\n(Press M first to save it.)",
                               icon='warning', parent=root):
            link.send_cmd({'cmd': 'reset'})
            st['flash'] = 'map reset requested'
        root.focus_force()

    clear_btn.config(command=clear_slam)

    def toggle_record():
        s = link.state
        if not link.connected() or s is None:
            st['flash'] = 'not connected; cannot record'
            return
        on = not s.get('rec')
        link.send_cmd({'cmd': 'record', 'on': on})
        link.msg = 'recording start requested' if on else 'stopping recording...'

    rec_btn.config(command=toggle_record)
    auto_btn = tk.Button(bar, text='Manual control', takefocus=0, width=22, state=tk.DISABLED)
    auto_btn.pack(side=tk.RIGHT, padx=4, pady=2)

    def resume_auto():
        held.clear()
        link.send_cmd({'cmd': 'auto'})
        st['flash'] = 'self-driving allowed'

    auto_btn.config(command=resume_auto)
    map_btn = tk.Button(bar, text='Start auto-mapping', takefocus=0, fg='#1a5fb4')
    map_btn.pack(side=tk.RIGHT, padx=4, pady=2)

    def start_mapping():
        held.clear()
        s_ = link.state
        a = (s_ or {}).get('auto') or {}
        if not a.get('enabled'):
            messagebox.showinfo('Auto-mapping', 'The exploration node is not running (or not enabled) on the Pi.', parent=root)
        elif messagebox.askyesno('Auto-mapping', 'The robot will DRIVE BY ITSELF.\n\nArena closed, people clear, '
                                 'and someone ready at the power switch?\n\nAny drive key or Space stops it.',
                                 icon='warning', parent=root):
            link.send_cmd({'cmd': 'explore'})
            st['flash'] = 'auto-mapping requested'
        root.focus_force()

    map_btn.config(command=start_mapping)

    # --- keys -------------------------------------------------------------
    def on_press(ev):
        k = ev.keysym.lower()
        if k in ('shift_l', 'shift_r'):
            st['shift'] = True
            return
        if k in pending_release:              # X auto-repeat: cancel the fake release
            root.after_cancel(pending_release.pop(k))
        if k in ('w', 'a', 's', 'd'):
            held.add(k)
        elif k == 'space':
            held.clear()
            link.send_cmd({'cmd': 'stop'})
            st['flash'] = 'STOP (manual control)'
        elif k in ('plus', 'equal', 'kp_add'):
            st['lin'] = min(MAX_LIN, round(st['lin'] + 0.02, 3))
            st['ang'] = min(MAX_ANG, round(st['ang'] + 0.2, 2))
        elif k in ('minus', 'kp_subtract', 'underscore'):
            st['lin'] = max(0.02, round(st['lin'] - 0.02, 3))
            st['ang'] = max(0.2, round(st['ang'] - 0.2, 2))
        elif k == 'r':
            st['trail'].clear()
        elif k == 'f':
            view['fit'], view['follow'], view['dirty'] = True, False, True
        elif k == 'c':
            view['follow'] = not view['follow']
            view['fit'] = False
            view['dirty'] = True
            st['flash'] = 'follow robot ' + ('ON' if view['follow'] else 'OFF')
        elif k == 'm':
            link.send_cmd({'cmd': 'save'})
            st['flash'] = 'save requested'
        elif k == 'n':
            root.after_idle(clear_slam)
        elif k == 'escape':
            root.destroy()

    def on_release(ev):
        k = ev.keysym.lower()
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
        return (max(-MAX_LIN, min(MAX_LIN, lin * boost)),
                max(-MAX_ANG, min(MAX_ANG, ang * boost)))

    # --- map ----------------------------------------------------------------
    def cw():
        return max(50, canvas.winfo_width())

    def ch():
        return max(50, canvas.winfo_height())

    def load_map(m):
        cls = zlib.decompress(base64.b64decode(m['grid']))
        w, h = m['w'], m['h']
        base = tk.PhotoImage(data=ppm(cls, w, h), format='PPM')
        mp.update(m=m, cls=cls, base=base, pooled={})
        view['dirty'] = True

    def fit():
        m = mp['m']
        zs = [z for z in ZOOMS if m['w'] * z <= cw() and m['h'] * z <= ch()]
        view['zoom'] = zs[-1] if zs else ZOOMS[0]
        view['cu'], view['cv'] = m['w'] / 2, m['h'] / 2

    def world_to_uv(x, y):
        m = mp['m']
        return (x - m['ox']) / m['res'], m['h'] - (y - m['oy']) / m['res']

    def uv_to_screen(u, v):
        z = view['zoom']
        return (u - view['cu']) * z + cw() / 2, (v - view['cv']) * z + ch() / 2

    def screen_to_uv(px, py):
        z = view['zoom']
        return (px - cw() / 2) / z + view['cu'], (py - ch() / 2) / z + view['cv']

    def render_map():
        """Crop the visible part of the full-res image and zoom it to the canvas."""
        m = mp['m']
        if view['fit']:
            fit()
        z = view['zoom']
        if z >= 1:
            k, src, sw, sh, q = int(round(z)), mp['base'], m['w'], m['h'], 1
        else:
            q = int(round(1 / z))
            if q not in mp['pooled']:
                pcls, pw, ph = pool_min(mp['cls'], m['w'], m['h'], q)
                mp['pooled'][q] = (tk.PhotoImage(
                    data=ppm(pcls, pw, ph), format='PPM'),
                    pw, ph)
            src, sw, sh = mp['pooled'][q]
            k = 1
        # visible region in source-image pixels
        u0, v0 = screen_to_uv(0, 0)
        u1, v1 = screen_to_uv(cw(), ch())
        x0, y0 = max(0, int(u0 / q)), max(0, int(v0 / q))
        x1, y1 = min(sw, int(u1 / q) + 2), min(sh, int(v1 / q) + 2)
        canvas.delete('map')
        if x1 <= x0 or y1 <= y0:
            return
        disp = tk.PhotoImage()
        disp.tk.call(disp, 'copy', src, '-from', x0, y0, x1, y1, '-zoom', k, k)
        mp['disp'] = disp
        sx, sy = uv_to_screen(x0 * q, y0 * q)
        canvas.create_image(int(round(sx)), int(round(sy)), image=disp, anchor='nw', tags='map')
        canvas.tag_lower('map')

    def draw_robot(pose):
        canvas.delete('robot')
        if mp['m'] is None:
            canvas.create_text(cw() / 2, ch() / 2, fill='white', font=('sans', 14), tags='robot',
                               text='waiting for /map from the robot...')
            return
        if not pose:
            return
        x, y, yaw = pose
        tr = st['trail']
        if not tr or math.hypot(tr[-1][0] - x, tr[-1][1] - y) > 0.02:
            tr.append((x, y))
            del tr[:-3000]
        if len(tr) >= 2:
            pts = [c for p in tr for c in uv_to_screen(*world_to_uv(*p))]
            canvas.create_line(*pts, fill='#1f77b4', width=2, tags='robot')
        cx, cy = uv_to_screen(*world_to_uv(x, y))
        rr = max(5.0, 0.105 / mp['m']['res'] * view['zoom'])      # burger radius ~0.105 m
        canvas.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline='#d62728', width=2,
                           tags='robot')
        canvas.create_line(cx, cy, cx + 2 * rr * math.cos(yaw), cy - 2 * rr * math.sin(yaw),
                           fill='#d62728', width=3, arrow=tk.LAST, tags='robot')

    # --- mouse: wheel zoom about the cursor, drag to pan ---------------------
    def zoom_at(px, py, step):
        if mp['m'] is None:
            return
        u, v = screen_to_uv(px, py)
        cur = view['zoom']
        i = min(range(len(ZOOMS)), key=lambda j: abs(ZOOMS[j] - cur))
        i = max(0, min(len(ZOOMS) - 1, i + step))
        view['zoom'] = ZOOMS[i]
        view['fit'] = False
        # keep (u, v) under the cursor
        view['cu'] = u - (px - cw() / 2) / view['zoom']
        view['cv'] = v - (py - ch() / 2) / view['zoom']
        view['dirty'] = True

    canvas.bind('<Button-4>', lambda e: zoom_at(e.x, e.y, +1))
    canvas.bind('<Button-5>', lambda e: zoom_at(e.x, e.y, -1))
    canvas.bind('<MouseWheel>', lambda e: zoom_at(e.x, e.y, +1 if e.delta > 0 else -1))

    def drag_start(e):
        view['drag'] = (e.x, e.y, view['cu'], view['cv'])
        canvas.focus_set()

    def drag_move(e):
        if view['drag'] is None:
            return
        x0, y0, cu, cv = view['drag']
        view['cu'] = cu - (e.x - x0) / view['zoom']
        view['cv'] = cv - (e.y - y0) / view['zoom']
        view['fit'] = view['follow'] = False
        view['dirty'] = True

    canvas.bind('<ButtonPress-1>', drag_start)
    canvas.bind('<B1-Motion>', drag_move)
    canvas.bind('<ButtonRelease-1>', lambda e: view.update(drag=None))
    canvas.bind('<Configure>', lambda e: view.update(dirty=True))

    # --- main tick ------------------------------------------------------------
    def draw_cam():
        got = link.cam
        if got is None or st.get('cam_t') == got[0]:
            if st.get('cam_t') and time.monotonic() - st['cam_t'] > 3.0:
                cam.itemconfig('cap', text='camera: no new frame for %.0f s' % (time.monotonic() - st['cam_t']),
                               fill='#ff6b6b')
            return
        st['cam_t'], m = got
        try:
            small = tk.PhotoImage(data=m['png'], format='PNG')
        except tk.TclError:
            return
        st['cam_img'] = img = small.zoom(2)
        cam.delete('all')
        cam.create_image(0, 0, image=img, anchor='nw')
        for c, x, y, w, h in m.get('boxes', []):
            col = CAM_COLORS.get(c, 'yellow')
            cam.create_rectangle(2 * x, 2 * y, 2 * (x + w), 2 * (y + h), outline=col, width=3)
            cam.create_text(2 * x + 4, max(10, 2 * y - 8), text=c, anchor='w', fill=col, font=('sans', 11, 'bold'))
        v = m.get('mean', 0)
        cam.create_text(8, 2 * CAM_H + 18, anchor='w', tags='cap', font=('sans', 11, 'bold'),
                        fill='#ff6b6b' if v < 70 else '#8be28b',
                        text='camera  mean brightness %.0f/255%s' % (v, '  (dark)' if v < 70 else ''))

    def draw_phase():
        s_ = link.state if link.connected() else None
        a = (s_ or {}).get('auto') or {}
        m_, v = a.get('map') or {}, a.get('view') or {}
        poll, ms = a.get('poll'), m_.get('state')
        frozen = ms == 'frozen'
        mis = a.get('mission')      # only set when delivery_nav's mission_node drives
        if s_ is None:
            t, c = 'not connected', '#555'
        elif frozen and mis and mis not in ('mapping', 'stopped_mapping') and (poll == 'active' or mis != 'idle'):
            order = ' > '.join(a.get('order') or []) or 'none'
            t, c = 'DELIVERY: %s, order %s' % (mis.replace('_', ' '), order), \
                '#b9770e' if mis == 'stopped' else '#1f618d'
        elif frozen and poll != 'active':
            t, c = ('DONE: map frozen and saved, ready for orders.' if m_.get('save_ok') is not False else
                    'DONE: map frozen, ready for orders (map file save FAILED).'), '#1e8449'
        elif ms in ('stopping', 'freezing', 'verifying', 'saving'):
            t, c = 'MAP COMPLETE: freezing and saving, robot stands still (about 10-30 s). Do not stop it.', '#b9770e'
        elif frozen and poll == 'active':
            t, c = 'MAP FROZEN: driving to look at houses (up to 3 min), %s viewed so far' % v.get('viewed', 0), '#1f618d'
        elif poll == 'active':
            t, c = 'MAPPING: ' + ('; '.join(map(str, m_.get('reasons') or [])) or 'all done, checking'), '#1f618d'
        elif ms == 'failed' or poll == 'failed':
            t, c = 'STOPPED WITHOUT FINISHING: %s' % (a.get('why') or 'map supervisor gave up; Clear SLAM map to retry'), '#c0392b'
        else:
            t, c = 'idle (%s %s)' % (poll, a.get('why') or ''), '#555'
        phase.config(text=t[:130], bg=c)

    def tick():
        draw_cam()
        draw_phase()
        lin, ang = command() if st['focus'] else (0.0, 0.0)
        link.cmd = (lin, ang)
        link.beat = time.monotonic()

        if link.reset_seq != st.get('reset_seq', 0):
            st['reset_seq'] = link.reset_seq
            st['map_seq'] = link.map_seq
            st['trail'].clear()
            canvas.delete('map')
            mp.update(m=None, cls=None, base=None, pooled={}, disp=None)
            view.update(fit=True, follow=False, dirty=True)
        if link.map is not None and link.map_seq != st['map_seq']:
            st['map_seq'] = link.map_seq
            load_map(link.map)
        s = link.state
        pose = s['pose'] if s else None
        if view['follow'] and pose and mp['m'] is not None:
            u, v = world_to_uv(pose[0], pose[1])
            if abs(u - view['cu']) * view['zoom'] > 2 or abs(v - view['cv']) * view['zoom'] > 2:
                view['cu'], view['cv'], view['dirty'] = u, v, True
        if view['dirty'] and mp['m'] is not None:
            view['dirty'] = False
            render_map()
        draw_robot(pose)

        probs = []
        if not link.connected():
            probs.append('NOT CONNECTED to wasd_bridge on %s:%d - is '
                         '`ros2 run slam_tools wasd_bridge` running on the Pi?'
                         % ('/'.join(hosts), PORT))   # host[:port]
        elif s is None:
            probs.append('connected, waiting for robot state...')
        else:
            if s['odom_age'] is None or s['odom_age'] > 1.0:
                probs.append('NO /odom - turtlebot3_ros not running or OpenCR not answering '
                             '(battery?). Robot cannot drive; map will not update.')
            if s['scan_hz'] < 1.0:
                probs.append('NO /scan - lidar driver not running.')
            if s['map_age'] is None or s['map_age'] > 5.0:
                probs.append('NO recent /map - slam_toolbox not running?')
        if not st['focus']:
            probs.insert(0, 'Window not focused - click on it to drive.')
        if probs:
            alert.config(text='\n'.join(probs))
            alert.pack(side=tk.TOP, fill=tk.X, before=status)
        else:
            alert.pack_forget()

        rec = s.get('rec') if s else None
        if rec:
            rec_btn.config(text='■ Stop  %d:%02d  %.0f MB' % (rec['s'] // 60, rec['s'] % 60, rec['mb']),
                           bg='#c0392b', fg='white')
        else:
            rec_btn.config(text='● Record', bg='#d9d9d9', fg='#c0392b')

        if s and s.get('manual'):
            auto_btn.config(text='MANUAL - allow self-driving', state=tk.NORMAL)
        else:
            auto_btn.config(text='Self-driving allowed', state=tk.DISABLED)

        keys = ' '.join(k.upper() for k in sorted(held)) or '-'
        if s:
            p = s['pose']
            ps = ('pose  x=%+.2f y=%+.2f yaw=%+4.0f°' % (p[0], p[1], math.degrees(p[2]))
                  if p else 'pose  (no map->base_footprint TF yet)')
            bv = s['bat']
            bat = ('battery %.2f V%s' % (bv, '  LOW' if bv < 11.5 else '')) if bv else 'battery --'
            mp_s = '%.2f s' % s['map_period'] if s['map_period'] else '--'
            ma_s = '%.1f s ago' % s['map_age'] if s['map_age'] is not None else 'none yet'
            line2 = '%s   %s\nscan  %.1f Hz   map every %s (last %s)' % (
                ps, bat, s['scan_hz'], mp_s, ma_s)
        else:
            line2 = '\n'
        m = link.map
        grid = ('%dx%d @ %.1f cm  view %s px/cell%s' % (
            m['w'], m['h'], m['res'] * 100,
            ('%g' % view['zoom']) if view['zoom'] >= 1 else '1/%d' % round(1 / view['zoom']),
            ' (fit)' if view['fit'] else ' (follow)' if view['follow'] else '')) if m else '--'
        au = (s or {}).get('auto') or {}
        mp_ = au.get('map') or {}
        if au.get('poll') or mp_:
            line2 += '\nauto  %s %s  map %s%s' % (au.get('poll'), au.get('why') or au.get('mode') or '', mp_.get('state'),
                                             ('  ' + '; '.join(map(str, mp_.get('reasons') or []))[:110]) if mp_.get('reasons') else '')
        ml = mission_line((s or {}).get('mission'))
        if ml:
            line2 += '\n' + ml
        status.config(text='keys  %-8s cmd lin=%+.2f ang=%+.2f   base %.2f m/s %.1f rad/s%s   '
                           '[%s]\n%s   grid %s\n%s' % (
                               keys, lin, ang, st['lin'], st['ang'],
                               '  [2x]' if st['shift'] else '',
                               link.host if link.connected() else 'offline',
                               line2, grid, link.msg or st['flash']))
        root.after(GUI_TICK_MS, tick)

    root.after(GUI_TICK_MS, tick)
    root.focus_force()
    try:
        root.mainloop()
    finally:
        link.cmd = (0.0, 0.0)
        link.beat = 0.0
        time.sleep(0.15)          # let the sender push a final zero


if __name__ == '__main__':
    main()
