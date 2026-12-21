#!/usr/bin/python3
"""Live TurtleBot3 battery ticker: a small always-on-top window on the dev machine.

    operator/battery_ticker.py &

Use /usr/bin/python3 (the shebang). Miniconda's Tk has no Xft, so it only has the
bitmap "fixed" font and the text renders tiny.

Opens one ssh session to the Pi and runs slam_tools/scripts/battery_stream.py in
the ros2_humble container. That script reads /battery_state when turtlebot3_ros
is running, and the OpenCR serial port directly when it is not. The window shows
volts and percent, colored by whether the voltage is OK to drive (>= 12.0 V), and
a graph of percent over time. Readings are appended to
~/.local/share/turtlebot_battery.csv, and the last 6 h are reloaded at startup.

The big number and graph line are a rolling median of the last 5 readings, because
single serial reads dip by ~0.2 V now and then. Raw readings are faint dots.

Env: PI (default ubuntu@172.20.10.13), TB_PW (robot password for a non-interactive login; leave unset to use ssh keys),
TB_SCALE (UI scale; defaults to screen width / 1600, for HiDPI XWayland).
"""
import math
import os
import queue
import statistics
import subprocess
import tempfile
import threading
import time
import tkinter as tk

PI = os.environ.get('PI', 'ubuntu@172.20.10.13')
PW = os.environ.get('TB_PW', '')
LOG = os.path.expanduser('~/.local/share/turtlebot_battery.csv')
REMOTE = ('docker exec -i ros2_humble bash -c "source /opt/ros/humble/setup.bash && exec python3 -u '
          '/root/ros2_ws/src/slam_tools/scripts/battery_stream.py --stdin-watch"')
DRIVE_V, LOW_V = 12.0, 11.5
SPANS = [('10 min', 600), ('1 h', 3600), ('6 h', 6 * 3600), ('all', None)]

BG, FG, DIM, GRID = '#1e1f24', '#e8e8ea', '#8b8d96', '#33353d'
GREEN, AMBER, RED, LINE = '#4cc38a', '#e5a50a', '#e5484d', '#6ea8fe'


def reader(q, stop):
    """Run ssh, push (t, v, p, src) tuples or ('status', text). Reconnects."""
    fd, askpass = tempfile.mkstemp(prefix='tb_askpass_', suffix='.sh')
    os.write(fd, b'#!/bin/sh\nprintf "%s\\n" "$TB_PW"\n')
    os.close(fd)
    os.chmod(askpass, 0o700)
    env = dict(os.environ)
    if PW:
        env.update(SSH_ASKPASS=askpass, SSH_ASKPASS_REQUIRE='force')
    try:
        while not stop.is_set():
            q.put(('status', 'connecting to %s ...' % PI))
            proc = subprocess.Popen(
                ['ssh', '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2',
                 '-o', 'ConnectTimeout=8', PI, REMOTE],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env, text=True, start_new_session=True)
            q.put(('proc', proc))
            for line in proc.stdout:
                parts = line.split()
                if len(parts) != 4:
                    continue
                try:
                    q.put((float(parts[0]), float(parts[1]), float(parts[2]), parts[3]))
                except ValueError:
                    pass
            proc.wait()
            if not stop.is_set():
                q.put(('status', 'disconnected, retrying in 3 s'))
                stop.wait(3)
    finally:
        os.unlink(askpass)


class Ticker:
    def __init__(self, root):
        self.root, self.hist, self.last = root, [], None
        self.span_i, self.proc = 0, None
        self.load_log()
        root.title('TurtleBot battery')
        root.configure(bg=BG)
        k = float(os.environ.get('TB_SCALE') or max(1.0, root.winfo_screenwidth() / 1600))
        self.k = k
        root.tk.call('tk', 'scaling', 1.333 * k)
        try:
            root.attributes('-type', 'dialog')  # floats in KDE/tiling WMs instead of maximizing
        except tk.TclError:
            pass
        root.attributes('-topmost', True)
        root.geometry('%dx%d' % (440 * k, 300 * k))
        root.minsize(int(300 * k), int(220 * k))

        top = tk.Frame(root, bg=BG)
        top.pack(fill='x', padx=12, pady=(10, 0))
        self.big = tk.Label(top, text='--.-- V', font=('Sans', 26, 'bold'), bg=BG, fg=FG)
        self.big.pack(side='left')
        self.pct = tk.Label(top, text='--%', font=('Sans', 20), bg=BG, fg=FG)
        self.pct.pack(side='left', padx=(14, 0))
        self.badge = tk.Label(top, text='', font=('Sans', 10, 'bold'), bg=BG, fg=BG, padx=6)
        self.badge.pack(side='right')
        self.status = tk.Label(root, text='starting', font=('Sans', 9), bg=BG, fg=DIM, anchor='w')
        self.status.pack(fill='x', padx=12)

        self.cv = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.cv.pack(fill='both', expand=True, padx=6, pady=(4, 2))
        self.cv.bind('<Configure>', lambda e: self.draw())
        self.span_btn = tk.Label(root, text='', font=('Sans', 9), bg=BG, fg=DIM, cursor='hand2')
        self.span_btn.pack(anchor='e', padx=12, pady=(0, 6))
        self.span_btn.bind('<Button-1>', self.cycle_span)
        self.set_span_text()

        self.q, self.stop = queue.Queue(), threading.Event()
        threading.Thread(target=reader, args=(self.q, self.stop), daemon=True).start()
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.poll()

    def load_log(self):
        cutoff = time.time() - 6 * 3600
        try:
            with open(LOG) as f:
                for line in f:
                    t, v, p = (float(x) for x in line.split(',')[:3])
                    if t >= cutoff:
                        self.hist.append((t, v, p))
        except (OSError, ValueError):
            pass

    def smooth(self, i, n=5):
        win = self.hist[max(0, i - n + 1):i + 1]
        v = statistics.median(x[1] for x in win)
        ps = [x[2] for x in win if not math.isnan(x[2])]
        return v, (statistics.median(ps) if ps else float('nan'))

    def cycle_span(self, _e=None):
        self.span_i = (self.span_i + 1) % len(SPANS)
        self.set_span_text()
        self.draw()

    def set_span_text(self):
        self.span_btn.config(text='window: %s  (click to change)' % SPANS[self.span_i][0])

    def poll(self):
        changed = False
        while True:
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                break
            if item[0] == 'proc':
                self.proc = item[1]
            elif item[0] == 'status':
                self.status.config(text=item[1])
            else:
                t, v, p, src = item
                if math.isnan(v):
                    self.status.config(text={'no_response': 'OpenCR not answering',
                                             'waiting': 'turtlebot3_ros up, no /battery_state yet'}
                                       .get(src, src))
                    continue
                self.hist.append((t, v, p))
                rv, rp = self.smooth(len(self.hist) - 1)
                self.last = (t, rv, rp, src)
                changed = True
                try:
                    os.makedirs(os.path.dirname(LOG), exist_ok=True)
                    with open(LOG, 'a') as f:
                        f.write('%.1f,%.2f,%.2f,%s\n' % (t, v, p, src))
                except OSError:
                    pass
        if self.last:
            t, v, p, src = self.last
            age = time.time() - t
            col = GREEN if v >= DRIVE_V else AMBER if v >= LOW_V else RED
            self.big.config(text='%.2f V' % v, fg=col if age < 10 else DIM)
            self.pct.config(text='--%' if math.isnan(p) else '%.0f%%' % p)
            self.badge.config(text='OK TO DRIVE' if v >= DRIVE_V else 'LOW' if v >= LOW_V else 'TOO LOW',
                              bg=col)
            how = '/battery_state' if src == 'ros' else 'OpenCR serial (stack stopped)'
            self.status.config(text='%s · %s' % (how, 'updated %.0f s ago' % age if age >= 3 else 'live')
                               + ('  STALE' if age >= 10 else ''))
        if changed:
            self.draw()
        self.root.after(250, self.poll)

    def draw(self):
        cv = self.cv
        cv.delete('all')
        w, h = cv.winfo_width(), cv.winfo_height()
        if w < 50 or h < 50:
            return
        L, R, T, B = 34 * self.k, 8 * self.k, 6 * self.k, 18 * self.k
        pw, ph = w - L - R, h - T - B
        span = SPANS[self.span_i][1]
        pts = [(t, p, self.smooth(i)[1]) for i, (t, v, p) in enumerate(self.hist)
               if not math.isnan(p)]
        now = time.time()
        t1 = now
        t0 = now - span if span else (pts[0][0] if pts else now - 60)
        t0 = min(t0, t1 - 60)
        pts = [x for x in pts if x[0] >= t0]

        for pct in (0, 25, 50, 75, 100):
            y = T + ph * (1 - pct / 100)
            cv.create_line(L, y, L + pw, y, fill=GRID)
            cv.create_text(L - 4, y, text='%d%%' % pct, anchor='e', fill=DIM, font=('Sans', 8))
        for frac, anchor in ((0, 'w'), (0.5, 'center'), (1, 'e')):
            ago = (t1 - t0) * (1 - frac)
            lab = 'now' if ago < 1 else ('-%.0f min' % (ago / 60) if ago < 5400 else '-%.1f h' % (ago / 3600))
            cv.create_text(L + pw * frac, h - 4, text=lab, anchor=anchor, fill=DIM, font=('Sans', 8))
        if not pts:
            cv.create_text(L + pw / 2, T + ph / 2, text='waiting for data', fill=DIM)
            return
        X = lambda t: L + pw * (t - t0) / (t1 - t0)
        Y = lambda p: T + ph * (1 - max(0, min(100, p)) / 100)
        r = 1.5 * self.k
        for t, p, _ in pts:
            cv.create_oval(X(t) - r, Y(p) - r, X(t) + r, Y(p) + r, fill=GRID, outline='')
        xy = []
        for t, _, sp in pts:
            xy += [X(t), Y(sp)]
        if len(xy) >= 4:
            cv.create_line(*xy, fill=LINE, width=2 * self.k)
        d = 3 * self.k
        cv.create_oval(xy[-2] - d, xy[-1] - d, xy[-2] + d, xy[-1] + d, fill=LINE, outline='')

    def close(self):
        self.stop.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    Ticker(root)
    root.mainloop()
