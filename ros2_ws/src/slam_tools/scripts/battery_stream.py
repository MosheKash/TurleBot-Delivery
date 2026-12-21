#!/usr/bin/env python3
"""Stream TurtleBot3 battery readings to stdout, about once a second.

    python3 -u battery_stream.py [--stdin-watch]

Each line is "<epoch> <volts> <percent|nan> <source>". The source is "ros" when
turtlebot3_ros is running (it subscribes to /battery_state). Otherwise it is
"serial", and the script reads the OpenCR directly with opencr_voltage.py,
because nothing else holds /dev/ttyACM0 then. It is used by operator/battery_ticker.py
on the dev machine. With --stdin-watch (run via `docker exec -i`), it exits when
stdin closes, i.e. when the ssh session ends. It kills older copies of itself at start.
"""
import math
import os
import struct
import subprocess
import sys
import termios
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opencr_voltage as oc  # noqa: E402

ADDR_PERCENT = 46  # OpenCR control table: battery_percentage, int32, 0.01 %


def node_running():
    return subprocess.run(['pgrep', '-f', '[t]urtlebot3_ros'],
                          stdout=subprocess.DEVNULL).returncode == 0


def serial_read():
    try:
        fd = os.open('/dev/ttyACM0', os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError:
        return None, None
    try:
        a = termios.tcgetattr(fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B1000000
        termios.tcsetattr(fd, termios.TCSANOW, a)
        time.sleep(0.05)
        v = oc.read_reg(fd, oc.ADDR, 4)
        p = oc.read_reg(fd, ADDR_PERCENT, 4)
        v = struct.unpack('<i', v)[0] * 0.01 if v else None
        p = struct.unpack('<i', p)[0] * 0.01 if p else None
        if p is not None and not 0 <= p <= 100:
            p = None
        return v, p
    finally:
        os.close(fd)


def emit(v, p, src):
    p = float('nan') if p is None else p
    print('%.3f %.3f %.2f %s' % (time.time(), v, p, src), flush=True)


def exit_on_stdin_eof():
    # docker exec does not kill its process when the ssh client goes away, but it
    # does close stdin. The ticker keeps stdin open, so EOF means the viewer is gone.
    import threading

    def watch():
        try:
            while sys.stdin.read(4096):
                pass
        except Exception:
            pass
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()


def kill_older_instances():
    # Two readers on /dev/ttyACM0 garble each other's replies. Match only the python
    # process: the PID namespace is the host's, so a looser pattern also hits the
    # host-side `docker exec ... battery_stream.py` client of our own session.
    me = os.getpid()
    out = subprocess.run(['pgrep', '-f', r'^python3 (-u )?\S*[b]attery_stream\.py'], stdout=subprocess.PIPE, text=True).stdout
    for pid in out.split():
        if int(pid) != me and int(pid) != os.getppid():
            try:
                os.kill(int(pid), 9)
            except OSError:
                pass


def main():
    if '--stdin-watch' in sys.argv:
        exit_on_stdin_eof()
    kill_older_instances()
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import BatteryState

    rclpy.init()
    node = rclpy.create_node('battery_stream')
    latest = {}

    def cb(msg):
        latest['v'], latest['p'], latest['t'] = msg.voltage, msg.percentage, time.time()

    node.create_subscription(BatteryState, '/battery_state', cb, qos_profile_sensor_data)
    last_emit = 0.0
    try:
        while rclpy.ok():  # rclpy turns SIGINT/SIGTERM into shutdown, so check it
            if node_running():
                rclpy.spin_once(node, timeout_sec=0.2)
                now = time.time()
                if now - last_emit >= 1.0 and now - latest.get('t', 0) < 3.0:
                    p = latest['p']
                    emit(latest['v'], None if math.isnan(p) else p, 'ros')
                    last_emit = now
                elif now - last_emit >= 3.0:
                    print('%.3f nan nan waiting' % now, flush=True)  # node up, no msgs yet
                    last_emit = now
            else:
                v, p = serial_read()
                if v is None:
                    print('%.3f nan nan no_response' % time.time(), flush=True)
                else:
                    emit(v, p, 'serial')
                time.sleep(2.0)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
