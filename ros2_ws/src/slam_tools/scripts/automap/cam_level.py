"""Set the camera's gain/exposure once at startup so the cardboard walls look as bright as in
the room the house detector was tuned in (house_vision_tuned.yaml). Run in the ros2_humble
container after camera_node has locked its colors (auto_start.sh does this). The robot may be
anywhere in the arena; it does not need to move.

Why: the detector has fixed V (brightness) limits. Exposure 171 + gain 200 was right for the dark
room (cardboard V ~105) but in a bright room (2026-12-08) cardboard was V 222 and clipped, houses
were 2-3x over the limits and nothing was labeled. Measured there: exposure 83 + gain 150 ->
cardboard V 107 and purple detected. Exposure stays a multiple of 1/120 s (83 units of 100 us)
because shorter exposures show flicker bands from 60 Hz lights; brightness is tuned with gain.

    python3 cam_level.py [--target 105] [--dry]
Prints one line per step and a final "LEVEL ok exposure E gain G cardboard V" (or "LEVEL fail").
"""
import argparse
import subprocess
import time

import cv2
import numpy as np

EXPOSURES = (83, 166, 250, 333)      # 1/120 s steps: no flicker bands under 60 Hz light
GAIN_MIN, GAIN_MAX, GAIN_START = 60, 255, 150
SLOPE = 0.8                          # cardboard V per gain unit near the target (measured 2026-12-08)


def v4l2(*args):
    cmd = 'nsenter -t 1 -m v4l2-ctl -d /dev/video0 ' + ' '.join(args)
    return subprocess.run(['sh', '-c', cmd], capture_output=True, text=True).stdout


def setc(**kw):
    v4l2('-c ' + ','.join('%s=%d' % x for x in kw.items()))


def cardboard_v(bgr):
    """Median V of cardboard-colored pixels (the arena walls), else None if too few are visible."""
    h = cv2.cvtColor(cv2.GaussianBlur(cv2.resize(bgr, (320, 240)), (15, 15), 0), cv2.COLOR_BGR2HSV)
    m = (h[..., 0] >= 12) & (h[..., 0] <= 32) & (h[..., 1] >= 40) & (h[..., 1] <= 160) & (h[..., 2] >= 40)
    # clipped walls lose saturation and hue; count near-white pixels above the floor line as wall too
    clip = (h[..., 2] >= 240) & (h[..., 1] < 40)
    clip[150:] = False
    m |= clip
    return float(np.median(h[..., 2][m])) if m.mean() > 0.05 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=float, default=105.0)   # dark-room cardboard median V (runs 5, 7)
    ap.add_argument('--tol', type=float, default=8.0)
    ap.add_argument('--dry', action='store_true', help='measure only, change nothing')
    a = ap.parse_args()

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    rclpy.init()
    node = rclpy.create_node('cam_level')
    frames = []
    node.create_subscription(CompressedImage, '/camera/image/compressed',
                             lambda m: frames.append(bytes(m.data)), qos_profile_sensor_data)

    def measure(settle=1.2, k=3):
        end = time.time() + settle
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        frames.clear()
        end = time.time() + 4.0
        while len(frames) < k and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        vs = [cardboard_v(cv2.imdecode(np.frombuffer(f, np.uint8), 1)) for f in frames]
        vs = [v for v in vs if v is not None]
        return float(np.median(vs)) if vs else None

    v = measure(settle=0.5)
    print('start: %s cardboard V %s' % (v4l2('-C exposure_absolute,gain').replace('\n', ' '), v), flush=True)
    if a.dry:
        return
    if v is None:
        print('LEVEL fail: no camera frames or no cardboard in view; settings unchanged', flush=True)
        return
    ei, gain = 0, GAIN_START
    setc(exposure_auto=1)
    for step in range(12):
        setc(exposure_absolute=EXPOSURES[ei], gain=int(gain))
        v = measure()
        print('step %d: exposure %d gain %d -> cardboard V %s' % (step, EXPOSURES[ei], gain, v), flush=True)
        if v is None:
            continue
        if abs(v - a.target) <= a.tol:
            break
        # clipped walls read ~222-255 whatever the true level: take big steps down
        new = gain + (a.target - v) / SLOPE * (0.6 if v > 200 else 0.9)
        if new > GAIN_MAX and ei + 1 < len(EXPOSURES):
            ei, gain = ei + 1, GAIN_START          # too dark even at full gain: longer exposure
        elif new < GAIN_MIN and gain <= GAIN_MIN and ei > 0:
            ei, gain = ei - 1, GAIN_START          # too bright at minimum gain: shorter exposure
        else:
            gain = int(min(GAIN_MAX, max(GAIN_MIN, round(new))))
    ok = v is not None and abs(v - a.target) <= 2 * a.tol
    # camera_node or auto exposure can overwrite gain shortly after start: apply again and check
    for _ in range(3):
        setc(exposure_auto=1, exposure_absolute=EXPOSURES[ei], gain=int(gain))
        time.sleep(1.0)
    print('LEVEL %s exposure %d gain %d cardboard V %s (target %.0f); now: %s' % (
        'ok' if ok else 'fail', EXPOSURES[ei], gain, v, a.target,
        v4l2('-C exposure_absolute,gain').replace('\n', ' ')), flush=True)


if __name__ == '__main__':
    main()
