import sys, math, numpy as np
for name in sys.argv[1:]:
    a = np.load('/root/ros2_ws/replay/%s.npy' % name)
    if not len(a): print(name, 'EMPTY'); continue
    y = np.degrees(np.unwrap(a[:, 3])); t = a[:, 0] - a[0, 0]
    pts = ' '.join('%+.1f' % np.interp(tt, t, y) for tt in range(0, int(t[-1]) + 1, 15))
    print('%-14s n=%5d  yaw every 15 s: %s   FINAL %+.2f deg  xy %+.3f %+.3f' % (name, len(a), pts, y[-1], a[-1, 1], a[-1, 2]))
