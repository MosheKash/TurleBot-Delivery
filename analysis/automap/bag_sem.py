"""Rosbag2 sqlite3 -> npz for offline semantic-map replays, no ROS needed.

    python bag_sem.py bag.db3 out.npz
Keeps: /odom poses, map->odom TF, /tf_static base_link->scan frame, /scan_fixed ranges,
/vision/houses boxes, the last /map before each change (all maps), /semantic_map/houses JSON,
/slam/map_status JSON.
"""
import json
import math
import sqlite3
import struct
import sys

import numpy as np


class R:
    def __init__(s, b):
        s.b, s.p = b, 4

    def al(s, n):
        s.p = 4 + -(-(s.p - 4) // n) * n

    def g(s, f, n):
        s.al(n)
        v = struct.unpack_from('<' + f, s.b, s.p)[0]
        s.p += n
        return v

    def u(s): return s.g('I', 4)
    def i(s): return s.g('i', 4)
    def f(s): return s.g('f', 4)
    def d(s): return s.g('d', 8)

    def s(s_):
        n = s_.u()
        v = s_.b[s_.p:s_.p + n - 1].decode()
        s_.p += n
        return v

    def hdr(s):
        a = s.i(); b = s.u()
        return a + b * 1e-9, s.s()

    def arr(s, t, n):
        k = s.u()
        if k:
            s.al(n)
        v = np.frombuffer(s.b, t, k, s.p).copy()
        s.p += k * n
        return v


def yaw(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main(db_path, out):
    db = sqlite3.connect(db_path)
    T = dict(db.execute('select id,name from topics'))
    odom, m2o, static, scans, scan_meta, dets, maps, sem, status = [], [], {}, [], [], [], [], [], []
    for tid, ts, b in db.execute('select topic_id,timestamp,data from messages order by timestamp'):
        n, c, rt = T[tid], R(b), ts * 1e-9
        if n == '/odom':
            h, _ = c.hdr(); c.s()
            x, y, _z = c.d(), c.d(), c.d()
            q = [c.d() for _ in range(4)]
            odom.append((h, x, y, yaw(*q)))
        elif n in ('/tf', '/tf_static'):
            for _ in range(c.u()):
                h, parent = c.hdr(); child = c.s()
                tr = [c.d() for _ in range(7)]
                if n == '/tf_static':
                    static[(parent, child)] = (tr[0], tr[1], yaw(*tr[3:]))
                elif parent == 'map' and child == 'odom':
                    m2o.append((h, tr[0], tr[1], yaw(*tr[3:])))
        elif n == '/scan_fixed':
            h, fr = c.hdr()
            v = [c.f() for _ in range(7)]       # angle_min max inc time_inc scan_time range_min max
            r = c.arr('<f4', 4)
            scan_meta.append((h, v[0], v[2], v[5], v[6])); scans.append(r)
            scan_frame = fr
        elif n == '/vision/houses':
            h, _ = c.hdr()
            for _ in range(c.u()):
                col = c.s(); conf = c.f(); x, y, w, hh = c.i(), c.i(), c.i(), c.i()
                c.f(); c.f(); c.f()
                c.d(); c.d(); c.d(); c.s()
                dets.append((h, col, x, y, w, hh, conf))
            dets.append((h, '', -1, -1, -1, -1, 0.0))    # frame marker (also for empty frames)
        elif n == '/map':
            h, _ = c.hdr()
            c.i(); c.u()                                   # map_load_time
            res = c.f(); w, hgt = c.u(), c.u()
            ox, oy = c.d(), c.d()
            [c.d() for _ in range(5)]
            data = c.arr('<i1', 1)
            maps.append((h, res, w, hgt, ox, oy, data.reshape(hgt, w)))
        elif n == '/semantic_map/houses':
            sem.append((rt, c.s()))
        elif n == '/slam/map_status':
            status.append((rt, c.s()))
    last = maps[-1] if maps else (0, 0, 0, 0, 0, 0, np.zeros((0, 0), np.int8))
    print('odom', len(odom), 'm2o', len(m2o), 'scans', len(scans), 'frame', scan_frame, 'det frames',
          sum(1 for d in dets if d[1] == ''), 'boxes', sum(1 for d in dets if d[1]), 'maps', len(maps))
    print('static', {k: v for k, v in static.items()})
    np.savez_compressed(out, odom=np.array(odom), m2o=np.array(m2o) if m2o else np.zeros((0, 4)),
                        scan_meta=np.array(scan_meta), scans=np.array(scans, dtype=object),
                        dets=np.array(dets, dtype=object), map_res=last[1], map_origin=(last[4], last[5]),
                        map=last[6], map_t=np.array([m[0] for m in maps]),
                        static=json.dumps({'%s>%s' % k: v for k, v in static.items()}),
                        scan_frame=scan_frame, sem=np.array(sem, dtype=object),
                        status=np.array(status, dtype=object))


if __name__ == '__main__':
    main(*sys.argv[1:3])   # /map is often not recorded: use the saved map (.pgm/.yaml) instead
