"""Test D: camera + LiDAR fusion (house_vision/fusion.py) on the simulated LDS-02 scans.

  python fusion_eval.py --data data/frames --tuned results/C/tune.json --out results/D

For every visible house box, fuse_box() gives a range and bearing from base_link. Compared
with the truth from the scene geometry:
  bearing ok    the fused direction points at the house (inside its angular extent, 2 deg slack)
  range error   fused range - true distance to the house along the fused direction
  picked        what the fused point lies on: house | wall (border/obstacle) | nothing
Boxes come from (a) the exact label (fusion alone) and (b) the tuned HSV detector (real use).
Variants: today's settings with the nominal camera geometry (what the robot uses), the same
with the true per-frame geometry (height, tilt, field of view), and a few setting changes.
Also counts LiDAR returns on each house vs distance.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import arena2 as A
import scoring as S

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'ros2_ws', 'src', 'house_vision'))
from house_vision.fusion import FusionSettings, Geometry, Scan, fuse_box  # noqa: E402

NOMINAL = Geometry(hfov_deg=50.0, camera_x=0.12, camera_y=-0.04, camera_z=0.105,
                   camera_yaw_deg=0.0, camera_tilt_deg=0.0, lidar_x=-0.032, lidar_y=0.0,
                   lidar_yaw_deg=180.0)
VARIANTS = {
    'today': {},
    'no_ground_check': {'ground_check': False},
    'gap_3cm': {'cluster_gap': 0.03},
    'gap_8cm': {'cluster_gap': 0.08},
    'inset_30': {'edge_inset': 0.30},
    'min_points_1': {'min_points': 1},
    'tol_25': {'ground_tolerance': 0.25},
}
_G = {}


def _init(d, cfg):
    _G['fs'] = S.FrameSet(d)
    sc = np.load(os.path.join(d, 'scans.npz'))
    _G['ranges'], _G['amin'], _G['owner'] = sc['ranges'], sc['angle_min'], sc['owner']
    _G['cfg'] = cfg


def true_geo(cond):
    g = copy.copy(NOMINAL)
    g.camera_z, g.camera_tilt_deg = cond['cam_z'], cond['tilt_deg']
    g.hfov_deg, g.camera_yaw_deg = cond['hfov_deg'], cond['cam_yaw_deg']
    return g


def judge(fused, house, objs, pose):
    """Compare a fused result with the house polygon (world)."""
    out = {'source': fused.source, 'points': fused.lidar_points}
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    # angular extent of the house from base_link
    angs = [math.atan2(*reversed(A.to_base(pose, p))) for p in house['poly']]
    lo, hi = min(angs), max(angs)
    b = fused.bearing_rad
    out['bearing_off_deg'] = round(math.degrees(max(lo - b, b - hi, 0)), 2)
    # truth along the fused bearing
    wd = np.array([[c * math.cos(b) - s * math.sin(b), s * math.cos(b) + c * math.sin(b)]])
    t, _ = A.ray_prism(np.array([x, y]), wd, house['poly'], -1, 1)
    true_r = float(t[0]) if np.isfinite(t[0]) else A.poly_dist((x, y), house['poly'])[0]
    out['true_range'] = round(true_r, 4)
    if fused.source == 'none' or not math.isfinite(fused.range_m):
        out['picked'] = 'none'
        return out
    out['range_err'] = round(fused.range_m - true_r, 4)
    wx = x + c * fused.x - s * fused.y
    wy = y + s * fused.x + c * fused.y
    best, kind = 1e9, 'nothing'
    for o in objs:
        if o['kind'] not in ('house', 'obstacle', 'wall'):
            continue
        dd = A.poly_dist((wx, wy), o['poly'])[0]
        if dd < best:
            best, kind = dd, ('house' if o['id'] == house['id'] else
                              ('other house' if o['kind'] == 'house' else 'wall'))
    out['picked'] = kind if best < 0.06 else 'nothing'
    return out


def _frame(i):
    fs, cfg = _G['fs'], _G['cfg']
    f = fs.frames[i]
    cond = fs.cond(f)
    scan = Scan(float(_G['amin'][i]), A.LIDAR_INC, [float(v) for v in _G['ranges'][i]])
    sid = str(f['scene'])
    objs = [dict(o, poly=np.array(o['poly'])) for o in fs.scenes[sid]['objects']]
    by_id = {o['id']: o for o in objs}
    owner = _G['owner'][i]
    _, lab = fs.load(f, small=False)
    pose = tuple(f['pose'])
    rec = []
    boxes = []
    for t in f['truth']:
        if t['kind'] != 'house' or t['px'] < S.MIN_HOUSE:
            continue
        ys, xs = np.nonzero(lab == t['id'])
        boxes.append(('label', t, (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))))
    if cfg:
        hsv = S.prep_hsv(fs.load(f)[0])
        lab_s = lab[::2, ::2]
        for color, x, y, w, h in S.hsv_detect(hsv, cfg):
            oid = S.owner_of(lab_s, x, y, w, h)
            t = next((t for t in f['truth'] if t['id'] == oid and t['kind'] == 'house'), None)
            if t is not None and t['color'] == color:
                boxes.append(('hsv', t, (2 * x, 2 * y, 2 * w, 2 * h)))
    for src, t, (x, y, w, h) in boxes:
        house = by_id[t['id']]
        base = dict(image=f['image'], box_src=src, color=t['color'], px=t['px'], hidden=t.get('hidden', 0),
                    cam_dist=t.get('cam_dist'), seq=f['seq'], target=f.get('target') == t['id'],
                    target_dist=f.get('target_dist'), approach=f.get('approach'),
                    lidar_hits=int((owner == t['id']).sum()), bottom_cut=y + h >= 478,
                    tilt=cond['tilt_deg'], hfov=cond['hfov_deg'], cam_z=cond['cam_z'])
        for geo_name, geo in (('nominal', NOMINAL), ('true', true_geo(cond))):
            for vname, over in VARIANTS.items():
                if geo_name == 'true' and vname != 'today':
                    continue
                st = FusionSettings(range_min=0.12, range_max=3.5)
                for k, v in over.items():
                    setattr(st, k, v)
                fused = fuse_box(x, y, w, h, scan, geo, st)
                rec.append(dict(base, geo=geo_name, variant=vname, **judge(fused, house, objs, pose)))
    return rec


def summarize(rows):
    def stats(sub):
        n = len(sub)
        if not n:
            return None
        lid = [r for r in sub if r['source'] == 'lidar']
        err = [abs(r['range_err']) for r in sub if 'range_err' in r]
        return {'n': n, 'lidar_share': round(len(lid) / n, 3),
                'picked_house': round(sum(r['picked'] == 'house' for r in sub) / n, 3),
                'picked_wall': round(sum(r['picked'] == 'wall' for r in sub) / n, 3),
                'picked_other_house': round(sum(r['picked'] == 'other house' for r in sub) / n, 3),
                'no_range': round(sum(r['picked'] == 'none' for r in sub) / n, 3),
                'bearing_ok': round(sum(r['bearing_off_deg'] <= 2 for r in sub) / n, 3),
                'range_err_median_cm': round(100 * float(np.median(err)), 1) if err else None,
                'range_err_p90_cm': round(100 * float(np.percentile(err, 90)), 1) if err else None,
                'within_2cm': round(sum(e <= 0.02 for e in err) / n, 3) if err else 0}

    out = {}
    for src in ('label', 'hsv'):
        for geo in ('nominal', 'true'):
            for v in VARIANTS:
                sub = [r for r in rows if r['box_src'] == src and r['geo'] == geo and r['variant'] == v]
                if sub:
                    out[f'{src}/{geo}/{v}'] = stats(sub)
    main = [r for r in rows if r['box_src'] == 'label' and r['geo'] == 'nominal' and r['variant'] == 'today']
    bins = {
        'by_dist': (lambda r: r['cam_dist'], [0, 0.3, 0.6, 1.0, 1.5, 3.0],
                    ['< 0.3 m', '0.3-0.6 m', '0.6-1.0 m', '1.0-1.5 m', '> 1.5 m']),
        'by_hidden': (lambda r: r['hidden'], [0, 0.01, 0.3, 0.7, 1.01],
                      ['fully seen', '1-30% hidden', '30-70% hidden', '> 70% hidden']),
        'by_tilt': (lambda r: r['tilt'], [-3.1, -1, 1, 4, 8.1], ['up 1-3', 'level', 'down 1-4', 'down 4-8']),
        'by_hfov': (lambda r: r['hfov'], [44, 49.5, 50.5, 59], ['< 50 deg', '50 deg (= assumed)', '> 50 deg']),
    }
    for name, (fn, edges, labels) in bins.items():
        out[name] = {}
        for geo in ('nominal', 'true'):
            sub = [r for r in rows if r['box_src'] == 'label' and r['geo'] == geo and r['variant'] == 'today']
            out[name][geo] = [[labels[k], stats([r for r in sub if edges[k] <= fn(r) < edges[k + 1]])]
                              for k in range(len(labels))]
    appr = [r for r in main if r['seq'] == 'approach' and r['target']]
    out['approach'] = [[d, stats([r for r in appr if abs(r['target_dist'] - d) < 1e-6])]
                       for d in A.APPROACH_D]
    out['approach_kind'] = {k: stats([r for r in appr if r['approach'] == k]) for k in ('face', 'corner')}
    # LiDAR returns on a house vs distance (all houses in view)
    pts = {}
    for r in main:
        b = round(min(r['cam_dist'], 2.6) * 4) / 4
        pts.setdefault(b, []).append(r['lidar_hits'])
    out['lidar_points_vs_dist'] = [[k, float(np.median(v)), len(v)] for k, v in sorted(pts.items())]
    out['errors_sample'] = [r for r in main if r['picked'] != 'house'][:60]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/frames')
    ap.add_argument('--tuned', default='results/C/tune.json')
    ap.add_argument('--out', default='results/D')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(a.tuned))['configs']['tuned'] if os.path.exists(a.tuned) else None
    fs = S.FrameSet(a.data)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.data, cfg)) as p:
        rows = [r for rs in p.imap(_frame, range(len(fs.frames)), chunksize=8) for r in rs]
    summ = summarize(rows)
    json.dump(summ, open(os.path.join(a.out, 'fusion.json'), 'w'), indent=1)
    with open(os.path.join(a.out, 'fusion_rows.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    for k, v in summ.items():
        if '/' in k and v:
            print(f"{k:32s} n {v['n']:5d} lidar {v['lidar_share']:.2f} house {v['picked_house']:.2f} "
                  f"wall {v['picked_wall']:.2f} bearing ok {v['bearing_ok']:.2f} "
                  f"err med {v['range_err_median_cm']} cm p90 {v['range_err_p90_cm']} cm")
    print(f'{len(rows)} rows in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
