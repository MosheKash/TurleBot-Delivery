"""HSV statistics of house / cardboard pixels in a rendered set (exact labels).

  python color_stats.py DATA_DIR [--max 400] [--json OUT.json]
Prints per class (house colors, cardboard walls, floor): median and 5-95 % range of OpenCV
H (0-179, circular around 0 for red), S, V. Used to compare with the real camera
(2026-11-12 lab blocks: red H 178 S 219 V 122, blue H 105 S 255 V 66, yellow H 21 S 174 V 137).
"""
import argparse
import json
import os

import cv2
import numpy as np


def class_pixels(data, frames, max_frames):
    scenes = data['scenes']
    out = {}
    for f in frames[:max_frames]:
        bgr = cv2.imread(os.path.join(DIR, f['image']))
        lab = cv2.imread(os.path.join(DIR, f['image'][:-4] + '_label.png'), cv2.IMREAD_GRAYSCALE)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lab = lab.ravel()
        objs = {o['id']: o for o in scenes[str(f['scene'])]['objects']}
        for oid in np.unique(lab):
            if oid == 0:
                name = 'floor/room'
            else:
                o = objs[int(oid)]
                name = o['color'] if o['kind'] == 'house' else (
                    'cardboard' if o['color'] == 'cardboard' else 'clutter_' + o['color'])
            px = hsv[lab == oid]
            if len(px) > 4000:
                px = px[np.random.default_rng(0).choice(len(px), 4000, replace=False)]
            out.setdefault(name, []).append(px)
    return {k: np.concatenate(v) for k, v in out.items()}


def circ_stats(h):
    """Hue median / range with red's wrap at 180: shift so the data does not straddle 0."""
    shift = 90 if np.mean((h < 30) | (h > 150)) > 0.5 else 0
    hs = (h.astype(int) + shift) % 180
    q = np.percentile(hs, [5, 50, 95])
    return [float((v - shift) % 180) for v in q]


def main():
    global DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--max', type=int, default=400)
    ap.add_argument('--json')
    a = ap.parse_args()
    DIR = a.data
    data = json.load(open(os.path.join(a.data, 'scenes.json')))
    frames = data['frames']
    step = max(1, len(frames) // a.max)
    px = class_pixels(data, frames[::step], a.max)
    res = {}
    print(f'{"class":18s} {"n":>8s}   H 5/50/95        S 5/50/95        V 5/50/95')
    for k in sorted(px, key=lambda k: -len(px[k])):
        p = px[k]
        hq = circ_stats(p[:, 0])
        sq = np.percentile(p[:, 1], [5, 50, 95]).tolist()
        vq = np.percentile(p[:, 2], [5, 50, 95]).tolist()
        res[k] = {'n': int(len(p)), 'h': hq, 's': sq, 'v': vq}
        print(f'{k:18s} {len(p):8d}   {hq[0]:4.0f} {hq[1]:4.0f} {hq[2]:4.0f}   '
              f'{sq[0]:4.0f} {sq[1]:4.0f} {sq[2]:4.0f}   {vq[0]:4.0f} {vq[1]:4.0f} {vq[2]:4.0f}')
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
