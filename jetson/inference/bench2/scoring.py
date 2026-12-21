"""Shared scoring for the vision tests (B, C, D): detections vs the exact rendered labels.

Everything runs at 320x240 (the HSV detector's process_width), labels shrunk with nearest.
A detection box belongs to the object that owns most of its pixels (0 = floor/room).
Per visible house (>= MIN_HOUSE pixels at full size):
  found   a detection on it with the right color
  wrong   detections on it, none with the right color (would deliver to the wrong house)
  missed  no detection on it
False alarm: a detection owned by something that is not a house (cardboard wall, obstacle,
clutter outside the arena, floor/room).
"""
import json
import os

import cv2
import numpy as np

SW, SH = 320, 240
MIN_HOUSE = 500                 # full-resolution pixels
ARENA_COLORS = ['red', 'green', 'blue', 'purple']


class FrameSet:
    def __init__(self, path):
        self.dir = path
        d = json.load(open(os.path.join(path, 'scenes.json')))
        self.frames = d['frames']
        self.scenes = d['scenes']
        self.objs = {sid: {o['id']: o for o in s['objects']} for sid, s in d['scenes'].items()}

    def cond(self, f):
        return dict(self.scenes[str(f['scene'])]['cond'], **(f.get('cond_over') or {}))

    def load(self, f, small=True):
        bgr = cv2.imread(os.path.join(self.dir, f['image']))
        lab = cv2.imread(os.path.join(self.dir, f['image'][:-4] + '_label.png'), cv2.IMREAD_GRAYSCALE)
        if small:
            bgr = cv2.resize(bgr, (SW, SH), interpolation=cv2.INTER_AREA)
            lab = cv2.resize(lab, (SW, SH), interpolation=cv2.INTER_NEAREST)
        return bgr, lab

    def object(self, f, oid):
        return self.objs[str(f['scene'])].get(int(oid))


def owner_of(lab, x, y, w, h):
    ids, cnt = np.unique(lab[y:y + h, x:x + w], return_counts=True)
    return int(ids[cnt.argmax()])


def score_frame(fs, f, lab, dets):
    """dets: [(color, x, y, w, h)] in 320x240 pixels. Returns (house records, false records)."""
    hit = {}
    false = []
    for color, x, y, w, h in dets:
        oid = owner_of(lab, x, y, w, h)
        o = fs.object(f, oid) if oid else None
        if o is not None and o['kind'] == 'house':
            hit.setdefault(oid, []).append(color)
        else:
            kind = 'floor/room' if o is None else ('cardboard' if o['color'] == 'cardboard' else 'clutter')
            false.append({'image': f['image'], 'kind': kind, 'owner_color': o['color'] if o else '',
                          'color': color, 'box': [x, y, w, h], 'bottom': y + h})
    houses = []
    for t in f['truth']:
        if t['kind'] != 'house' or t['px'] < MIN_HOUSE:
            continue
        got = hit.get(t['id'], [])
        res = 'missed' if not got else ('found' if t['color'] in got else 'wrong')
        houses.append({'image': f['image'], 'scene': f['scene'], 'color': t['color'], 'px': t['px'],
                       'hidden': t.get('hidden', 0), 'cam_dist': t.get('cam_dist'),
                       'seq': f['seq'], 'target': f.get('target') == t['id'],
                       'target_dist': f.get('target_dist'), 'result': res,
                       'pred': got[0] if got and t['color'] not in got else (t['color'] if got else '')})
    return houses, false


def totals(houses, false):
    out = {k: sum(h['result'] == k for h in houses) for k in ('found', 'wrong', 'missed')}
    out['houses'] = len(houses)
    out['false'] = len(false)
    for k in ('cardboard', 'clutter', 'floor/room'):
        out['false_' + k.replace('/', '_')] = sum(x['kind'] == k for x in false)
    out['score'] = out['found'] - 2 * out['wrong'] - out['false']
    return out


def confusion(houses, colors=ARENA_COLORS):
    """rows = true color, columns = detected color + 'missed'."""
    cols = list(colors) + ['missed']
    m = {c: {k: 0 for k in cols} for c in colors}
    for h in houses:
        if h['color'] not in m:
            continue
        k = 'missed' if h['result'] == 'missed' else h['pred']
        m[h['color']][k if k in cols else 'missed'] += 1
    return m


def by_bins(houses, key, edges, labels=None):
    """[(label, found, n)] binned by a numeric field."""
    out = []
    for i in range(len(edges) - 1):
        sub = [h for h in houses if h.get(key) is not None and edges[i] <= h[key] < edges[i + 1]]
        lab = labels[i] if labels else f'{edges[i]}-{edges[i + 1]}'
        out.append([lab, sum(h['result'] == 'found' for h in sub), len(sub)])
    return out


# ---- HSV detection on a precomputed small HSV image (same logic as house_vision) ---------

def prep_hsv(bgr_small, blur=5):
    if blur:
        bgr_small = cv2.GaussianBlur(bgr_small, (blur, blur), 0)
    return cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)


def color_mask(hsv, spec):
    out = np.zeros(hsv.shape[:2], np.uint8)
    hue = spec['hue']
    for i in range(0, len(hue), 2):
        out |= cv2.inRange(hsv, (hue[i], spec['s_min'], spec['v_min']), (hue[i + 1], 255, 255))
    return out


KERNEL = np.ones((5, 5), np.uint8)


def hsv_detect(hsv, cfg):
    """cfg: {'colors': {name: {hue, s_min, v_min}}, min_area_frac, min_fill, aspect_min,
    aspect_max, horizon_frac}. Same steps as house_vision.hsv_detector.HsvDetector.detect."""
    mh, mw = hsv.shape[:2]
    found = []
    for name, spec in cfg['colors'].items():
        mask = color_mask(hsv, spec)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
            if cv2.contourArea(c) < cfg['min_area_frac'] * mh * mw:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if np.count_nonzero(mask[y:y + h, x:x + w]) / float(w * h) < cfg['min_fill']:
                continue
            if not cfg['aspect_min'] <= w / float(h) <= cfg['aspect_max']:
                continue
            if cfg['horizon_frac'] > 0 and y + h <= cfg['horizon_frac'] * mh:
                continue
            found.append((name, x, y, w, h))
    found.sort(key=lambda d: d[3] * d[4], reverse=True)
    return found


def yaml_cfg(path, colors=None):
    """Detector cfg from config/house_vision.yaml (colors limited to `colors` if given)."""
    import yaml
    p = yaml.safe_load(open(path))['house_detector']['ros__parameters']
    names = colors or p['colors']
    return {'colors': {c: {'hue': list(p[c]['hue']), 's_min': p[c]['s_min'], 'v_min': p[c]['v_min']}
                       for c in names if c in p},
            'min_area_frac': p['min_area_frac'], 'min_fill': p['min_fill'],
            'aspect_min': p['aspect_min'], 'aspect_max': p['aspect_max'],
            'horizon_frac': p['horizon_frac']}


# ---- CLIPSeg masks -> detections ---------------------------------------------------------

def clipseg_blobs(prob_u8, hsv, cfg, thr, min_px=60, min_frac=0.3):
    """CLIPSeg finds regions, HSV names the color: threshold the probability map, split it
    into blobs, and give each blob the color with most pixels inside it (cfg's ranges)."""
    prob = cv2.resize(prob_u8, (SW, SH), interpolation=cv2.INTER_LINEAR)
    pred = (prob >= thr * 255).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(pred)
    out = []
    masks = {name: color_mask(hsv, spec) for name, spec in cfg['colors'].items()}
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < min_px:
            continue
        blob = comp == k
        best, frac = None, 0.0
        for name, m in masks.items():
            fr = np.count_nonzero(m[blob]) / float(area)
            if fr > frac:
                best, frac = name, fr
        if best is None or frac < min_frac:
            continue
        # the box of the colored pixels in the blob (the blob can spill onto the floor)
        ys, xs = np.nonzero(blob & (masks[best] > 0))
        x0, y0 = xs.min(), ys.min()
        out.append((best, int(x0), int(y0), int(xs.max() - x0 + 1), int(ys.max() - y0 + 1)))
    return out


def gate(dets, prob_u8, thr, min_overlap=0.3):
    """Keep HSV boxes that CLIPSeg agrees with (mean of mask inside the box)."""
    prob = cv2.resize(prob_u8, (SW, SH), interpolation=cv2.INTER_LINEAR) >= thr * 255
    return [d for d in dets if prob[d[2]:d[2] + d[4], d[1]:d[1] + d[3]].mean() >= min_overlap]
