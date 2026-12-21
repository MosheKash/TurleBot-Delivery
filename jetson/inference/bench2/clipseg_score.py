"""Test B scoring (PC): is CLIPSeg worth it? Compares, on the same frames,
  hsv            tuned HSV detector alone (from Test C)
  blob/<prompt>  CLIPSeg finds regions (threshold), HSV names each region's color
  gate/<prompt>  HSV boxes kept only where CLIPSeg agrees (fewer false alarms?)
  color_prompts  one prompt per color ("a red object", ...): the prompt names the color
Each CLIPSeg mode is scored at several thresholds; the best threshold per prompt is picked on
the even scenes and reported on all frames.

  python clipseg_score.py --data data/frames --probs results/B --tuned results/C/tune.json --out results/B
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np

import scoring as S

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]
_G = {}


def _init(d, probs, cfg, names):
    _G['fs'] = S.FrameSet(d)
    _G['hsv'] = np.load(os.path.join(d, '_cache_hsv.npy'), mmap_mode='r')
    _G['lab'] = np.load(os.path.join(d, '_cache_lab.npy'), mmap_mode='r')
    _G['P'] = [np.load(os.path.join(probs, f'prob_{k}.npy'), mmap_mode='r') for k in range(len(names))]
    _G['cfg'], _G['names'] = cfg, names


def color_prompt_dets(probs, names, thr, min_px=60):
    """Per-color prompts: each pixel goes to the color prompt with the highest probability."""
    idx = [k for k, n in enumerate(names) if n.startswith('a ') and n.endswith(' object')
           and n.split()[1] in S.ARENA_COLORS]
    if not idx:
        return []
    stack = np.stack([cv2.resize(np.asarray(probs[k]), (S.SW, S.SH)) for k in idx])
    best = stack.argmax(0)
    top = stack.max(0)
    out = []
    for j, k in enumerate(idx):
        m = ((best == j) & (top >= thr * 255)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        for c in range(1, n):
            x, y, w, h, area = st[c]
            if area >= min_px:
                out.append((names[k].split()[1], int(x), int(y), int(w), int(h)))
    return out


def _frame(i):
    fs, cfg, names = _G['fs'], _G['cfg'], _G['names']
    f = fs.frames[i]
    hsv = np.asarray(_G['hsv'][i])
    lab = np.asarray(_G['lab'][i])
    res = {}

    def add(key, dets):
        h, fa = S.score_frame(fs, f, lab, dets)
        res[key] = (h, fa)

    base = S.hsv_detect(hsv, cfg)
    add('hsv', base)
    probs = [np.asarray(p[i]) for p in _G['P']]
    for k, name in enumerate(names):
        if name.endswith(' object') and name.split()[1] in S.ARENA_COLORS:
            continue
        for t in THRESHOLDS:
            add(f'blob|{name}|{t}', S.clipseg_blobs(probs[k], hsv, cfg, t))
            add(f'gate|{name}|{t}', S.gate(base, probs[k], t))
    for t in THRESHOLDS:
        add(f'color_prompts||{t}', color_prompt_dets(probs, names, t))
    return i, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/frames')
    ap.add_argument('--probs', default='results/B')
    ap.add_argument('--tuned', default='results/C/tune.json')
    ap.add_argument('--out', default='results/B')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    idx = json.load(open(os.path.join(a.probs, 'index.json')))
    names = idx['names']
    cfg = json.load(open(a.tuned))['configs']['tuned']
    fs = S.FrameSet(a.data)
    assert [f['image'] for f in fs.frames][:len(idx['frames'])] == idx['frames'], 'frame order differs'
    n = json.load(open(os.path.join(a.probs, 'progress.json')))['done']
    t0 = time.time()
    agg = {}
    with Pool(a.workers, initializer=_init, initargs=(a.data, a.probs, cfg, names)) as p:
        for i, res in p.imap_unordered(_frame, range(n), chunksize=8):
            even = fs.frames[i]['scene'] % 2 == 0
            for key, (h, fa) in res.items():
                g = agg.setdefault(key, {'h': [], 'f': [], 'he': [], 'fe': []})
                g['h'] += h
                g['f'] += fa
                if even:
                    g['he'] += h
                    g['fe'] += fa
    print(f'scored {n} frames in {time.time() - t0:.0f} s', flush=True)

    out = {'n_frames': n, 'prompts': names, 'modes': {}}
    groups = {}
    for key in agg:
        if key == 'hsv':
            continue
        mode, prompt, t = key.split('|')
        groups.setdefault((mode, prompt), []).append(key)
    picks = {'hsv': 'hsv'}
    for (mode, prompt), keys in groups.items():
        best = max(keys, key=lambda k: S.totals(agg[k]['he'], agg[k]['fe'])['score'])
        picks[f'{mode}|{prompt}'] = best
        out['modes'].setdefault(f'{mode}|{prompt}', {})['threshold_scan'] = {
            k.split('|')[2]: S.totals(agg[k]['h'], agg[k]['f']) for k in keys}
    for label, key in picks.items():
        h, fa = agg[key]['h'], agg[key]['f']
        rep = {'key': key, 'totals': S.totals(h, fa), 'confusion': S.confusion(h),
               'by_dist': S.by_bins(h, 'cam_dist', [0, 0.3, 0.6, 1.0, 1.5, 3.0],
                                    ['< 0.3 m', '0.3-0.6 m', '0.6-1.0 m', '1.0-1.5 m', '> 1.5 m']),
               'by_hidden': S.by_bins(h, 'hidden', [0, 0.01, 0.3, 0.7, 1.01],
                                      ['fully seen', '1-30% hidden', '30-70% hidden', '> 70% hidden']),
               'approach': S.by_bins([x for x in h if x['seq'] == 'approach' and x['target']], 'target_dist',
                                     [0.09, 0.11, 0.2, 0.4, 0.7, 1.1, 2.1],
                                     ['10 cm', '12-18 cm', '25-35 cm', '45-60 cm', '0.8-1.0 m', '1.3-2.0 m']),
               'false_kinds': {k: sum(x['kind'] == k for x in fa) for k in ('cardboard', 'clutter', 'floor/room')}}
        out['modes'].setdefault(label, {}).update(rep)
        t = rep['totals']
        print(f"{label:52s} thr {key.split('|')[-1]:4s} found {t['found']:4d}/{t['houses']} "
              f"wrong {t['wrong']:3d} false {t['false']:4d} score {t['score']}", flush=True)
    tim = os.path.join(a.probs, 'timing.jsonl')
    if os.path.exists(tim):
        rows = [json.loads(l) for l in open(tim) if l.strip()]
        inf = np.array([r['infer_ms'] for r in rows])
        out['timing'] = {'pre_ms_median': float(np.median([r['pre_ms'] for r in rows])),
                         'infer_ms_median_per_prompt': np.median(inf, 0).round(1).tolist(),
                         'infer_ms_p90': float(np.percentile(inf, 90))}
    json.dump(out, open(os.path.join(a.out, 'score.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
