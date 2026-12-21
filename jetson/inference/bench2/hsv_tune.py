"""Test C: HSV detector settings for the new arena (red, green, blue, purple; cardboard).

  python hsv_tune.py --data data/frames --sweep data/sweep --out results/C [--workers 12]

1. Caches the 320x240 HSV image and label of every frame (data/<set>/_cache_*.npy).
2. Scores fixed configs: today's house_vision.yaml (red/green/blue/yellow: no purple) and the
   same with yellow replaced by a first-guess purple range.
3. Coordinate search over hue edges, S/V minimums and the box filters on the even scenes;
   checked on the odd scenes (held out) so the numbers are not just fitted.
   Score = found - 2 x wrong color - false alarms.
4. For each config: totals, color confusion, results by distance / hidden share / light,
   the sweep grid (light color x exposure x blue response), and hue histograms of every class.
Writes OUT/tune.json and OUT/house_vision_tuned.yaml (a block to paste into the config).
"""
import argparse
import copy
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import scoring as S

HERE = os.path.dirname(os.path.abspath(__file__))
YAML = os.path.join(HERE, '..', '..', '..', 'ros2_ws', 'src', 'house_vision', 'config', 'house_vision.yaml')

SEARCH = [  # (path, candidate values)
    (('colors', 'purple', 'hue', 0), [115, 120, 125, 130, 135]),
    (('colors', 'purple', 'hue', 1), [150, 155, 160, 165, 170]),
    (('colors', 'red', 'hue', 1), [4, 6, 8, 10, 12]),
    (('colors', 'red', 'hue', 2), [160, 165, 170, 174]),
    (('colors', 'blue', 'hue', 0), [88, 92, 95, 98]),
    (('colors', 'blue', 'hue', 1), [112, 116, 120, 125, 130]),
    (('colors', 'green', 'hue', 0), [35, 40, 45, 50]),
    (('colors', 'green', 'hue', 1), [75, 80, 85, 90]),
    (('colors', 'red', 's_min'), [80, 100, 120, 150, 180]),
    (('colors', 'purple', 's_min'), [40, 60, 80, 100, 120]),
    (('colors', 'blue', 's_min'), [80, 100, 125, 150]),
    (('colors', 'green', 's_min'), [60, 80, 100, 130]),
    (('colors', 'red', 'v_min'), [30, 45, 60, 75, 90]),
    (('colors', 'purple', 'v_min'), [25, 35, 45, 60, 75]),
    (('colors', 'blue', 'v_min'), [25, 35, 45, 60]),
    (('colors', 'green', 'v_min'), [30, 45, 60, 75, 90]),
    (('min_fill',), [0.4, 0.5, 0.6]),
    (('min_area_frac',), [0.0015, 0.003, 0.005]),
    (('horizon_frac',), [0.0, 0.45, 0.5, 0.55]),
]

_G = {}


def _init(cache_dir, set_dir):
    _G['hsv'] = np.load(os.path.join(cache_dir, '_cache_hsv.npy'), mmap_mode='r')
    _G['lab'] = np.load(os.path.join(cache_dir, '_cache_lab.npy'), mmap_mode='r')
    _G['fs'] = S.FrameSet(set_dir)


def _eval_chunk(args):
    cfg, idx = args
    fs = _G['fs']
    houses, false = [], []
    for i in idx:
        f = fs.frames[i]
        dets = S.hsv_detect(np.asarray(_G['hsv'][i]), cfg)
        h, fa = S.score_frame(fs, f, np.asarray(_G['lab'][i]), dets)
        houses += h
        false += fa
    return houses, false


def _cache_one(args):
    d, img = args
    import cv2
    bgr = cv2.resize(cv2.imread(os.path.join(d, img)), (S.SW, S.SH), interpolation=cv2.INTER_AREA)
    lab = cv2.resize(cv2.imread(os.path.join(d, img[:-4] + '_label.png'), cv2.IMREAD_GRAYSCALE),
                     (S.SW, S.SH), interpolation=cv2.INTER_NEAREST)
    return S.prep_hsv(bgr), lab


def build_cache(d, pool):
    hp, lp = os.path.join(d, '_cache_hsv.npy'), os.path.join(d, '_cache_lab.npy')
    fs = S.FrameSet(d)
    if os.path.exists(hp) and np.load(hp, mmap_mode='r').shape[0] == len(fs.frames):
        return
    t = time.time()
    res = pool.map(_cache_one, [(d, f['image']) for f in fs.frames], chunksize=16)
    np.save(hp, np.stack([r[0] for r in res]))
    np.save(lp, np.stack([r[1] for r in res]))
    print(f'cached {len(res)} frames of {d} in {time.time() - t:.0f} s', flush=True)


class Evaluator:
    def __init__(self, d, workers):
        self.fs = S.FrameSet(d)
        self.pool = Pool(workers, initializer=_init, initargs=(d, d))
        self.workers = workers

    def run(self, cfg, idx):
        chunks = [idx[k::self.workers * 2] for k in range(self.workers * 2)]
        houses, false = [], []
        for h, f in self.pool.map(_eval_chunk, [(cfg, c) for c in chunks if c]):
            houses += h
            false += f
        return houses, false


def get(cfg, path):
    for p in path:
        cfg = cfg[p]
    return cfg


def put(cfg, path, v):
    for p in path[:-1]:
        cfg = cfg[p]
    cfg[path[-1]] = v


def report(fs, houses, false, cond_bins=True):
    out = {'totals': S.totals(houses, false), 'confusion': S.confusion(houses),
           'by_dist': S.by_bins(houses, 'cam_dist', [0, 0.3, 0.6, 1.0, 1.5, 3.0],
                                ['< 0.3 m', '0.3-0.6 m', '0.6-1.0 m', '1.0-1.5 m', '> 1.5 m']),
           'by_hidden': S.by_bins(houses, 'hidden', [0, 0.01, 0.3, 0.7, 1.01],
                                  ['fully seen', '1-30% hidden', '30-70% hidden', '> 70% hidden']),
           'by_color': {c: [sum(h['result'] == 'found' for h in houses if h['color'] == c),
                            sum(h['color'] == c for h in houses)] for c in S.ARENA_COLORS},
           'false_by_color': {}, 'false_examples': false[:40]}
    for x in false:
        k = f"{x['color']} on {x['kind']}"
        out['false_by_color'][k] = out['false_by_color'].get(k, 0) + 1
    appr = [h for h in houses if h['seq'] == 'approach' and h['target']]
    out['approach'] = S.by_bins(appr, 'target_dist', [0.09, 0.11, 0.2, 0.4, 0.7, 1.1, 2.1],
                                ['10 cm', '12-18 cm', '25-35 cm', '45-60 cm', '0.8-1.0 m', '1.3-2.0 m'])
    if cond_bins:
        img_cond = {f['image']: fs.cond(f) for f in fs.frames}
        for h in houses:
            c = img_cond[h['image']]
            h['illum_K'], h['exposure'], h['blue_resp'] = c['illum_K'], c['exposure'], c['blue_resp']
            h['tilt_deg'], h['floor'] = c['tilt_deg'], c['floor']
        out['by_light'] = S.by_bins(houses, 'illum_K', [2800, 3800, 5000, 6000, 7001],
                                    ['2800-3800 K (warm)', '3800-5000 K', '5000-6000 K', '6000-7000 K (cool)'])
        out['by_exposure'] = S.by_bins(houses, 'exposure', [0.7, 0.9, 1.1, 1.3, 1.7],
                                       ['dark (0.75-0.9)', '0.9-1.1', '1.1-1.3', 'bright (1.3-1.6)'])
        out['by_blue'] = S.by_bins(houses, 'blue_resp', [0.5, 0.65, 0.8, 0.96],
                                   ['weak blue (0.5-0.65)', '0.65-0.8', 'strong blue (0.8-0.95)'])
        out['by_tilt'] = S.by_bins(houses, 'tilt_deg', [-3.1, -1, 1, 4, 8.1],
                                   ['up 1-3 deg', 'level', 'down 1-4 deg', 'down 4-8 deg'])
        fc = {}
        for x in false:
            c = img_cond[x['image']]
            b = 'level' if -1 <= c['tilt_deg'] <= 1 else ('down' if c['tilt_deg'] > 1 else 'up')
            fc[b] = fc.get(b, 0) + 1
        nb = {}
        for f in fs.frames:
            c = img_cond[f['image']]
            b = 'level' if -1 <= c['tilt_deg'] <= 1 else ('down' if c['tilt_deg'] > 1 else 'up')
            nb[b] = nb.get(b, 0) + 1
        out['false_per_100_by_tilt'] = {b: round(100 * fc.get(b, 0) / n, 1) for b, n in nb.items()}
    return out


def sweep_grid(fs, houses):
    """found share per sweep condition (index into render_arena2.SWEEP)."""
    from render_arena2 import SWEEP
    by_img = {f['image']: f['sweep'] for f in fs.frames}
    out = []
    for i, c in enumerate(SWEEP):
        sub = [h for h in houses if by_img[h['image']] == i]
        out.append(dict(c, found=sum(h['result'] == 'found' for h in sub),
                        wrong=sum(h['result'] == 'wrong' for h in sub), n=len(sub)))
    return out


def hue_hist(d, max_frames=600):
    fs = S.FrameSet(d)
    hsv = np.load(os.path.join(d, '_cache_hsv.npy'), mmap_mode='r')
    lab = np.load(os.path.join(d, '_cache_lab.npy'), mmap_mode='r')
    hist = {}
    step = max(1, len(fs.frames) // max_frames)
    for i in range(0, len(fs.frames), step):
        f = fs.frames[i]
        L = np.asarray(lab[i])
        Hh = np.asarray(hsv[i])
        for oid in np.unique(L):
            o = fs.object(f, oid) if oid else None
            name = 'floor' if o is None else (o['color'] if o['kind'] == 'house' else
                                              ('cardboard' if o['color'] == 'cardboard' else 'clutter'))
            px = Hh[L == oid]
            px = px[(px[:, 1] >= 40) & (px[:, 2] >= 25)]     # hue means little when gray/dark
            h = hist.setdefault(name, {'h': np.zeros(180, int), 's': np.zeros(64, int), 'v': np.zeros(64, int)})
            h['h'] += np.bincount(px[:, 0], minlength=180)[:180]
            h['s'] += np.bincount(px[:, 1] // 4, minlength=64)[:64]
            h['v'] += np.bincount(px[:, 2] // 4, minlength=64)[:64]
    return {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in hist.items()}


def to_yaml(cfg):
    lines = [f"    colors: [{', '.join(cfg['colors'])}]"]
    for c, s in cfg['colors'].items():
        lines.append(f"    {c + ':':7s} {{hue: {s['hue']}, s_min: {s['s_min']}, v_min: {s['v_min']}}}")
    for k in ('min_area_frac', 'min_fill', 'horizon_frac'):
        lines.append(f'    {k}: {cfg[k]}')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/frames')
    ap.add_argument('--sweep', default='data/sweep')
    ap.add_argument('--out', default='results/C')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--passes', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as p:
        build_cache(a.data, p)
        if os.path.isdir(a.sweep):
            build_cache(a.sweep, p)

    ev = Evaluator(a.data, a.workers)
    fs = ev.fs
    even = [i for i, f in enumerate(fs.frames) if f['scene'] % 2 == 0]
    odd = [i for i, f in enumerate(fs.frames) if f['scene'] % 2 == 1]
    allx = list(range(len(fs.frames)))

    now = S.yaml_cfg(YAML)
    guess = S.yaml_cfg(YAML, ['red', 'green', 'blue'])
    guess['colors']['purple'] = {'hue': [125, 160], 's_min': 60, 'v_min': 40}
    configs = {'yaml_now': now, 'yaml_plus_purple': guess}

    # coordinate search on the even scenes
    best = copy.deepcopy(guess)
    best_score = S.totals(*ev.run(best, even))['score']
    trace = [{'step': 'start', 'score': best_score}]
    print(f'start score {best_score}  ({time.time() - t0:.0f} s)', flush=True)
    for ps in range(a.passes):
        for path, values in SEARCH:
            cur = get(best, path)
            for v in values:
                if v == cur:
                    continue
                cand = copy.deepcopy(best)
                put(cand, path, v)
                h = cand['colors'].get(path[1], {}).get('hue') if path[0] == 'colors' else None
                if h and path[2] == 'hue' and any(h[i] > h[i + 1] for i in range(0, len(h), 2)):
                    continue
                sc = S.totals(*ev.run(cand, even))['score']
                if sc > best_score:
                    best, best_score = cand, sc
                    trace.append({'step': f'pass {ps + 1}: {".".join(map(str, path))} = {v}', 'score': sc})
                    print(f'  {trace[-1]["step"]:40s} score {sc}', flush=True)
        print(f'pass {ps + 1} done: score {best_score} ({time.time() - t0:.0f} s)', flush=True)
    configs['tuned'] = best

    out = {'configs': configs, 'trace': trace, 'n_frames': len(fs.frames), 'results': {}}
    sw = S.FrameSet(a.sweep) if os.path.isdir(a.sweep) else None
    ev_sw = Evaluator(a.sweep, a.workers) if sw else None
    for name, cfg in configs.items():
        r = {'holdout': S.totals(*ev.run(cfg, odd)), 'search': S.totals(*ev.run(cfg, even))}
        houses, false = ev.run(cfg, allx)
        r['all'] = report(fs, houses, false)
        if ev_sw:
            hs, fa = ev_sw.run(cfg, list(range(len(sw.frames))))
            r['sweep'] = sweep_grid(sw, hs)
            r['sweep_totals'] = S.totals(hs, fa)
        out['results'][name] = r
        t = r['all']['totals']
        print(f"{name:18s} found {t['found']}/{t['houses']} wrong {t['wrong']} false {t['false']}  "
              f"holdout score {r['holdout']['score']}", flush=True)
    out['hue_hist'] = hue_hist(a.data)
    json.dump(out, open(os.path.join(a.out, 'tune.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'house_vision_tuned.yaml'), 'w').write(to_yaml(best))
    print(f'done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
