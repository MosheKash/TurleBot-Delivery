"""Report images (JPEG) for the overnight test.

  python make_figures2.py --data data/frames --sweep data/sweep --results results --out results/fig

dataset.jpg    12 frames of the main set (approach, hidden house, far house, ...)
approach.jpg   one approach run, 2 m -> 10 cm
examples.jpg   rows = situations; columns = frame | true houses | HSV (tuned) | CLIPSeg best
sweep.jpg      one sweep pose under the 24 light / exposure / blue-response conditions
"""
import argparse
import json
import os

import cv2
import numpy as np

import scoring as S

TW, TH = 320, 240
DRAW = {'red': (40, 40, 230), 'green': (40, 190, 40), 'blue': (230, 120, 20), 'purple': (200, 40, 190)}


def label(im, text):
    cv2.putText(im, text, (6, 18), 0, 0.5, (0, 0, 0), 3)
    cv2.putText(im, text, (6, 18), 0, 0.5, (255, 255, 255), 1)
    return im


def tint(bgr, mask, color):
    out = bgr.astype(np.float32)
    out[mask] = 0.45 * out[mask] + 0.55 * np.array(color, np.float32)
    out = out.astype(np.uint8)
    cnts = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 1)
    return out


def boxes(bgr, dets):
    out = bgr.copy()
    for c, x, y, w, h in dets:
        cv2.rectangle(out, (x, y), (x + w, y + h), DRAW.get(c, (255, 255, 255)), 2)
        cv2.putText(out, c, (x + 2, max(12, y - 3)), 0, 0.4, DRAW.get(c, (255, 255, 255)), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/frames')
    ap.add_argument('--sweep', default='data/sweep')
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='results/fig')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = S.FrameSet(a.data)
    F = fs.frames
    rng = np.random.default_rng(3)

    def pick(cond, n=1):
        c = [f for f in F if cond(f)]
        return [c[i] for i in rng.choice(len(c), min(n, len(c)), replace=False)] if c else []

    def hs(f):
        return [t for t in f['truth'] if t['kind'] == 'house' and t['px'] >= S.MIN_HOUSE]

    sit = [
        ('far house (> 1.5 m)', pick(lambda f: any(t['cam_dist'] > 1.5 for t in hs(f)) and len(hs(f)) == 1)),
        ('house half hidden by a wall', pick(lambda f: any(0.3 < t['hidden'] < 0.7 for t in hs(f)))),
        ('blue and purple together', pick(lambda f: {'blue', 'purple'} <= {t['color'] for t in hs(f)})),
        ('final approach (18 cm)', pick(lambda f: f['seq'] == 'approach' and f.get('target_dist') == 0.18)),
        ('stop distance (10 cm)', pick(lambda f: f['seq'] == 'approach' and f.get('target_dist') == 0.1)),
        ('camera tilted down 5+ deg', pick(lambda f: fs.cond(f)['tilt_deg'] > 5 and len(hs(f)) >= 1)),
        ('warm light, dark exposure', pick(lambda f: fs.cond(f)['illum_K'] < 3300 and fs.cond(f)['exposure'] < 0.9 and hs(f))),
    ]
    # dataset grid
    grid = [f for _, fl in sit for f in fl][:7] + pick(lambda f: f['seq'] == 'patrol', 5)
    ims = [cv2.resize(cv2.imread(os.path.join(a.data, f['image'])), (TW, TH)) for f in grid[:12]]
    while len(ims) < 12:
        ims.append(np.zeros((TH, TW, 3), np.uint8))
    cv2.imwrite(os.path.join(a.out, 'dataset.jpg'), np.vstack([np.hstack(ims[r * 4:r * 4 + 4]) for r in range(3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 78])
    # one approach run
    by_scene = {}
    for f in F:
        if f['seq'] == 'approach':
            by_scene.setdefault(f['scene'], []).append(f)
    run = max(by_scene.values(), key=len)
    ims = [label(cv2.resize(cv2.imread(os.path.join(a.data, f['image'])), (TW, TH)),
                 f"{f['target_dist'] * 100:.0f} cm" if f['target_dist'] < 1 else f"{f['target_dist']:.1f} m")
           for f in run[:12]]
    while len(ims) % 4:
        ims.append(np.zeros((TH, TW, 3), np.uint8))
    cv2.imwrite(os.path.join(a.out, 'approach.jpg'),
                np.vstack([np.hstack(ims[r:r + 4]) for r in range(0, len(ims), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 78])

    # examples with detectors
    tune = json.load(open(os.path.join(a.results, 'C', 'tune.json')))
    cfg = tune['configs']['tuned']
    sc_path = os.path.join(a.results, 'B', 'score.json')
    probs, thr, prompt = None, None, None
    if os.path.exists(sc_path):
        sc = json.load(open(sc_path))
        blobs = {k: v for k, v in sc['modes'].items() if k.startswith('blob|') and 'totals' in v}
        if blobs:
            best = max(blobs, key=lambda k: blobs[k]['totals']['score'])
            prompt = best.split('|')[1]
            thr = float(blobs[best]['key'].split('|')[2])
            k = sc['prompts'].index(prompt)
            probs = np.load(os.path.join(a.results, 'B', f'prob_{k}.npy'), mmap_mode='r')
    index = {f['image']: i for i, f in enumerate(F)}
    rows, names = [], []
    for name, fl in sit:
        if not fl:
            continue
        f = fl[0]
        bgr, lab = fs.load(f)
        gt = np.zeros(lab.shape, bool)
        for t in hs(f):
            gt |= lab == t['id']
        cols = [label(bgr.copy(), name), tint(bgr, gt, (60, 200, 60)), boxes(bgr, S.hsv_detect(S.prep_hsv(bgr), cfg))]
        if probs is not None:
            p = cv2.resize(np.asarray(probs[index[f['image']]]), (TW, TH))
            cols.append(tint(bgr, p >= thr * 255, (200, 40, 200)))
        rows.append(np.hstack(cols))
        names.append(name)
    cv2.imwrite(os.path.join(a.out, 'examples.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    json.dump({'examples': names, 'clipseg_prompt': prompt, 'clipseg_threshold': thr},
              open(os.path.join(a.out, 'figures.json'), 'w'))
    # sweep
    if os.path.isdir(a.sweep):
        sw = S.FrameSet(a.sweep)
        sid = sw.frames[0]['scene']
        fr = [f for f in sw.frames if f['scene'] == sid]
        ims = []
        for f in fr[:24]:
            c = f['cond_over']
            ims.append(label(cv2.resize(cv2.imread(os.path.join(a.sweep, f['image'])), (TW // 2, TH // 2)),
                             f"{c['illum_K'] / 1000:.1f}k x{c['exposure']} b{c['blue_resp']}"))
        cv2.imwrite(os.path.join(a.out, 'sweep.jpg'),
                    np.vstack([np.hstack(ims[r:r + 8]) for r in range(0, 24, 8)]), [cv2.IMWRITE_JPEG_QUALITY, 78])
    print('figures in', a.out)


if __name__ == '__main__':
    main()
