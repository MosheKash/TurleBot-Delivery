"""PC-only check of the Test B scoring path: write fake CLIPSeg outputs (blurred true house
masks, with random misses and blobs) in the same files clipseg_batch.py writes.

  python fake_probs.py --frames data/check --out results/B_fake
"""
import argparse
import json
import os

import cv2
import numpy as np

import make_prompts
import scoring as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='data/check')
    ap.add_argument('--out', default='results/B_fake')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = S.FrameSet(a.frames)
    names = make_prompts.PROMPTS
    n = len(fs.frames)
    rng = np.random.default_rng(0)
    maps = [np.zeros((n, 176, 176), np.uint8) for _ in names]
    for i, f in enumerate(fs.frames):
        _, lab = fs.load(f, small=False)
        for k, name in enumerate(names):
            m = np.zeros(lab.shape, np.float32)
            for t in f['truth']:
                if t['kind'] == 'house' and rng.random() < 0.85 and (
                        not name.endswith(' object') or name.split()[1] == t['color']):
                    m[lab == t['id']] = 1
            m = cv2.GaussianBlur(cv2.resize(m, (176, 176)), (0, 0), 3)
            maps[k][i] = (np.clip(m + rng.normal(0, 0.05, m.shape), 0, 1) * 255).astype(np.uint8)
    for k, m in enumerate(maps):
        np.save(os.path.join(a.out, f'prob_{k}.npy'), m)
    json.dump({'names': names, 'frames': [f['image'] for f in fs.frames], 'size': 176},
              open(os.path.join(a.out, 'index.json'), 'w'))
    json.dump({'done': n, 'finished': True}, open(os.path.join(a.out, 'progress.json'), 'w'))
    print('fake probs for', n, 'frames')


if __name__ == '__main__':
    main()
