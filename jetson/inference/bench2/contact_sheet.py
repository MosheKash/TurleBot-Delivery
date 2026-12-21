"""Grid of frames from a rendered set, with name and approach distance printed on each.

  python contact_sheet.py DATA_DIR OUT.jpg [--seq approach|look|patrol|all] [--n 20] [--cols 5]
"""
import argparse
import json
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('out')
    ap.add_argument('--seq', default='all')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--cols', type=int, default=5)
    ap.add_argument('--start', type=int, default=0)
    a = ap.parse_args()
    d = json.load(open(os.path.join(a.data, 'scenes.json')))
    fr = [f for f in d['frames'] if a.seq == 'all' or f['seq'] == a.seq][a.start:a.start + a.n]
    ims = []
    for f in fr:
        im = cv2.resize(cv2.imread(os.path.join(a.data, f['image'])), (320, 240))
        txt = f"{f['image'][:-4]} {f['seq']} {f.get('target_dist') or ''}"
        cv2.putText(im, txt, (5, 16), 0, 0.45, (0, 0, 0), 3)
        cv2.putText(im, txt, (5, 16), 0, 0.45, (255, 255, 255), 1)
        ims.append(im)
    while len(ims) % a.cols:
        ims.append(np.zeros_like(ims[0]))
    rows = [np.hstack(ims[i:i + a.cols]) for i in range(0, len(ims), a.cols)]
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print('approach frames per scene:',
          [sum(1 for f in d['frames'] if f['scene'] == int(s) and f['seq'] == 'approach') for s in d['scenes']])


if __name__ == '__main__':
    main()
