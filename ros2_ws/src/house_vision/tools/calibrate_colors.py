#!/usr/bin/env python3
"""Suggest HSV ranges for a house color from real frames. No ROS needed.

    python tools/calibrate_colors.py COLOR IMAGE [IMAGE ...]            # drag a box on each
    python tools/calibrate_colors.py COLOR IMAGE --roi X,Y,W,H         # no window

For each image, select a region that is only the house face (drag, then Enter; Esc skips).
The pixels from all images are pooled, and the tool prints a YAML block for
config/house_vision.yaml. Use frames from several distances and positions in the arena
so the range covers the lighting there. Re-run tools/run_offline.py afterwards.
"""

import argparse
import pathlib
import sys

import cv2
import numpy as np


def hue_range(hues, keep=0.98, margin=3):
    """Smallest hue range (with wrap-around at 180) that holds `keep` of the hues,
    widened by `margin` on each side.

    Returns [lo, hi], or [0, hi, lo, 179] when it wraps around 0 (red).
    """
    hist = np.bincount(hues.astype(int), minlength=180)
    need = keep * hist.sum()
    for width in range(1, 181):
        window = np.convolve(np.concatenate([hist, hist[:width - 1]]),
                             np.ones(width, int), 'valid')[:180]
        start = int(np.argmax(window))
        if window[start] >= need:
            break
    width = min(180, width + 2 * margin)
    start = (start - margin) % 180
    end = (start + width - 1) % 180
    if width == 180:
        return [0, 179]
    return [start, end] if start <= end else [0, end, start, 179]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('color')
    ap.add_argument('images', nargs='+', type=pathlib.Path)
    ap.add_argument('--roi', help='X,Y,W,H used for every image instead of a window')
    ap.add_argument('--margin', type=int, default=3, help='hue margin added on each side')
    args = ap.parse_args()

    pixels = []
    for path in args.images:
        img = cv2.imread(str(path))
        if img is None:
            print(f'{path}: cannot read')
            continue
        if args.roi:
            x, y, w, h = (int(v) for v in args.roi.split(','))
        else:
            x, y, w, h = cv2.selectROI(f'{args.color}: select house face, Enter', img)
            cv2.destroyAllWindows()
        if w == 0 or h == 0:
            continue
        hsv = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        pixels.append(hsv.reshape(-1, 3))
    if not pixels:
        sys.exit('no regions selected')
    px = np.concatenate(pixels)

    lo_s, lo_v = np.percentile(px[:, 1], 2), np.percentile(px[:, 2], 2)
    padded = hue_range(px[:, 0], margin=args.margin)
    s_min, v_min = int(max(30, lo_s * 0.8)), int(max(20, lo_v * 0.8))

    print(f'{len(px)} pixels; hue median {int(np.median(px[:, 0]))}, '
          f'saturation 2nd percentile {int(lo_s)}, value 2nd percentile {int(lo_v)}')
    print('Suggested block for config/house_vision.yaml (house_detector):')
    print(f'    {args.color}: {{hue: {padded}, s_min: {s_min}, v_min: {v_min}}}')
    if s_min < 60:
        print('Warning: low saturation. Gray/white things may match; use a more vivid color.')


if __name__ == '__main__':
    main()
