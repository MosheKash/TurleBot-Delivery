#!/usr/bin/env python3
"""Run the HSV house detector on saved frames and write annotated copies. No ROS needed.

    python tools/run_offline.py FRAMES_DIR [--config config/house_vision.yaml] [--out OUT_DIR]
                                [--masks]

Prints one line per image with the houses found. Annotated images go to OUT_DIR
(default FRAMES_DIR/annotated); --masks also saves each color's mask next to them, which
shows what the thresholds catch before the shape filters.
"""

import argparse
import pathlib
import sys

import cv2

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from house_vision.hsv_detector import annotate, detector_from_params, load_config  # noqa: E402

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp'}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('frames', type=pathlib.Path)
    ap.add_argument('--config', default=str(ROOT / 'config' / 'house_vision.yaml'))
    ap.add_argument('--out', type=pathlib.Path)
    ap.add_argument('--masks', action='store_true', help='also save the color masks')
    args = ap.parse_args()

    params = load_config(args.config)
    detector = detector_from_params(params)
    out_dir = args.out or args.frames / 'annotated'
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        sys.exit(f'no images in {args.frames}')
    counts = {}
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f'{path.name}: cannot read')
            continue
        found = detector.detect(img)
        for d in found:
            counts[d.color] = counts.get(d.color, 0) + 1
        desc = ', '.join(f'{d.color} {d.confidence:.2f} @({d.x},{d.y},{d.width}x{d.height})'
                         for d in found) or '-'
        print(f'{path.name}: {desc}')
        cv2.imwrite(str(out_dir / path.name), annotate(img, found, detector.horizon_frac))
        if args.masks:
            _, masks = detector.masks(img)
            for name, mask in masks.items():
                cv2.imwrite(str(out_dir / f'{path.stem}_mask_{name}.png'), mask)
    print(f'{len(images)} images; detections per color: {counts or "none"}; output in {out_dir}')


if __name__ == '__main__':
    main()
