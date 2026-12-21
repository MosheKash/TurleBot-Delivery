#!/usr/bin/env python3
"""Score saved SLAM maps of the SAME scene for wall sharpness.

    python3 map_quality.py map_a.yaml map_b.yaml ...

For each map_saver map (trinary pgm: 0 occupied, 254 free, 205 unknown) prints
  occ_m2     total occupied area; for one scene, thinner walls = smaller value
  wall_cm    mean wall thickness = occupied area / wall length, where length is
             estimated from the occupied cells' boundary (perimeter / 2)
  blobs      8-connected occupied components; more = walls broken into dashes
  free_m2    free area seen
"""

import sys

import numpy as np


def read_pgm(path):
    with open(path, 'rb') as f:
        data = f.read()
    # header: P5 <w> <h> <max>\n, possibly with comment lines
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b'#':
            i = data.index(b'\n', i) + 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    i += 1
    w, h = int(tokens[1]), int(tokens[2])
    return np.frombuffer(data[i:i + w * h], dtype=np.uint8).reshape(h, w)


def components(mask):
    """Count 8-connected components (iterative flood fill, no scipy)."""
    seen = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    n = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
    return n


def score(yaml_path):
    meta = {}
    for line in open(yaml_path):
        if ':' in line:
            k, v = line.split(':', 1)
            meta[k.strip()] = v.strip()
    res = float(meta['resolution'])
    img_path = meta['image']
    if not img_path.startswith('/'):
        img_path = yaml_path.rsplit('/', 1)[0] + '/' + img_path
    g = read_pgm(img_path)
    occ = g < 50
    free = g > 250
    # boundary length: count occupied/non-occupied 4-neighbour edges
    edges = (np.count_nonzero(occ[:, 1:] != occ[:, :-1]) +
             np.count_nonzero(occ[1:, :] != occ[:-1, :]))
    perim_m = edges * res
    occ_m2 = occ.sum() * res * res
    wall_cm = 100 * occ_m2 / (perim_m / 2) if perim_m else float('nan')
    return {'res_cm': res * 100, 'cells': '%dx%d' % (g.shape[1], g.shape[0]),
            'occ_m2': round(occ_m2, 3), 'wall_cm': round(wall_cm, 2),
            'blobs': components(occ), 'free_m2': round(free.sum() * res * res, 2)}


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(p.rsplit('/', 1)[-1], score(p))
