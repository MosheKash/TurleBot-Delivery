"""Test A: render the arena v2 data set (camera frames + exact labels + LiDAR scans).

  python render_arena2.py --scenes 170 --out data/frames            # main set (~3000 frames)
  python render_arena2.py --sweep --scenes 24 --out data/sweep      # same poses, condition grid
  python render_arena2.py --scenes 2 --out data/check               # quick look

Main set, per scene (random layout + scene-level light/camera conditions, see arena2.py):
  one approach run at one house (about 2 m down to 10 cm) + 4 "look at a house" poses +
  4 random-heading poses.
Sweep set: per scene one pose looking at a house, rendered once, then shown under a fixed
grid of light color x exposure x blue response (24 conditions), to see where HSV breaks.

Output in --out:
  NNNN.jpg, NNNN_label.png (object id per pixel; 0 = room/floor)
  scenes.json  {"scenes": {sid: {"objects": [...], "cond": {...}}},
                "frames": [{image, scene, pose, cond (frame), seq info, truth[...], angle_min}]}
  scans.npz    ranges (N x 270 float32, NaN = no return), angle_min (N), owner (N x 270 ids)
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np

import arena2 as A

SWEEP = [dict(illum_K=k, exposure=e, blue_resp=b, wb_k=0.6)
         for k in (3000, 4500, 6500) for e in (0.75, 1.0, 1.3, 1.6) for b in (0.55, 0.85)]


def scene_job(args):
    sid, seed, out, sweep = args
    rng = np.random.default_rng(seed)
    objs, cond = A.make_scene(rng)
    houses = [o for o in objs if o['kind'] == 'house']
    if sweep:
        poses = A.random_poses(objs, rng, 1, look_at_house=1.0)
    else:
        poses = A.approach_poses(objs, rng, houses[rng.integers(len(houses))])
        poses += A.random_poses(objs, rng, 4, look_at_house=1.0)
        poses += A.random_poses(objs, rng, 4, look_at_house=0.0)
    frames, scans = [], []
    k = 0
    for pose, info in poses:
        img, label, alone = A.render(objs, pose, cond, rng)
        truth = A.object_truth(objs, pose, cond, label, alone)
        amin, ranges, owner = A.lidar_scan(objs, pose, rng)
        variants = [dict(c) for c in SWEEP] if sweep else [{}]
        for vi, over in enumerate(variants):
            c = dict(cond, **over)
            jpg = A.camera(img, c, rng)
            name = f'{sid:03d}_{k:02d}'
            k += 1
            with open(os.path.join(out, name + '.jpg'), 'wb') as f:
                f.write(jpg.tobytes())
            cv2.imwrite(os.path.join(out, name + '_label.png'), label)
            frames.append(dict(image=name + '.jpg', scene=sid, pose=[round(v, 4) for v in pose],
                               sweep=vi if sweep else None, cond_over=over, truth=truth,
                               angle_min=amin, **info))
            scans.append((ranges, owner))
    cj = {k2: v for k2, v in cond.items()}
    return sid, dict(objects=A.scene_json(objs), cond=cj), frames, scans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', type=int, default=170)
    ap.add_argument('--seed', type=int, default=1117)
    ap.add_argument('--out', default='data/frames')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    base = args.seed + (100000 if args.sweep else 0)
    jobs = [(i, base + i, args.out, args.sweep) for i in range(args.scenes)]
    scenes, frames, ranges, owners = {}, [], [], []
    with Pool(args.workers) as pool:
        for n, (sid, sc, fr, sc_scans) in enumerate(pool.imap(scene_job, jobs)):
            scenes[sid] = sc
            frames += fr
            ranges += [r for r, _ in sc_scans]
            owners += [o for _, o in sc_scans]
            if n % 10 == 0:
                print(f'scene {n + 1}/{args.scenes}  frames {len(frames)}  {time.time() - t0:.0f} s', flush=True)
    with open(os.path.join(args.out, 'scenes.json'), 'w') as f:
        json.dump({'scenes': scenes, 'frames': frames}, f)
    np.savez_compressed(os.path.join(args.out, 'scans.npz'), ranges=np.array(ranges, np.float32),
                        angle_min=np.array([fr['angle_min'] for fr in frames], np.float32),
                        owner=np.array(owners, np.int16))
    vis = [sum(1 for t in fr['truth'] if t['kind'] == 'house' and t['px'] >= 300) for fr in frames]
    print(f'{len(frames)} frames in {time.time() - t0:.0f} s; houses visible per frame: '
          f'{np.bincount(vis).tolist()}')


if __name__ == '__main__':
    main()
