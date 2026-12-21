"""Test B (Jetson): TensorRT CLIPSeg fp16 on every frame x every prompt.

  ../venv/bin/python clipseg_batch.py --frames data/frames --out results/B
        [--engine ../bench/clipseg_fp16.engine] [--prompts prompts.npz] [--size 176]

Writes OUT/prob_<k>.npy (N x size x size uint8 probability maps, one file per prompt; memory
mapped, so a crash keeps the finished frames), OUT/progress.json (frames done) and
OUT/timing.json (per-frame preprocess and inference ms per prompt). Restarting continues from
progress.json. No torch, no OpenCV: numpy + PIL + TensorRT (same as clipseg_worker.py).
"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 352
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path):
    img = Image.open(path).convert('RGB')
    x = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
    return np.ascontiguousarray(((x - MEAN) / STD).transpose(2, 0, 1)[None])


class Trt:
    def __init__(self, engine_path):
        if not hasattr(np, 'bool'):
            np.bool = bool   # TensorRT 8.5's bindings still use np.bool (gone in numpy 1.24)
        try:
            import tensorrt as trt
        except ImportError:
            sys.path.append('/usr/lib/python3.8/dist-packages')
            import tensorrt as trt
        self.cuda = ctypes.CDLL('libcudart.so')
        with open(engine_path, 'rb') as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.host, self.dev, self.bind, self.inputs = {}, {}, [], []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            arr = np.empty(tuple(self.engine.get_binding_shape(i)), trt.nptype(self.engine.get_binding_dtype(i)))
            ptr = ctypes.c_void_p()
            assert self.cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(arr.nbytes)) == 0
            self.host[name], self.dev[name] = arr, ptr
            self.bind.append(ptr.value)
            if self.engine.binding_is_input(i):
                self.inputs.append(name)
            else:
                self.output = name

    def put(self, name, a):
        a = np.ascontiguousarray(a.astype(self.host[name].dtype))
        assert self.cuda.cudaMemcpy(self.dev[name], a.ctypes.data_as(ctypes.c_void_p),
                                    ctypes.c_size_t(a.nbytes), 1) == 0

    def run(self):
        assert self.ctx.execute_v2(self.bind)
        out = self.host[self.output]
        assert self.cuda.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p), self.dev[self.output],
                                    ctypes.c_size_t(out.nbytes), 2) == 0
        return out


def prob_small(logits, size):
    p = (1.0 / (1.0 + np.exp(-np.asarray(logits, np.float32).reshape(SIZE, SIZE))) * 255 + 0.5).astype(np.uint8)
    return np.asarray(Image.fromarray(p).resize((size, size), Image.BILINEAR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default=os.path.join(HERE, 'data', 'frames'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'B'))
    ap.add_argument('--engine', default=os.path.join(HERE, '..', 'bench', 'clipseg_fp16.engine'))
    ap.add_argument('--prompts', default=os.path.join(HERE, 'prompts.npz'))
    ap.add_argument('--size', type=int, default=176)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frames = [f['image'] for f in json.load(open(os.path.join(a.frames, 'scenes.json')))['frames']]
    if a.limit:
        frames = frames[:a.limit]
    pr = np.load(a.prompts)
    names, cond = [str(n) for n in pr['names']], pr['cond'].astype(np.float32)
    n, P = len(frames), len(names)
    prog_path = os.path.join(a.out, 'progress.json')
    done = json.load(open(prog_path))['done'] if os.path.exists(prog_path) else 0
    mode = 'r+' if done else 'w+'
    maps = [np.lib.format.open_memmap(os.path.join(a.out, f'prob_{k}.npy'), mode=mode, dtype=np.uint8,
                                      shape=(n, a.size, a.size)) for k in range(P)]
    json.dump({'names': names, 'frames': frames, 'size': a.size},
              open(os.path.join(a.out, 'index.json'), 'w'), indent=1)
    t0 = time.perf_counter()
    trt = Trt(a.engine)
    load_s = time.perf_counter() - t0
    tim_path = os.path.join(a.out, 'timing.jsonl')
    print(f'engine loaded in {load_s:.1f} s; {n} frames x {P} prompts, starting at {done}', flush=True)
    t_start = time.time()
    with open(tim_path, 'a') as tf:
        for i in range(done, n):
            t1 = time.perf_counter()
            x = preprocess(os.path.join(a.frames, frames[i]))
            trt.put('pixel_values', x)
            pre = 1000 * (time.perf_counter() - t1)
            inf = []
            for k in range(P):
                t2 = time.perf_counter()
                trt.put('cond', cond[k:k + 1])
                lg = trt.run()
                inf.append(round(1000 * (time.perf_counter() - t2), 1))
                maps[k][i] = prob_small(lg, a.size)
            tf.write(json.dumps({'i': i, 'pre_ms': round(pre, 1), 'infer_ms': inf}) + '\n')
            if (i + 1) % 100 == 0 or i == n - 1:
                for m in maps:
                    m.flush()
                tf.flush()
                json.dump({'done': i + 1}, open(prog_path, 'w'))
                rate = (i + 1 - done) / (time.time() - t_start)
                print(f'{i + 1}/{n} frames, {rate:.2f} frames/s, eta {(n - i - 1) / rate / 60:.0f} min', flush=True)
    json.dump({'done': n, 'finished': True, 'load_s': load_s}, open(prog_path, 'w'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
