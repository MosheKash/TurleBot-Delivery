"""CLIPSeg worker for the benchmark: load one backend, score all frames once, then keep
running at a fixed rate (like the live camera) until stopped.

  python clipseg_worker.py --backend torch|trt|onnx --out results/run_x/clipseg [--hz 5]

Files written in --out:
  ready.json     load time, written once the model answers its first frame
  masks.npz      352x352 uint8 probability map per frame (eval pass)
  eval.json      per-frame latency of the eval pass (preprocess, inference, postprocess)
  loop.jsonl     one line per frame of the live loop: time, latency (ms)
Backends:
  torch  PyTorch fp16 on the GPU (transformers CLIPSegForImageSegmentation)
  trt    TensorRT fp16 engine (clipseg_fp16.engine), buffers through libcudart (no torch)
  onnx   ONNX Runtime CPU, dynamic int8 (clipseg_int8.onnx)
"""
import argparse
import ctypes
import json
import os
import signal
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clipseg_common import preprocess, prob_u8  # noqa: E402

TOK = np.load(os.path.join(HERE, 'tokens.npz'))
COND = TOK['cond'].astype(np.float32)   # text embedding of the fixed prompt (1x512)


class TorchBackend:
    def __init__(self):
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        import torch
        from transformers import CLIPSegForImageSegmentation
        from clipseg_prep import fix_pos
        self.torch = torch
        self.model = fix_pos(CLIPSegForImageSegmentation.from_pretrained(
            'CIDAS/clipseg-rd64-refined').eval()).half().cuda()
        self.cond = torch.from_numpy(COND).half().cuda()

    def __call__(self, x):
        t = self.torch
        with t.no_grad():
            lg = self.model(conditional_embeddings=self.cond,
                            pixel_values=t.from_numpy(x).half().cuda()).logits
        return lg.float().cpu().numpy()


class OnnxBackend:
    def __init__(self, threads):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(os.path.join(HERE, 'clipseg_int8.onnx'), so,
                                      providers=['CPUExecutionProvider'])
        self.names = [i.name for i in self.s.get_inputs()]

    def __call__(self, x):
        feed = {'pixel_values': x, 'cond': COND}
        return self.s.run(None, {n: feed[n] for n in self.names})[0]


class TrtBackend:
    def __init__(self):
        if not hasattr(np, 'bool'):
            np.bool = bool   # TensorRT 8.5's Python bindings still use np.bool (gone in numpy 1.24)
        try:
            import tensorrt as trt
        except ImportError:
            sys.path.append('/usr/lib/python3.8/dist-packages')
            import tensorrt as trt
        self.cuda = ctypes.CDLL('libcudart.so')
        logger = trt.Logger(trt.Logger.WARNING)
        with open(os.path.join(HERE, 'clipseg_fp16.engine'), 'rb') as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.host, self.dev, self.bind = {}, {}, []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            arr = np.empty(shape, dtype)
            ptr = ctypes.c_void_p()
            assert self.cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(arr.nbytes)) == 0
            self.host[name], self.dev[name] = arr, ptr
            self.bind.append(ptr.value)
        self.inputs = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)
                       if self.engine.binding_is_input(i)]
        self.output = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)
                       if not self.engine.binding_is_input(i)][0]

    def _copy(self, dst, src, n, kind):
        assert self.cuda.cudaMemcpy(dst, src, ctypes.c_size_t(n), kind) == 0

    def __call__(self, x):
        feed = {'pixel_values': x, 'cond': COND}
        for n in self.inputs:
            a = np.ascontiguousarray(feed[n].astype(self.host[n].dtype))
            self._copy(self.dev[n], a.ctypes.data_as(ctypes.c_void_p), a.nbytes, 1)
        assert self.ctx.execute_v2(self.bind)
        out = self.host[self.output]
        self._copy(out.ctypes.data_as(ctypes.c_void_p), self.dev[self.output], out.nbytes, 2)
        return out.copy()


def run_frame(backend, path):
    t0 = time.perf_counter()
    x = preprocess(path)
    t1 = time.perf_counter()
    lg = backend(x)
    t2 = time.perf_counter()
    p = prob_u8(lg)
    Image.fromarray(p).resize((640, 480), Image.BILINEAR)  # upsample to camera size, as live
    t3 = time.perf_counter()
    return p, (1000 * (t1 - t0), 1000 * (t2 - t1), 1000 * (t3 - t2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', required=True, choices=['torch', 'trt', 'onnx'])
    ap.add_argument('--images', default=os.path.join(HERE, 'data', 'images'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--hz', type=float, default=5.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--no-loop', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    meta = json.load(open(os.path.join(args.images, 'scenes.json')))
    paths = [os.path.join(args.images, m['image']) for m in meta]

    t0 = time.perf_counter()
    backend = {'torch': TorchBackend, 'trt': TrtBackend,
               'onnx': lambda: OnnxBackend(args.threads)}[args.backend]()
    run_frame(backend, paths[0])
    load_s = time.perf_counter() - t0
    json.dump({'backend': args.backend, 'load_s': load_s, 'pid': os.getpid()},
              open(os.path.join(args.out, 'ready.json'), 'w'))
    print(f'ready in {load_s:.1f} s', flush=True)

    for p in paths[:3]:          # warm-up
        run_frame(backend, p)
    masks, times = {}, []
    for m, p in zip(meta, paths):
        prob, t = run_frame(backend, p)
        masks[m['image']] = prob
        times.append({'image': m['image'], 'pre_ms': t[0], 'infer_ms': t[1], 'post_ms': t[2]})
    np.savez_compressed(os.path.join(args.out, 'masks.npz'), **masks)
    json.dump({'backend': args.backend, 'load_s': load_s, 'frames': times},
              open(os.path.join(args.out, 'eval.json'), 'w'), indent=1)
    tot = [sum(v for k, v in t.items() if k.endswith('_ms')) for t in times]
    print(f'eval done: median {np.median(tot):.0f} ms per frame', flush=True)
    if args.no_loop:
        return

    stop = []
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    period = 1.0 / args.hz
    nxt = time.monotonic()
    i = 0
    with open(os.path.join(args.out, 'loop.jsonl'), 'w') as f:
        while not stop:
            _, t = run_frame(backend, paths[i % len(paths)])
            f.write(json.dumps({'t': time.time(), 'ms': round(sum(t), 1)}) + '\n')
            f.flush()
            i += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
            if nxt < time.monotonic() - period:
                nxt = time.monotonic()  # fell behind: do not try to catch up


if __name__ == '__main__':
    main()
