"""Timing benchmark for CLIPSeg (CIDAS/clipseg-rd64-refined) on the Jetson Xavier NX.

Measures the model forward pass and the full pipeline (preprocess + forward +
sigmoid/upsample back to the camera resolution) for 1 and N text prompts, in
fp32 and fp16. Saves a mask overlay so you can check the output is sensible.
"""
import argparse
import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

MODEL_ID = "CIDAS/clipseg-rd64-refined"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timeit(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        times.append(time.perf_counter() - t0)
    return times, out


def summarize(times):
    med = statistics.median(times)
    return {
        "mean_ms": 1000 * statistics.mean(times),
        "median_ms": 1000 * med,
        "min_ms": 1000 * min(times),
        "max_ms": 1000 * max(times),
        "fps": 1 / med,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="assets/cats.jpg")
    p.add_argument("--prompts", default="a cat,a remote control,a blanket,a couch")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--out", default="results/clipseg.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__}")

    t0 = time.perf_counter()
    processor = CLIPSegProcessor.from_pretrained(MODEL_ID)
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).to(device).eval()
    sync()
    load_s = time.perf_counter() - t0
    print(f"load: {load_s:.2f} s")

    image = Image.open(args.image).convert("RGB")
    all_prompts = args.prompts.split(",")
    results = {"device": device, "load_s": load_s, "image_size": image.size,
               "runs": {}}

    dtypes = [("fp32", torch.float32)]
    if device == "cuda":
        dtypes.append(("fp16", torch.float16))

    for dname, dtype in dtypes:
        model.to(dtype)
        for prompts in ([all_prompts[0]], all_prompts):
            n = len(prompts)
            inputs = processor(text=prompts, images=[image] * n,
                               padding=True, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)

            def forward():
                with torch.no_grad():
                    return model(**inputs, interpolate_pos_encoding=True).logits

            def pipeline():
                inp = processor(text=prompts, images=[image] * n,
                                padding=True, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                inp["pixel_values"] = inp["pixel_values"].to(dtype)
                with torch.no_grad():
                    logits = model(**inp, interpolate_pos_encoding=True).logits
                logits = logits.view(n, 1, *logits.shape[-2:]).float()
                masks = F.interpolate(logits, size=image.size[::-1],
                                      mode="bilinear").sigmoid()
                return masks.cpu().numpy()

            fw = summarize(timeit(forward, args.warmup, args.runs)[0])
            pl_times, masks = timeit(pipeline, args.warmup, args.runs)
            pl = summarize(pl_times)
            key = f"{dname}_{n}prompt"
            print(f"[{key}] forward: {fw['median_ms']:.1f} ms ({fw['fps']:.1f} FPS)  "
                  f"full pipeline: {pl['median_ms']:.1f} ms ({pl['fps']:.1f} FPS)")
            results["runs"][key] = {"prompts": prompts, "forward": fw,
                                    "pipeline": pl}

    results["peak_gpu_mem_mib"] = (torch.cuda.max_memory_allocated() / 2**20
                                   if device == "cuda" else 0)

    # Overlay of the first prompt's mask, as a sanity check on the output.
    m = masks[0, 0]
    overlay = np.array(image).astype(np.float32)
    overlay[..., 0] = overlay[..., 0] * (1 - m) + 255 * m
    Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(
        "results/clipseg_overlay.jpg")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
