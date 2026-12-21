"""Timing benchmark for OpenAI Whisper on the Jetson Xavier NX.

For each model size it measures load time, the encoder pass on a 30 s window,
and end-to-end transcription of a sample clip (decode + encode), and reports
the real-time factor (RTF = processing time / audio duration; < 1 is faster
than real time).
"""
import argparse
import json
import statistics
import time

import torch
import whisper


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
    return {
        "mean_ms": 1000 * statistics.mean(times),
        "median_ms": 1000 * statistics.median(times),
        "min_ms": 1000 * min(times),
        "max_ms": 1000 * max(times),
    }


def load_model(name, device, fp16):
    # whisper.load_model(name, device="cuda") puts the fp32 checkpoint *and*
    # the fp32 model on the GPU, which runs the NX's shared memory out for
    # small/medium. Load on the CPU, cast to fp16 there, then move once.
    # LayerNorms stay fp32 because Whisper's LayerNorm runs in fp32 internally.
    model = whisper.load_model(name, device="cpu")
    if fp16:
        for m in model.modules():
            if not isinstance(m, torch.nn.LayerNorm):
                for p in m.parameters(recurse=False):
                    p.data = p.data.half()
    return model.to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="tiny.en,base.en,small.en")
    p.add_argument("--audio", default="assets/jfk.flac")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--out", default="results/whisper.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = device == "cuda"
    print(f"device={device} fp16={fp16} torch={torch.__version__}")

    audio = whisper.load_audio(args.audio)
    duration = len(audio) / whisper.audio.SAMPLE_RATE
    print(f"audio: {args.audio} ({duration:.2f} s)")

    results = {"device": device, "fp16": fp16, "audio_s": duration, "models": {}}
    for name in args.models.split(","):
        print(f"\n=== whisper {name} ===")
        t0 = time.perf_counter()
        model = load_model(name, device, fp16)
        sync()
        load_s = time.perf_counter() - t0
        print(f"load: {load_s:.2f} s")

        # Encoder only: a padded 30 s log-mel window, the fixed unit of work
        # Whisper does per chunk regardless of how much speech it contains.
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio)).to(device)
        mel = mel.unsqueeze(0).half() if fp16 else mel.unsqueeze(0)

        def encode():
            with torch.no_grad():
                return model.encoder(mel)

        enc_times, _ = timeit(encode, args.warmup, args.runs)

        def transcribe():
            return model.transcribe(audio, fp16=fp16, language="en",
                                    temperature=0.0, beam_size=None)

        tr_times, out = timeit(transcribe, args.warmup, args.runs)
        enc = summarize(enc_times)
        tr = summarize(tr_times)
        rtf = (tr["median_ms"] / 1000) / duration
        mem = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
        print(f"encoder (30 s window): median {enc['median_ms']:.1f} ms")
        print(f"transcribe: median {tr['median_ms']:.1f} ms  RTF {rtf:.3f}  "
              f"({1 / rtf:.1f}x real time)")
        print(f"peak GPU mem: {mem:.0f} MiB")
        print(f"text: {out['text'].strip()}")
        results["models"][name] = {
            "load_s": load_s, "encoder": enc, "transcribe": tr, "rtf": rtf,
            "peak_gpu_mem_mib": mem, "text": out["text"].strip(),
        }
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
