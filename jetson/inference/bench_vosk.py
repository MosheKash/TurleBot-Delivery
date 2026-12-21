"""Timing benchmark for Vosk (Kaldi) speech recognition on the Jetson Xavier NX.

Vosk runs on the CPU only. For each model it measures load time, batch
transcription of the whole clip (RTF = processing time / audio duration),
and streaming behaviour: the time to process each audio chunk as it would
arrive from a microphone, and the delay between the end of the audio and
the final transcript.
"""
import argparse
import json
import os
import statistics
import time
import wave

from vosk import KaldiRecognizer, Model, SetLogLevel


def read_wav(path):
    with wave.open(path, "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2, \
            "need 16-bit mono PCM (convert with ffmpeg -ac 1 -ar 16000)"
        return wf.getframerate(), wf.readframes(wf.getnframes())


def transcribe(model, rate, pcm, chunk_bytes):
    """Feed audio in mic-sized chunks; return text and per-chunk timings."""
    rec = KaldiRecognizer(model, rate)
    chunk_times = []
    t0 = time.perf_counter()
    for i in range(0, len(pcm), chunk_bytes):
        c0 = time.perf_counter()
        rec.AcceptWaveform(pcm[i:i + chunk_bytes])
        chunk_times.append(time.perf_counter() - c0)
    f0 = time.perf_counter()
    text = json.loads(rec.FinalResult())["text"]
    final_s = time.perf_counter() - f0
    return text, time.perf_counter() - t0, chunk_times, final_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="vosk-model-small-en-us-0.15,"
                                       "vosk-model-en-us-0.22-lgraph")
    p.add_argument("--model-dir", default="models/vosk")
    p.add_argument("--audio", default="assets/jfk.wav")
    p.add_argument("--chunk-ms", type=int, default=200)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--out", default="results/vosk.json")
    args = p.parse_args()

    SetLogLevel(-1)
    rate, pcm = read_wav(args.audio)
    duration = len(pcm) / 2 / rate
    chunk_bytes = int(rate * args.chunk_ms / 1000) * 2
    print(f"audio: {args.audio} ({duration:.2f} s), chunk {args.chunk_ms} ms")

    results = {"device": "cpu", "audio_s": duration, "chunk_ms": args.chunk_ms,
               "models": {}}
    for name in args.models.split(","):
        print(f"\n=== vosk {name} ===")
        t0 = time.perf_counter()
        model = Model(os.path.join(args.model_dir, name))
        load_s = time.perf_counter() - t0
        print(f"load: {load_s:.2f} s")

        for _ in range(args.warmup):
            transcribe(model, rate, pcm, chunk_bytes)
        totals, chunks, finals = [], [], []
        for _ in range(args.runs):
            text, total, chunk_times, final_s = transcribe(model, rate, pcm,
                                                           chunk_bytes)
            totals.append(total)
            chunks += chunk_times
            finals.append(final_s)

        med = statistics.median(totals)
        rtf = med / duration
        chunks.sort()
        r = {
            "load_s": load_s,
            "transcribe": {"median_ms": 1000 * med, "min_ms": 1000 * min(totals),
                           "max_ms": 1000 * max(totals)},
            "rtf": rtf,
            "chunk_median_ms": 1000 * statistics.median(chunks),
            "chunk_p95_ms": 1000 * chunks[int(0.95 * (len(chunks) - 1))],
            "chunk_max_ms": 1000 * chunks[-1],
            "final_result_ms": 1000 * statistics.median(finals),
            "text": text,
        }
        print(f"transcribe: median {r['transcribe']['median_ms']:.1f} ms  "
              f"RTF {rtf:.3f}  ({1 / rtf:.1f}x real time)")
        print(f"per {args.chunk_ms} ms chunk: median {r['chunk_median_ms']:.1f} ms, "
              f"p95 {r['chunk_p95_ms']:.1f} ms; final result "
              f"{r['final_result_ms']:.1f} ms after audio ends")
        print(f"text: {text}")
        results["models"][name] = r
        del model

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
