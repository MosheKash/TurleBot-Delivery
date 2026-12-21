"""Test E (Jetson host, Python 3.8): the voice side of the endurance run.

  python3 endurance.py --hours 2.5 --every 40 --out results/E

While whisper.cpp and the TensorRT CLIPSeg loop (5 Hz) run (started by run_night.sh), every
--every seconds one clip from data/audio2_{clean,noisy} goes through whisper.cpp and the
CommandParser with the production fallback chain. The preferred model rotates over the three
cloud models (each one's fallback is another provider), so all three see the same Wi-Fi over
the whole night. A memory snapshot (../bench/memsnap.py) is taken every minute.
Writes OUT/voice.jsonl (one line per clip) and OUT/mem.jsonl.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_voice2 as E  # noqa: E402
from voice_command.command_parser import (  # noqa: E402
    DEFAULT_KEYS_FILE, CommandParser, FallbackLlm, cloud_client, load_env_file)

CHAINS = [
    [('groq', 'openai/gpt-oss-120b'), ('gemini', 'gemini-3.5-flash-lite')],
    [('groq', 'qwen/qwen3.8-27b'), ('gemini', 'gemini-3.5-flash-lite')],
    [('gemini', 'gemini-3.5-flash-lite'), ('groq', 'openai/gpt-oss-120b')],
]
MEMSNAP = os.path.join(HERE, '..', 'bench', 'memsnap.py')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=2.5)
    ap.add_argument('--every', type=float, default=40.0)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'E'))
    ap.add_argument('--keys', default=DEFAULT_KEYS_FILE)
    ap.add_argument('--timeout', type=float, default=3.0)
    ap.add_argument('--whisper', default='http://127.0.0.1:8090')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    keys = load_env_file(a.keys)
    parsers = [CommandParser(E.COLORS, FallbackLlm([cloud_client(p, m, keys, a.timeout) for p, m in ch]))
               for ch in CHAINS]
    cs = E.cases()
    clips = E.clips()
    random.Random(408).shuffle(clips)
    t_end = time.time() + a.hours * 3600
    next_mem = 0.0
    k = 0
    with open(os.path.join(a.out, 'voice.jsonl'), 'a') as f:
        while time.time() < t_end:
            t_loop = time.monotonic()
            if time.time() >= next_mem:
                subprocess.run([sys.executable, MEMSNAP, os.path.join(a.out, 'mem.jsonl'), f'm{k}'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                next_mem = time.time() + 60
            i, s, v, path = clips[k % len(clips)]
            text, asr, dur = E.transcribe_one(a.whisper, path)
            p = parsers[k % len(parsers)]
            cmd = p.parse(text, cs[i]['context'])
            ok, got = E.score(cs[i], cmd)
            f.write(json.dumps({'t': time.time(), 'k': k, 'case': i, 'set': s, 'voice': v,
                                'chain': p.llm.name, 'asr_s': round(asr, 3), 'audio_s': round(dur, 2),
                                'parse_s': round(cmd.parse_time_s, 3), 'source': cmd.source,
                                'answered_by': cmd.llm, 'ok': ok, 'transcript': text,
                                'fallback_errors': [e[:120] for e in p.llm.last_errors] if cmd.source == 'llm' else [],
                                'error': cmd.error and cmd.error[:200]}) + '\n')
            f.flush()
            k += 1
            time.sleep(max(0.0, a.every - (time.monotonic() - t_loop)))
    print(f'endurance voice loop done: {k} clips', flush=True)


if __name__ == '__main__':
    main()
