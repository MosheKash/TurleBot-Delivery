"""Voice benchmark client: text-only parser accuracy, then audio -> whisper -> parser.

  python3 eval_voice.py --out results/run_x/voice.json [--whisper http://127.0.0.1:8090]
                        [--llm http://127.0.0.1:8080] [--sets clean,noisy] [--text-only]

Uses the deployed CommandParser (keyword -> rules -> LLM) from voice_command/ next to this
file, and the 58 sentences of commands.jsonl (data/commands.jsonl). Audio clips are
data/audio_<set>/<case>_<voice>.wav (16 kHz mono). A case passes when the intent and the
houses (color, number, order) match. Also records the transcript word error rate (WER).
Standard library only (host Python 3.8).
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.request
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from voice_command.command_parser import CommandParser, LlmClient  # noqa: E402

DIGITS = {'0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four', '5': 'five',
          '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'}


def words(text):
    text = text.lower().replace("'", '')
    text = re.sub(r'(\d)', lambda m: ' ' + DIGITS[m.group(1)] + ' ', text)
    return re.sub(r'[^a-z ]+', ' ', text).split()


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def transcribe(url, path):
    with wave.open(path) as w:
        pcm = w.readframes(w.getnframes())
        dur = w.getnframes() / w.getframerate()
    t = time.monotonic()
    req = urllib.request.Request(url + '/transcribe', pcm, {'Content-Type': 'application/octet-stream'})
    try:
        reply = json.loads(urllib.request.urlopen(req, timeout=60).read())
    except OSError as e:   # record the failure, keep going
        print(f'transcribe failed for {path}: {e}', flush=True)
        reply = {'text': ''}
    return reply.get('text', ''), time.monotonic() - t, dur


def score(case, cmd):
    got = cmd.to_dict()
    return got['intent'] == case['intent'] and got['stops'] == case['stops'], got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--whisper', default='http://127.0.0.1:8090')
    ap.add_argument('--llm', default='http://127.0.0.1:8080')
    ap.add_argument('--sets', default='clean,noisy')
    ap.add_argument('--voices', default='david,zira')
    ap.add_argument('--text-only', action='store_true')
    args = ap.parse_args()
    cases = [json.loads(l) for l in open(os.path.join(HERE, 'data', 'commands.jsonl')) if l.strip()]
    parser = CommandParser(llm=LlmClient(args.llm, 'local', 30.0))
    res = {'text': [], 'audio': []}

    for i, case in enumerate(cases):
        cmd = parser.parse(case['text'], case['context'])
        ok, got = score(case, cmd)
        res['text'].append({'case': i, 'ok': ok, 'got': got, 'source': cmd.source,
                            'parse_s': round(cmd.parse_time_s, 3), 'error': cmd.error})
    n_ok = sum(r['ok'] for r in res['text'])
    print(f'text: {n_ok}/{len(cases)}', flush=True)

    if not args.text_only:
        for s in args.sets.split(','):
            for i, case in enumerate(cases):
                for v in args.voices.split(','):
                    path = os.path.join(HERE, 'data', f'audio_{s}', f'{i:02d}_{v}.wav')
                    text, asr_s, dur = transcribe(args.whisper, path)
                    cmd = parser.parse(text, case['context'])
                    ok, got = score(case, cmd)
                    e, n = wer(case['text'], text)
                    res['audio'].append({'set': s, 'voice': v, 'case': i, 'ok': ok,
                                         'transcript': text, 'ref': case['text'],
                                         'wer_err': e, 'wer_n': n, 'got': got,
                                         'source': cmd.source, 'audio_s': round(dur, 2),
                                         'asr_s': round(asr_s, 3),
                                         'parse_s': round(cmd.parse_time_s, 3),
                                         'total_s': round(asr_s + cmd.parse_time_s, 3)})
            sub = [r for r in res['audio'] if r['set'] == s]
            print(f'audio {s}: {sum(r["ok"] for r in sub)}/{len(sub)}  WER '
                  f'{100 * sum(r["wer_err"] for r in sub) / sum(r["wer_n"] for r in sub):.1f}%  '
                  f'median total {statistics.median(r["total_s"] for r in sub):.2f} s', flush=True)
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
