"""Test F (Jetson host, Python 3.8, standard library only): voice with the new colors and the
free cloud LLMs.

  python3 eval_voice2.py transcribe --variant new      # whisper.cpp must run with that prompt
  python3 eval_voice2.py pick                          # best Whisper prompt -> best_variant.txt
  python3 eval_voice2.py parse --model groq:openai/gpt-oss-120b [--variant new]
  python3 eval_voice2.py failover                      # Groq down / bad key -> Gemini

Data: data/commands2.jsonl (69 cases, 66 with audio), data/audio2_{clean,noisy}/NN_{david,zira}.wav.
Results in results/F/. Keys from ~/.config/enee408i/llm_keys.env (never printed).
parse: the typed text of all cases + the transcripts of every clip go through the real
CommandParser (keyword -> rules -> cloud LLM). Identical (text, context) pairs are asked only
once per model (temperature 0; saves the free daily quota); latency statistics use the real
calls. Requests are paced per model (Groq: 8K tokens/min) and wait out HTTP 429.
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
from voice_command.command_parser import (  # noqa: E402
    DEFAULT_KEYS_FILE, CommandParser, FallbackLlm, LlmClient, LlmError, cloud_client, load_env_file)

COLORS = ['red', 'green', 'blue', 'purple']
RES = os.path.join(HERE, 'results', 'F')
PROMPTS = {
    'none': '',
    'old': 'Delivery robot commands: red, green, blue, yellow, orange, purple, one, two, three, confirm, cancel, stop.',
    'new': ('Commands for a delivery robot. Houses: the red house, the green house, the blue house, '
            'the purple house. Go to red, no wait, blue. Skip the green house. Confirm. Cancel. Stop.'),
}
PACE_S = {'groq': 7.5, 'gemini': 6.5}
DIGITS = {'0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four', '5': 'five',
          '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'}
KEY_WORDS = set(COLORS) | {'yellow', 'orange', 'pink', 'no', 'wait', 'stop', 'confirm', 'cancel',
                           'skip', 'house', 'yes'} | set(DIGITS.values())


def cases():
    return [json.loads(l) for l in open(os.path.join(HERE, 'data', 'commands2.jsonl')) if l.strip()]


def words(text):
    text = text.lower().replace("'", '')
    text = re.sub(r'(\d)', lambda m: ' ' + DIGITS[m.group(1)] + ' ', text)
    return re.sub(r'[^a-z ]+', ' ', text).split()


def edit(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)]


def clips():
    out = []
    for i, c in enumerate(cases()):
        if not c.get('audio', True):
            continue
        for s in ('clean', 'noisy'):
            for v in ('david', 'zira'):
                out.append((i, s, v, os.path.join(HERE, 'data', f'audio2_{s}', f'{i:02d}_{v}.wav')))
    return out


# ---- transcribe ------------------------------------------------------------------------

def transcribe_one(url, path):
    with wave.open(path) as w:
        pcm = w.readframes(w.getnframes())
        dur = w.getnframes() / w.getframerate()
    t = time.monotonic()
    req = urllib.request.Request(url + '/transcribe', pcm, {'Content-Type': 'application/octet-stream'})
    try:
        text = json.loads(urllib.request.urlopen(req, timeout=60).read()).get('text', '')
    except OSError as e:
        print(f'transcribe failed for {path}: {e}', flush=True)
        text = ''
    return text, time.monotonic() - t, dur


def cmd_transcribe(a):
    cs = cases()
    rows = []
    for i, s, v, path in clips():
        text, asr, dur = transcribe_one(a.whisper, path)
        ref = cs[i]['text']
        rw, hw = words(ref), words(text)
        rk = [w for w in rw if w in KEY_WORDS]
        hk = [w for w in hw if w in KEY_WORDS]
        rows.append({'case': i, 'set': s, 'voice': v, 'transcript': text, 'asr_s': round(asr, 3),
                     'audio_s': round(dur, 2), 'wer_err': edit(rw, hw), 'wer_n': len(rw),
                     'key_err': edit(rk, hk), 'key_n': len(rk),
                     'greenhouse_joined': 'green house' in ref.lower() and 'greenhouse' in text.lower(),
                     'no_weight': 'no wait' in ref.lower() and 'no wait' not in text.lower()})
    out = {'variant': a.variant, 'prompt': PROMPTS.get(a.variant, ''), 'rows': rows}
    for s in ('clean', 'noisy'):
        sub = [r for r in rows if r['set'] == s]
        out[s] = {'wer': sum(r['wer_err'] for r in sub) / max(1, sum(r['wer_n'] for r in sub)),
                  'key_err': sum(r['key_err'] for r in sub) / max(1, sum(r['key_n'] for r in sub)),
                  'asr_median_s': statistics.median(r['asr_s'] for r in sub),
                  'greenhouse_joined': sum(r['greenhouse_joined'] for r in sub),
                  'no_weight': sum(r['no_weight'] for r in sub)}
        print(f"{a.variant} {s}: WER {100 * out[s]['wer']:.1f}%  key-word err {100 * out[s]['key_err']:.1f}%  "
              f"greenhouse {out[s]['greenhouse_joined']}  no-wait lost {out[s]['no_weight']}  "
              f"asr {out[s]['asr_median_s']:.2f} s", flush=True)
    json.dump(out, open(os.path.join(RES, f'transcripts_{a.variant}.json'), 'w'), indent=1)


def cmd_pick(a):
    best, score = None, None
    for v in PROMPTS:
        p = os.path.join(RES, f'transcripts_{v}.json')
        if not os.path.exists(p):
            continue
        t = json.load(open(p))
        s = (t['clean']['key_err'] + t['noisy']['key_err'], t['clean']['wer'] + t['noisy']['wer'])
        print(v, 'key-word error + WER', s)
        if score is None or s < score:
            best, score = v, s
    open(os.path.join(RES, 'best_variant.txt'), 'w').write(best)
    print('best whisper prompt:', best)


# ---- parse -----------------------------------------------------------------------------

class PacedClient:
    """Wraps one LlmClient: keeps a minimum gap between requests, waits out HTTP 429, logs
    every real request (time, latency, status, tokens)."""

    def __init__(self, client, pace_s, log):
        self.c, self.pace, self.log = client, pace_s, log
        self.name = client.name
        self.next_t = 0.0

    def complete_json(self, messages, schema):
        for attempt in range(8):
            wait = self.next_t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.next_t = time.monotonic() + self.pace
            t = time.monotonic()
            try:
                raw = self.c.complete_json(messages, schema)
                self.log.append({'t': time.time(), 'latency_s': round(time.monotonic() - t, 3), 'status': 200,
                                 'tokens': self.c.last_usage.get('total_tokens')})
                return raw
            except LlmError as e:
                self.log.append({'t': time.time(), 'latency_s': round(time.monotonic() - t, 3),
                                 'status': e.status, 'error': str(e)[:200]})
                if e.status == 429 or e.status >= 500:
                    back = min(90.0, e.retry_after or 15.0 * (attempt + 1))
                    print(f'  {self.name}: HTTP {e.status}, waiting {back:.0f} s', flush=True)
                    time.sleep(back)
                    continue
                raise
            except ValueError as e:
                self.log.append({'t': time.time(), 'latency_s': round(time.monotonic() - t, 3),
                                 'status': 'bad_json', 'error': str(e)[:200]})
                raise
        raise LlmError(f'{self.name}: gave up after repeated rate limits', 429)


class CachedLlm:
    """Same (context, text) -> same answer, asked once. last_latency = the real call's latency."""

    def __init__(self, inner, path):
        self.inner, self.path = inner, path
        self.name = inner.name
        self.cache = json.load(open(path)) if os.path.exists(path) else {}
        self.last_latency, self.last_hit = 0.0, False

    def complete_json(self, messages, schema):
        key = messages[0]['content'][-200:] + '||' + messages[-1]['content']
        if key in self.cache:
            self.last_hit = True
            ent = self.cache[key]
            self.last_latency = ent['latency_s']
            if 'error' in ent:
                raise LlmError(ent['error'])
            return dict(ent['raw'])
        self.last_hit = False
        t = time.monotonic()
        try:
            raw = self.inner.complete_json(messages, schema)
            self.cache[key] = {'raw': raw, 'latency_s': round(self.inner.log[-1]['latency_s'], 3)}
        except (ValueError, KeyError) as e:   # a bad reply is the model's answer: keep it
            self.cache[key] = {'error': str(e)[:300], 'latency_s': round(time.monotonic() - t, 3)}
            raise
        finally:
            json.dump(self.cache, open(self.path, 'w'))
        self.last_latency = self.cache[key]['latency_s']
        return raw


def score(case, cmd):
    got = cmd.to_dict()
    return got['intent'] == case['intent'] and got['stops'] == case['stops'], got


def cmd_parse(a):
    keys = load_env_file(a.keys)
    provider, _, model = a.model.partition(':')
    client = cloud_client(provider, model, keys, timeout_s=a.timeout)
    log = []
    tag = a.model.replace('/', '_').replace(':', '_')
    pace = PACE_S.get(provider, 6.0) if a.pace is None else a.pace
    llm = CachedLlm(PacedClient(client, pace, log), os.path.join(RES, f'cache_{tag}.json'))
    parser = CommandParser(COLORS, llm)
    cs = cases()
    res = {'model': a.model, 'variant': a.variant, 'text': [], 'audio': []}

    def run(text, case):
        cmd = parser.parse(text, case['context'])
        ok, got = score(case, cmd)
        lat = llm.last_latency if cmd.source == 'llm' else cmd.parse_time_s
        return ok, got, cmd, lat

    t0 = time.time()
    for i, c in enumerate(cs):
        ok, got, cmd, lat = run(c['text'], c)
        res['text'].append({'case': i, 'tag': c.get('tag'), 'ok': ok, 'got': got, 'source': cmd.source,
                            'parse_s': round(lat, 3), 'error': cmd.error})
    print(f"{a.model} text {sum(r['ok'] for r in res['text'])}/{len(cs)} ({time.time() - t0:.0f} s)", flush=True)
    tr = json.load(open(os.path.join(RES, f'transcripts_{a.variant}.json')))
    for r in tr['rows']:
        c = cs[r['case']]
        ok, got, cmd, lat = run(r['transcript'], c)
        res['audio'].append(dict(r, ok=ok, got=got, source=cmd.source, tag=c.get('tag'), parse_s=round(lat, 3),
                                 total_s=round(r['asr_s'] + lat, 3), error=cmd.error))
    for s in ('clean', 'noisy'):
        sub = [x for x in res['audio'] if x['set'] == s]
        print(f"{a.model} {s} {sum(x['ok'] for x in sub)}/{len(sub)}  median total "
              f"{statistics.median(x['total_s'] for x in sub):.2f} s", flush=True)
    res['calls'] = log
    res['adjustments'] = client.adjustments
    res['response_mode'] = client.response_mode
    res['elapsed_s'] = round(time.time() - t0)
    json.dump(res, open(os.path.join(RES, f'parse_{tag}.json'), 'w'), indent=1)


# ---- failover ----------------------------------------------------------------------------

def cmd_failover(a):
    keys = load_env_file(a.keys)
    gem = lambda: cloud_client('gemini', 'gemini-3.5-flash-lite', keys, timeout_s=a.timeout)  # noqa: E731
    sentences = [('Skip the green house.', 'Current order: red, blue 3, green. Next house: blue 3.'),
                 ('Okay, keep going.', 'Current order: red, blue 3, green. Next house: blue 3.'),
                 ('Before you go to blue, swing by purple.', 'Current order: red, blue 3, green. Next house: blue 3.'),
                 ('Head back to the start, we are done for today.', '')]
    cases_ = {
        'groq_bad_key': (lambda: FallbackLlm([LlmClient('https://api.groq.com/openai/v1/chat/completions',
                                                        'openai/gpt-oss-120b', a.timeout, 'invalid-key',
                                                        name='groq:bad-key'), gem()]), sentences),
        'groq_unreachable': (lambda: FallbackLlm([LlmClient('http://10.255.255.1/openai/v1/chat/completions',
                                                            'openai/gpt-oss-120b', a.timeout, 'x',
                                                            name='groq:unreachable'), gem()]), sentences[:3]),
        'both_down': (lambda: FallbackLlm([LlmClient('https://api.groq.com/openai/v1/chat/completions', 'x',
                                                     a.timeout, 'invalid-key', name='groq:bad-key'),
                                           LlmClient('https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
                                                     'gemini-3.5-flash-lite', a.timeout, 'invalid-key',
                                                     name='gemini:bad-key')]), sentences[:2]),
    }
    out = {}
    for name, (mk, sents) in cases_.items():
        rows = []
        for text, ctx in sents:
            chain = mk()
            cmd = CommandParser(COLORS, chain).parse(text, ctx)
            rows.append({'text': text, 'intent': cmd.intent, 'answered_by': cmd.llm, 'total_s': round(cmd.parse_time_s, 3),
                         'errors': chain.last_errors, 'error': cmd.error and cmd.error[:200]})
            print(f"{name:18s} {cmd.intent:12s} by {cmd.llm or '-':32s} {cmd.parse_time_s:5.2f} s", flush=True)
            time.sleep(6.5)
        out[name] = rows
    json.dump(out, open(os.path.join(RES, 'failover.json'), 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['transcribe', 'pick', 'parse', 'failover'])
    ap.add_argument('--variant', default=None)
    ap.add_argument('--model', default='groq:openai/gpt-oss-120b')
    ap.add_argument('--whisper', default='http://127.0.0.1:8090')
    ap.add_argument('--keys', default=DEFAULT_KEYS_FILE)
    ap.add_argument('--timeout', type=float, default=10.0)
    ap.add_argument('--pace', type=float, default=None, help='seconds between LLM requests')
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.variant is None:
        p = os.path.join(RES, 'best_variant.txt')
        a.variant = open(p).read().strip() if os.path.exists(p) else 'new'
    {'transcribe': cmd_transcribe, 'pick': cmd_pick, 'parse': cmd_parse, 'failover': cmd_failover}[a.mode](a)


if __name__ == '__main__':
    main()
