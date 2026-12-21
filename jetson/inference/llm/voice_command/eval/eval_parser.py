#!/usr/bin/env python3
"""Score the command parser against eval/commands.jsonl.

  python3 eval_parser.py --url http://localhost:8080 --model qwen2.5-1.5b
  python3 eval_parser.py --no-llm          # keyword + rules only
  python3 eval_parser.py --no-rules ...    # send everything to the LLM

A case passes when the intent matches and, for intents with houses, the houses match
in order (color and number). Prints accuracy per intent and the parse time.
"""

import argparse
from collections import defaultdict
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from voice_command.command_parser import CommandParser, LlmClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', default=os.path.join(os.path.dirname(__file__), 'commands.jsonl'))
    ap.add_argument('--url', default='http://localhost:8080')
    ap.add_argument('--model', default='local')
    ap.add_argument('--timeout', type=float, default=30.0)
    ap.add_argument('--no-llm', action='store_true')
    ap.add_argument('--no-rules', action='store_true')
    ap.add_argument('--json-out', help='write per-case results here')
    args = ap.parse_args()

    llm = None if args.no_llm else LlmClient(args.url, args.model, args.timeout)
    parser = CommandParser(llm=llm, use_rules=not args.no_rules)
    with open(args.cases) as f:
        cases = [json.loads(line) for line in f if line.strip()]

    by_intent = defaultdict(lambda: [0, 0])
    times = defaultdict(list)
    results = []
    for case in cases:
        cmd = parser.parse(case['text'], case['context'])
        got = cmd.to_dict()
        ok = got['intent'] == case['intent'] and got['stops'] == case['stops']
        by_intent[case['intent']][0] += ok
        by_intent[case['intent']][1] += 1
        times[cmd.source].append(cmd.parse_time_s)
        results.append({**case, 'got': got, 'source': cmd.source, 'ok': ok,
                        'error': cmd.error, 'time_s': round(cmd.parse_time_s, 3)})
        if not ok:
            stops = ' '.join(f"{s['color']}{'' if s['number'] < 0 else s['number']}"
                             for s in got['stops'])
            print(f"FAIL [{cmd.source}] {case['text']!r}\n"
                  f"     want {case['intent']} {case['stops']}\n"
                  f"     got  {got['intent']} {stops} {cmd.error or ''}")

    passed = sum(r['ok'] for r in results)
    print(f'\n{passed}/{len(results)} passed ({100 * passed / len(results):.0f}%)  '
          f'model={args.model if llm else "none"} rules={not args.no_rules}')
    for intent, (ok, n) in sorted(by_intent.items()):
        print(f'  {intent:13s} {ok}/{n}')
    for source, ts in sorted(times.items()):
        p90 = sorted(ts)[int(0.9 * (len(ts) - 1))]
        print(f'  time [{source:7s}] n={len(ts):2d} mean={statistics.mean(ts):.2f}s '
              f'p90={p90:.2f}s max={max(ts):.2f}s')
    if args.json_out:
        with open(args.json_out, 'w') as f:
            json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
