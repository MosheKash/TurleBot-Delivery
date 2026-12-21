"""Quick check of the cloud LLMs: one parser request per model (uses free quota sparingly).

  python check_cloud.py [--keys ~/.config/enee408i/llm_keys.env] [--n 1] [--models ...]
Prints per model: OK/fail, intent, latency, tokens, and any request adjustments (fields the
server rejected). Never prints the keys (only their lengths).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from voice_command.command_parser import (  # noqa: E402
    DEFAULT_KEYS_FILE, CommandParser, cloud_client, load_env_file)

MODELS = ['groq:openai/gpt-oss-120b', 'groq:qwen/qwen3.8-27b', 'gemini:gemini-3.5-flash-lite']
SENTENCES = [('Skip the green house.', 'Current order: red, blue 3, green. Next house: blue 3.'),
             ('Start at purple, um, no, start at blue, then purple.', '')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys', default=DEFAULT_KEYS_FILE)
    ap.add_argument('--n', type=int, default=1)
    ap.add_argument('--models', default=','.join(MODELS))
    args = ap.parse_args()
    keys = load_env_file(args.keys)
    print('keys:', {k: len(v) for k, v in keys.items()})
    colors = ['red', 'green', 'blue', 'purple']
    for item in args.models.split(','):
        provider, _, model = item.partition(':')
        client = cloud_client(provider, model, keys, timeout_s=15)
        parser = CommandParser(colors, client)
        for text, ctx in SENTENCES[:args.n]:
            t = time.monotonic()
            cmd = parser.parse(text, ctx)
            print(f'{item:34s} {cmd.intent:12s} {[s.spoken() for s in cmd.stops]} '
                  f'{time.monotonic() - t:5.2f} s tokens {client.last_usage.get("total_tokens")} '
                  f'mode {client.response_mode} adj {client.adjustments} '
                  f'{("ERR " + cmd.error[:160]) if cmd.error else ""}', flush=True)


if __name__ == '__main__':
    main()
