#!/usr/bin/env python3
"""Whisper as a small local HTTP service on the Jetson host.

Why: Whisper runs on the GPU with NVIDIA's PyTorch, which exists only for the host's
Python 3.8 (the venv in docs/setup.md). The ROS 2 Humble nodes run in a container with Python 3.10,
so they send audio here instead (recognizer: http in voice_command.yaml).

  ../venv/bin/python3 whisper_server.py --model base.en --port 8090

POST /transcribe   body: raw S16LE mono 16 kHz PCM    reply: {"text": "...", "time_s": 0.4}
GET  /health       reply: {"ok": true, "model": "base.en"}
Only listens on 127.0.0.1.
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
import time

import numpy as np
import whisper

PROMPT = ('Delivery robot commands: red, green, blue, yellow, orange, purple, '
          'one, two, three, confirm, cancel, stop.')


class Transcriber:

    def __init__(self, model, device, no_speech_max=0.6, logprob_min=-1.0):
        self.name = model
        self.model = whisper.load_model(model, device=device)
        self.fp16 = device == 'cuda'
        self.no_speech_max = no_speech_max
        self.logprob_min = logprob_min
        self.lock = threading.Lock()

    def __call__(self, pcm):
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        with self.lock:
            result = self.model.transcribe(
                audio, language='en', fp16=self.fp16, initial_prompt=PROMPT,
                condition_on_previous_text=False, temperature=0.0)
        # Whisper writes things like "Thank you." for noise; drop segments it
        # itself thinks are not speech.
        return ' '.join(s['text'] for s in result['segments']
                        if not (s['no_speech_prob'] > self.no_speech_max
                                and s['avg_logprob'] < self.logprob_min)).strip()


def make_handler(transcribe):

    class Handler(BaseHTTPRequestHandler):

        def do_GET(self):
            if self.path == '/health':
                self.reply(200, {'ok': True, 'model': transcribe.name})
            else:
                self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/transcribe':
                return self.reply(404, {'error': 'not found'})
            pcm = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            started = time.monotonic()
            try:
                text = transcribe(pcm)
            except Exception as e:  # report instead of dropping the connection
                return self.reply(500, {'error': str(e)})
            self.reply(200, {'text': text, 'time_s': round(time.monotonic() - started, 3)})

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='base.en')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--port', type=int, default=8090)
    args = ap.parse_args()
    transcribe = Transcriber(args.model, args.device)
    transcribe(np.zeros(16000, dtype=np.int16).tobytes())  # warm up the GPU
    print(f'whisper {args.model} on {args.device}, http://127.0.0.1:{args.port}', flush=True)
    HTTPServer(('127.0.0.1', args.port), make_handler(transcribe)).serve_forever()


if __name__ == '__main__':
    main()
