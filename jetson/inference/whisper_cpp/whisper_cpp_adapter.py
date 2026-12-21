#!/usr/bin/env python3
"""Same HTTP API as jetson/inference/llm/whisper_server.py, backed by whisper.cpp's whisper-server.

Why: the PyTorch Whisper server needs about 1.9 GB on the Jetson (mostly the CUDA runtime),
which leaves no room for the Qwen3.5-4B LLM. whisper.cpp needs far less. The ROS node
(recognizer: http) keeps talking to 127.0.0.1:8090 unchanged.

  python3 whisper_cpp_adapter.py [--port 8090] [--backend http://127.0.0.1:8091]

POST /transcribe   body: raw S16LE mono 16 kHz PCM    reply: {"text": "...", "time_s": 0.4}
GET  /health       reply: {"ok": true, "model": "whisper.cpp"}
Standard library only (runs with the host's Python 3.8). Only listens on 127.0.0.1.
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import re
import time
import urllib.request
import uuid
import wave

# whisper.cpp marks silence and sounds in brackets, e.g. "[BLANK_AUDIO]", "(wind blowing)"
NON_SPEECH = re.compile(r'\[[^\]]*\]|\([^)]*\)')


def pcm_to_wav(pcm, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def multipart(fields, file_bytes):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                     f'{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                 f'filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode())
    parts.append(file_bytes)
    parts.append(f'\r\n--{boundary}--\r\n'.encode())
    return b''.join(parts), f'multipart/form-data; boundary={boundary}'


def transcribe(backend, pcm, timeout_s=30.0):
    body, ctype = multipart({'temperature': '0.0', 'response_format': 'json'}, pcm_to_wav(pcm))
    req = urllib.request.Request(backend.rstrip('/') + '/inference', body,
                                 {'Content-Type': ctype})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        text = json.loads(resp.read()).get('text', '')
    return ' '.join(NON_SPEECH.sub(' ', text).split())


def make_handler(backend):

    class Handler(BaseHTTPRequestHandler):

        def do_GET(self):
            if self.path == '/health':
                self.reply(200, {'ok': True, 'model': 'whisper.cpp', 'backend': backend})
            else:
                self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/transcribe':
                return self.reply(404, {'error': 'not found'})
            pcm = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            started = time.monotonic()
            try:
                text = transcribe(backend, pcm)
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
    ap.add_argument('--port', type=int, default=8090)
    ap.add_argument('--backend', default='http://127.0.0.1:8091')
    args = ap.parse_args()
    print(f'whisper.cpp adapter http://127.0.0.1:{args.port} -> {args.backend}', flush=True)
    HTTPServer(('127.0.0.1', args.port), make_handler(args.backend)).serve_forever()


if __name__ == '__main__':
    main()
