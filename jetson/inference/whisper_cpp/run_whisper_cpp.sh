#!/bin/bash
# Start whisper.cpp (127.0.0.1:8091) and the adapter with the old API (127.0.0.1:8090).
#   bash run_whisper_cpp.sh [model]        model default: base.en
#   WHISPER_PROMPT="..." bash run_whisper_cpp.sh   other initial prompt ("" = none)
# Logs: /tmp/whisper_cpp.log, /tmp/whisper_adapter.log. Start it before the LLM server.
MODEL=${1:-base.en}
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Default = the "new" prompt from the 2026-11-18 overnight test (key-word errors 0-0.4% vs 13%
# for the old color list; fixes "greenhouse" and "no weight"). "Yes. No." added 2026-12-01:
# a bare "No" was heard as "Go." (-> resume).
PROMPT=${WHISPER_PROMPT-'Commands for a delivery robot. Houses: the red house, the green house, the blue house, the purple house. Go to red, no wait, blue. Skip the green house. Confirm. Yes. No. Cancel. Stop.'}
PARGS=()
[ -n "$PROMPT" ] && PARGS=(--prompt "$PROMPT")
setsid nohup ~/whisper.cpp/build/bin/whisper-server -m $DIR/models/ggml-$MODEL.bin \
  --host 127.0.0.1 --port 8091 -l en -nt -sns "${PARGS[@]}" \
  > /tmp/whisper_cpp.log 2>&1 < /dev/null &
setsid nohup python3 $DIR/whisper_cpp_adapter.py --port 8090 --backend http://127.0.0.1:8091 \
  > /tmp/whisper_adapter.log 2>&1 < /dev/null &
for i in $(seq 60); do
  sleep 1
  python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8091/', timeout=1)" \
    2>/dev/null && break
  [ $i -eq 60 ] && { echo "whisper.cpp did not start; see /tmp/whisper_cpp.log"; exit 1; }
done
# Warm-up: the first transcription takes about 25 s (GPU setup); do it now, not on the
# first spoken command. 1 s of quiet noise through the adapter.
python3 - <<'EOF'
import random, struct, time, urllib.request
pcm = struct.pack('<16000h', *[random.randint(-50, 50) for _ in range(16000)])
for _ in range(30):
    try:
        t = time.monotonic()
        urllib.request.urlopen(urllib.request.Request(
            'http://127.0.0.1:8090/transcribe', pcm,
            {'Content-Type': 'application/octet-stream'}), timeout=60).read()
        print(f'whisper.cpp warm-up {time.monotonic() - t:.1f} s')
        break
    except OSError:
        time.sleep(1)  # adapter not listening yet
EOF
echo "whisper.cpp $MODEL up"
