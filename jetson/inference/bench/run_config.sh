#!/bin/bash
# Run one model configuration on the Jetson and record memory + performance.
#   bash run_config.sh NAME QWEN_GGUF WHISPER_MODEL CLIPSEG_BACKEND [ORDER] [VOICE]
#   e.g. bash run_config.sh c1 qwen3.5-4b-q4_k_m.gguf base.en torch
# QWEN_GGUF "-" = no LLM, WHISPER_MODEL "-" = no Whisper, CLIPSEG_BACKEND "-" = no CLIPSeg.
# ORDER: start order, letters w (whisper.cpp), l (llama-server), c (CLIPSeg); default w,l,c
#        (the deployed order: whisper.cpp first, then the LLM, vision last).
# VOICE: full (default: text + clean + noisy, then clean again without CLIPSeg) | text | none
# Results in results/NAME/: status.json, mem.jsonl, tegrastats.log, clipseg/, voice*.json, logs.
# WARM=0 env: skip the LLM warm-up request (the first runs of c1, c2, c3, c6 had none).
NAME=$1; QWEN=$2; WHI=$3; CS=$4; ORDER=${5:-w,l,c}; VOICE=${6:-full}
WARM=${WARM:-1}   # 1 = send one LLM request right after it loads (see start_l)
B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=$(dirname "$B")
R=$B/results/$NAME
VENV=$ROOT/venv/bin/python
rm -rf "$R"; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/run.log"; }
snap() { python3 $B/memsnap.py "$R/mem.jsonl" "$1" | tee -a "$R/run.log"; }
declare -A UP
STATUS="ok"; FAILED=""

bash $B/stop_all.sh
python3 $B/evict.py | tee -a "$R/run.log"
sleep 5
setsid nohup tegrastats --interval 500 --logfile "$R/tegrastats.log" </dev/null >/dev/null 2>&1 &
sleep 2
snap baseline
log "config $NAME: qwen=$QWEN whisper=$WHI clipseg=$CS order=$ORDER"

start_w() {
  [ "$WHI" = "-" ] && return 0
  local t0=$(date +%s)
  bash $ROOT/whisper_cpp/run_whisper_cpp.sh "$WHI" > "$R/whisper_start.log" 2>&1
  sleep 2
  pgrep -x whisper-server >/dev/null && grep -q " up" "$R/whisper_start.log" || return 1
  echo $(( $(date +%s) - t0 )) > "$R/whisper_load_s"
}
start_l() {
  [ "$QWEN" = "-" ] && return 0
  local t0=$(date +%s)
  setsid nohup bash $ROOT/llm/run_server.sh "$QWEN" > "$R/llm.log" 2>&1 < /dev/null &
  for i in $(seq 300); do
    sleep 1
    pgrep -x llama-server >/dev/null || return 1
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null; then
      echo $(( $(date +%s) - t0 )) > "$R/llm_load_s"
      # Warm-up request: llama.cpp allocates part of its GPU memory (cuBLAS workspace, compute
      # buffers) only on the first request. Without this, CLIPSeg started next took that
      # memory and the LLM died on its first real command (c3, c6 first runs).
      if [ "$WARM" = "1" ]; then
        python3 -c "
import sys; sys.path.insert(0, '$B')
from voice_command.command_parser import CommandParser, LlmClient
c = CommandParser(llm=LlmClient('http://127.0.0.1:8080', 'local', 120)).parse(
    'Um, okay, so I need you to go to the red house first, and then the blue one.')
print('warm-up', c.source, c.intent, round(c.parse_time_s, 2), c.error or '')
sys.exit(1 if c.error else 0)
" 2>&1 | tee -a "$R/run.log"
        [ "${PIPESTATUS[0]}" = "0" ] || { sleep 2; echo "warm-up failed: LLM crashed on its first request" >> "$R/run.log"; return 1; }
        pgrep -x llama-server >/dev/null || return 1
      fi
      return 0
    fi
  done
  return 1
}
start_c() {
  [ "$CS" = "-" ] && return 0
  setsid nohup $VENV $B/clipseg_worker.py --backend "$CS" --out "$R/clipseg" > "$R/clipseg.log" 2>&1 < /dev/null &
  for i in $(seq 400); do
    sleep 1
    [ -f "$R/clipseg/ready.json" ] && return 0
    pgrep -f 'clipseg_worker[.]py' >/dev/null || return 1
  done
  return 1
}

for step in ${ORDER//,/ }; do
  case $step in
    w) N=whisper;; l) N=llm;; c) N=clipseg;;
  esac
  log "starting $N"
  if start_$step; then
    UP[$step]=1; log "$N up"; snap "$N"
  else
    UP[$step]=0; STATUS="fail"; FAILED="$FAILED $N"; log "$N FAILED to start"; snap "${N}_fail"
    pkill -f 'clipseg_worker[.]py'
  fi
done

# CLIPSeg scores all frames once while the servers sit idle, then loops at 5 Hz
if [ "${UP[c]}" = "1" ] && [ "$CS" != "-" ]; then
  for i in $(seq 900); do
    [ -f "$R/clipseg/eval.json" ] && break
    pgrep -f 'clipseg_worker[.]py' >/dev/null || { log "clipseg died during eval"; STATUS="fail"; FAILED="$FAILED clipseg_eval"; break; }
    sleep 1
  done
  snap clipseg_eval
fi

if [ "${UP[w]}" = "1" ] && [ "${UP[l]}" = "1" ] && [ "$WHI" != "-" ] && [ "$QWEN" != "-" ] && [ "$VOICE" != "none" ]; then
  [ "$VOICE" = "text" ] && ARGS="--text-only" || ARGS=""
  log "voice eval (CLIPSeg looping: $([ -f "$R/clipseg/eval.json" ] && pgrep -f 'clipseg_worker[.]py' >/dev/null && echo yes || echo no))"
  python3 $B/eval_voice.py --out "$R/voice.json" $ARGS 2>&1 | tee -a "$R/run.log"
  snap voice_done
  if pgrep -f 'clipseg_worker[.]py' >/dev/null; then
    pkill -f 'clipseg_worker[.]py'; sleep 3
    if [ "$VOICE" = "full" ]; then
      log "voice eval without CLIPSeg (clean set)"
      python3 $B/eval_voice.py --out "$R/voice_nocs.json" --sets clean 2>&1 | tee -a "$R/run.log"
    fi
  fi
elif [ "${UP[l]}" = "1" ] && [ "$QWEN" != "-" ] && [ "$VOICE" != "none" ]; then
  log "LLM text eval only"
  python3 $B/eval_voice.py --out "$R/voice.json" --text-only 2>&1 | tee -a "$R/run.log"
fi

# crashed during the tests?
ALIVE=""
[ "${UP[w]}" = "1" ] && [ "$WHI" != "-" ] && { pgrep -x whisper-server >/dev/null && ALIVE="$ALIVE whisper" || { STATUS="fail"; FAILED="$FAILED whisper_died"; }; }
[ "${UP[l]}" = "1" ] && [ "$QWEN" != "-" ] && { pgrep -x llama-server >/dev/null && ALIVE="$ALIVE llm" || { STATUS="fail"; FAILED="$FAILED llm_died"; }; }
snap end
grep -i -h "out of memory\|cudaMalloc failed\|failed to allocate\|Killed\|error" "$R/llm.log" "$R/clipseg.log" "$R/whisper_start.log" /tmp/whisper_cpp.log 2>/dev/null | grep -v -i "warn" | head -20 > "$R/errors.txt"
python3 - "$R" "$STATUS" "$FAILED" "$QWEN" "$WHI" "$CS" "$ORDER" <<'EOF'
import json, sys
r, status, failed, q, w, c, order = sys.argv[1:]
json.dump({'status': status, 'failed': failed.split(), 'qwen': q, 'whisper': w, 'clipseg': c,
           'order': order}, open(r + '/status.json', 'w'))
EOF
cp /tmp/whisper_cpp.log "$R/whisper_cpp.log" 2>/dev/null
bash $B/stop_all.sh
log "done: $STATUS $FAILED"
