#!/bin/bash
# Overnight Jetson run for Tests F (voice), B (CLIPSeg), E (endurance), in that order.
#   setsid nohup bash run_night.sh "F B E" </dev/null >/dev/null 2>&1 &
# Progress: results/night.log; current phase in results/STATUS (F, B, E, DONE, or FAIL <phase>).
# Each phase can be rerun alone ("B"); F's LLM answers are cached, B resumes from progress.json.
# Env: E_HOURS (default 2.5), E_EVERY (seconds between voice clips, default 40).
B2="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=$(dirname "$B2")
R=$B2/results
VENV=$ROOT/venv/bin/python
PHASES=${1:-"F B E"}
mkdir -p $R/F $R/B $R/E
cd $B2
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $R/night.log; }
status() { echo "$*" > $R/STATUS; }

stop_whisper() {
  pkill -x whisper-server; pkill -f 'whisper_cpp_adapter[.]py'
  for i in $(seq 20); do pgrep -x whisper-server >/dev/null || break; sleep 1; done
}
start_whisper() {   # $1 = prompt variant name
  stop_whisper
  local P
  P=$(python3 -c "import sys; sys.path.insert(0, '$B2'); import eval_voice2 as E; print(E.PROMPTS['$1'])")
  WHISPER_PROMPT="$P" bash $ROOT/whisper_cpp/run_whisper_cpp.sh base.en > $R/F/whisper_start_$1.log 2>&1
  grep -q " up" $R/F/whisper_start_$1.log
}

phase_F() {
  status F
  for v in none old new; do
    log "F: whisper.cpp with prompt '$v'"
    start_whisper $v || { log "F: whisper did not start ($v)"; return 1; }
    python3 eval_voice2.py transcribe --variant $v 2>&1 | tee -a $R/night.log
  done
  python3 eval_voice2.py pick 2>&1 | tee -a $R/night.log
  stop_whisper
  log "F: parsing with the three cloud models (in parallel, paced)"
  for m in groq:openai/gpt-oss-120b groq:qwen/qwen3.8-27b gemini:gemini-3.5-flash-lite; do
    python3 eval_voice2.py parse --model $m > $R/F/parse_$(echo $m | tr '/:' '__').log 2>&1 &
  done
  wait
  cat $R/F/parse_*.log | grep -v "waiting" | tee -a $R/night.log
  log "F: failover"
  python3 eval_voice2.py failover 2>&1 | tee -a $R/night.log
}

phase_B() {
  status B
  stop_whisper
  if [ ! -f $B2/prompts.npz ]; then
    log "B: prompt embeddings (PyTorch, GPU)"
    $VENV make_prompts.py 2>&1 | tee -a $R/night.log || return 1
  fi
  log "B: TensorRT CLIPSeg on all frames x prompts"
  $VENV clipseg_batch.py --frames $B2/data/frames --out $R/B 2>&1 | tee -a $R/B/run.log | grep -E "loaded|/|done" | tail -n 3 >> $R/night.log
  grep -q '"finished": true' $R/B/progress.json
}

phase_E() {
  status E
  local H=${E_HOURS:-2.5} EV=${E_EVERY:-40}
  rm -rf $R/E; mkdir -p $R/E
  # 60 frames in the old scenes.json format for clipseg_worker.py
  python3 - <<EOF
import json, os, shutil
src, dst = '$B2/data/frames', '$B2/data/frames_e'
os.makedirs(dst, exist_ok=True)
fr = json.load(open(src + '/scenes.json'))['frames'][::50][:60]
for f in fr:
    shutil.copy(os.path.join(src, f['image']), dst)
json.dump([{'image': f['image']} for f in fr], open(dst + '/scenes.json', 'w'))
EOF
  python3 $ROOT/bench/memsnap.py $R/E/mem.jsonl baseline
  setsid nohup tegrastats --interval 1000 --logfile $R/E/tegrastats.log </dev/null >/dev/null 2>&1 &
  BV=$(cat $R/F/best_variant.txt 2>/dev/null || echo new)
  log "E: whisper.cpp (prompt $BV) + TensorRT CLIPSeg 5 Hz + a voice clip every ${EV} s for ${H} h"
  start_whisper $BV || { log "E: whisper did not start"; return 1; }
  python3 $ROOT/bench/memsnap.py $R/E/mem.jsonl whisper
  setsid nohup $VENV $ROOT/bench/clipseg_worker.py --backend trt --images $B2/data/frames_e \
    --out $R/E/clipseg --hz 5 > $R/E/clipseg.log 2>&1 < /dev/null &
  for i in $(seq 300); do [ -f $R/E/clipseg/eval.json ] && break; sleep 1; done
  python3 $ROOT/bench/memsnap.py $R/E/mem.jsonl clipseg
  python3 endurance.py --hours $H --every $EV --out $R/E 2>&1 | tee -a $R/night.log
  pgrep -f 'clipseg_worker[.]py' >/dev/null && echo alive > $R/E/clipseg_alive || echo dead > $R/E/clipseg_alive
  pgrep -x whisper-server >/dev/null && echo alive > $R/E/whisper_alive || echo dead > $R/E/whisper_alive
  python3 $ROOT/bench/memsnap.py $R/E/mem.jsonl end
  bash $ROOT/bench/stop_all.sh
  dmesg | grep -i -E "oom|killed process|throttl" | tail -20 > $R/E/dmesg.txt
}

log "night run start: phases $PHASES; disk free $(df -h ~ | tail -1 | awk '{print $4}')"
bash $ROOT/bench/stop_all.sh
FAILED=""
for p in $PHASES; do
  if phase_$p; then log "phase $p done"; else log "phase $p FAILED"; FAILED="$FAILED $p"; fi
done
bash $ROOT/bench/stop_all.sh
[ -z "$FAILED" ] && status DONE || status "DONE, failed:$FAILED"
log "night run end"
