#!/bin/bash
# For each model: start llama-server, score it on the 58 test sentences, stop it.
# Run after setup_llm.sh: bash bench_llm.sh [model.gguf ...]   (about 5 min per model)
# With no arguments, every model in models/ is scored.
cd "$(dirname "$0")"
mkdir -p results
if [ $# -gt 0 ]; then MODELS=(); for m in "$@"; do MODELS+=("models/$(basename "$m")"); done
else MODELS=(models/*.gguf); fi
for MODEL in "${MODELS[@]}"; do
  NAME=$(basename "$MODEL" .gguf)
  echo "=== $NAME"
  bash run_server.sh "$(basename "$MODEL")" > "results/server_$NAME.log" 2>&1 &
  PID=$!
  for i in $(seq 120); do
    python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=1)" 2>/dev/null && break
    sleep 1
  done
  # one warm-up call so model loading is not counted
  python3 voice_command/eval/eval_parser.py --model "$NAME" --no-rules \
      --cases /dev/stdin > /dev/null <<< '{"text": "red", "context": "", "intent": "new_order", "stops": []}'
  python3 voice_command/eval/eval_parser.py --model "$NAME" --no-rules \
      --json-out "results/$NAME.norules.json" > "results/$NAME.norules.txt"
  python3 voice_command/eval/eval_parser.py --model "$NAME" \
      --json-out "results/$NAME.json" > "results/$NAME.txt"
  grep -E "passed|time" "results/$NAME.norules.txt" "results/$NAME.txt"
  kill $PID; wait $PID 2>/dev/null
done
echo BENCH_DONE
