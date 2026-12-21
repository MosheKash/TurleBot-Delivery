#!/bin/bash
# Wait for the full Qwen3.5-4B file, then benchmark it.
cd "$(dirname "$0")"
F=models/qwen3.5-4b-q4_k_m.gguf
while [ "$(stat -c%s $F 2>/dev/null)" != "2740937888" ]; do
  pgrep -x wget >/dev/null || wget -c -q -O $F https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf
  sleep 30
done
# wait until no other benchmark/server is using the GPU
while pgrep -f "bench_llm.sh|llama-server" >/dev/null; do sleep 30; done
bash bench_llm.sh qwen3.5-4b-q4_k_m.gguf > results/bench_q35.log 2>&1
touch results/bench_q35.done
