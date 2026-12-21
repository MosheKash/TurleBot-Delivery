#!/bin/bash
# Retry c3 (Q4_K_M + base f16 + TensorRT, with warm-up): its first warm run crashed before CLIPSeg started.
cd "$(dirname "$0")"
while [ ! -f results/AFTER3_DONE ]; do sleep 30; done
echo "== c3 retry $(date)"
bash run_config.sh c3r qwen3.5-4b-q4_k_m.gguf base.en trt
echo "== done $(date)"
touch results/AFTER4_DONE
